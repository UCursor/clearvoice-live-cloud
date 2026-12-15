"""FastEnhancer streaming inference engine (server-side only).

Each WebSocket connection owns a list of streaming cache tensors; the ONNX
session itself is shared and only ever called with per-connection inputs, which
ONNX Runtime supports concurrently. One 512-sample input hop produces exactly
one 512-sample raw output hop plus updated caches. The raw output is aligned to
the previous input hop (one-hop model delay), which the extension's playout
timeline accounts for.

No audio is persisted or logged here.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from model_meta import (
    CHUNK_FRAMES,
    DEFAULT_MODEL_DIR,
    DEFAULT_TIER,
    HOP,
    MODELS,
    SUPPORTED_TIERS,
)


class ModelError(RuntimeError):
    """Raised when the configured ONNX model is missing or incompatible."""


def resolve_model_path(tier: str, model_dir: str | Path | None = None) -> Path:
    if tier not in MODELS:
        raise ModelError(f"Unknown model tier: {tier!r}")
    base = Path(model_dir if model_dir is not None else os.environ.get("FASTENHANCER_MODEL_DIR", DEFAULT_MODEL_DIR))
    return base / MODELS[tier]["filename"]


def _shape_list(shape: Any) -> list[int] | None:
    """Convert an ONNX shape (list/tuple with int or None/str dims) to a list."""
    if shape is None:
        return None
    try:
        dims = list(shape)
    except TypeError:
        return None
    return dims


class StreamingEngine:
    """Wraps one ONNX session and knows how to feed its streaming caches."""

    def __init__(self, session: Any, tier: str = DEFAULT_TIER):
        self.session = session
        self.tier = tier

        inputs = list(session.get_inputs())
        outputs = list(session.get_outputs())
        input_by_name = {tensor.name: tensor for tensor in inputs}
        output_by_name = {tensor.name: tensor for tensor in outputs}

        if "wav_in" not in input_by_name:
            raise ModelError(f"{tier}: model is missing the 'wav_in' input (found: {sorted(input_by_name)})")
        if "wav_out" not in output_by_name:
            raise ModelError(f"{tier}: model is missing the 'wav_out' output (found: {sorted(output_by_name)})")

        wav_shape = _shape_list(input_by_name["wav_in"].shape)
        if not wav_shape or len(wav_shape) != 2 or wav_shape[1] != HOP:
            raise ModelError(f"{tier}: expected wav_in shape [1, {HOP}], got {wav_shape}")

        out_shape = _shape_list(output_by_name["wav_out"].shape)
        if out_shape is not None and (len(out_shape) != 2 or out_shape[1] != HOP):
            raise ModelError(f"{tier}: expected wav_out shape [1, {HOP}], got {out_shape}")

        self.input_names = [t.name for t in inputs]
        self.output_names = [t.name for t in outputs]
        self.cache_in_names = [name for name in self.input_names if name != "wav_in"]
        self.cache_out_names = [name for name in self.output_names if name != "wav_out"]
        if len(self.cache_in_names) != len(self.cache_out_names):
            raise ModelError(
                f"{tier}: cache mismatch — {len(self.cache_in_names)} cache inputs vs {len(self.cache_out_names)} outputs"
            )

        self.cache_shapes: list[tuple[int, ...]] = []
        for name in self.cache_in_names:
            dims = _shape_list(input_by_name[name].shape)
            if not dims or not all(isinstance(d, int) and d > 0 for d in dims):
                raise ModelError(f"{tier}: cache input {name} needs a static shape, got {dims}")
            self.cache_shapes.append(tuple(int(d) for d in dims))

    # -- per-connection state -------------------------------------------------
    def new_state(self) -> list[np.ndarray]:
        """Fresh zero-initialised streaming caches for one connection/session."""
        return [np.zeros(shape, dtype=np.float32) for shape in self.cache_shapes]

    def process_chunk(self, state: Sequence[np.ndarray], samples: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        """Run one 512-sample hop. Returns (raw_output[512], next_caches).

        `state` is not mutated; the caller replaces its cache list with the
        returned one.
        """
        wav = np.ascontiguousarray(samples, dtype=np.float32).reshape(1, CHUNK_FRAMES)
        feed: dict[str, Any] = {"wav_in": wav}
        for name, cache in zip(self.cache_in_names, state):
            feed[name] = np.ascontiguousarray(cache, dtype=np.float32)

        outputs = self.session.run(self.output_names, feed)
        by_name = dict(zip(self.output_names, outputs))

        raw = np.ascontiguousarray(by_name["wav_out"], dtype=np.float32).reshape(CHUNK_FRAMES)
        next_state = [
            np.ascontiguousarray(by_name[name], dtype=np.float32) for name in self.cache_out_names
        ]

        if any(not np.all(np.isfinite(c)) for c in next_state):
            # Defensive: never propagate NaNs into the next hop.
            next_state = [np.nan_to_num(c, nan=0.0, posinf=0.0, neginf=0.0) for c in next_state]
        if not np.all(np.isfinite(raw)):
            raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)

        return raw, next_state


def _create_session(model_path: Path) -> Any:
    try:
        import onnxruntime as ort
    except ImportError as exc:  # pragma: no cover - deployment misconfiguration
        raise ModelError("onnxruntime is not installed on the server.") from exc

    if not model_path.is_file():
        raise ModelError(
            f"Model file not found: {model_path}. Run `python download_model.py` (or rebuild the Docker image)."
        )

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.intra_op_num_threads = max(1, int(os.environ.get("FASTENHANCER_THREADS", "2")))
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.log_severity_level = 3
    try:
        return ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])
    except Exception as exc:  # noqa: BLE001 - surfaced as ModelError to health checks
        raise ModelError(f"Failed to load ONNX model {model_path.name}: {exc}") from exc


class EngineCache:
    """Lazily loads and caches one StreamingEngine per tier (thread-safe)."""

    def __init__(self, model_dir: str | Path | None = None):
        self.model_dir = model_dir
        self._lock = threading.Lock()
        self._engines: dict[str, StreamingEngine] = {}

    def get(self, tier: str) -> StreamingEngine:
        tier = tier if tier in SUPPORTED_TIERS else DEFAULT_TIER
        engine = self._engines.get(tier)
        if engine is not None:
            return engine
        with self._lock:
            engine = self._engines.get(tier)
            if engine is None:
                path = resolve_model_path(tier, self.model_dir)
                session = _create_session(path)
                engine = StreamingEngine(session, tier=tier)
                self._engines[tier] = engine
            return engine


def configured_tier() -> str:
    raw = (os.environ.get("FASTENHANCER_MODEL") or DEFAULT_TIER).strip().lower()
    return raw if raw in SUPPORTED_TIERS else DEFAULT_TIER
