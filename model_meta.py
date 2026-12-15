"""Pinned FastEnhancer student model metadata for the ClearVoice cloud server.

Only the server downloads these ONNX files (at Docker build time / local
setup). The browser extension never downloads or bundles model weights.

Weights: https://huggingface.co/melser/fastenhancer-students-onnx
Upstream: https://github.com/hernan-lc/fastenhancer-students
Each file is verified by exact byte size and SHA-256 before use.
"""

from __future__ import annotations

import os

PROTOCOL_VERSION = 1
SAMPLE_RATE = 48000
HOP = 512
CHUNK_FRAMES = HOP
CHUNK_BYTES = HOP * 4  # float32 little-endian
SUPPORTED_TIERS = ("tiny", "base", "small")
DEFAULT_TIER = "base"

DEFAULT_MODEL_DIR = os.environ.get("FASTENHANCER_MODEL_DIR", "/app/model")
HF_MODEL_REPO = "melser/fastenhancer-students-onnx"
HF_MODEL_REVISION = "main"
MODEL_URL_TEMPLATE = "https://huggingface.co/{repo}/resolve/{revision}/{filename}"

MODELS = {
    "tiny": {
        "filename": "tiny.onnx",
        "sha256": "e1cbd1ee493dd5ee3a2168925b197769d8a287cc5bfd403a1961bf92769af81e",
        "bytes": 145200,
        "params": 28078,
        "caches": "4 tensors: [1,512], [1,512], [1,24,20], [1,24,20]",
        "throughput": "~21.5x realtime on native CPU",
    },
    "base": {
        "filename": "base.onnx",
        "sha256": "1875884b9643d5e41024cd108cf180a6223e7a499d3252f03fd9afa9d8ea703d",
        "bytes": 440602,
        "params": 101078,
        "caches": "5 tensors: [1,512], [1,512], [1,36,36] x3",
        "throughput": "~14x realtime on native CPU",
    },
    "small": {
        "filename": "small.onnx",
        "sha256": "02986810bd4ecfa0b1faf3d69cf874739068ab8579f6e8ebf0671cd102f0bf86",
        "bytes": 866956,
        "params": 207282,
        "caches": "5 tensors: [1,512], [1,512], [1,48,48] x3",
        "throughput": "~10.2x realtime on native CPU",
    },
}


def model_url(tier: str, base_url: str | None = None) -> str:
    """Return the download URL for a tier. `base_url` overrides the HF host
    (e.g. an internal mirror); HF_ENDPOINT is honoured when set."""
    meta = MODELS[tier]
    if base_url:
        root = base_url.rstrip("/")
        if "{filename}" in root:
            return root.format(filename=meta["filename"])
        return f"{root}/{meta['filename']}"
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    default = MODEL_URL_TEMPLATE.format(
        repo=HF_MODEL_REPO, revision=HF_MODEL_REVISION, filename=meta["filename"]
    )
    if endpoint != "https://huggingface.co":
        return f"{endpoint.rstrip('/')}/{HF_MODEL_REPO}/resolve/{HF_MODEL_REVISION}/{meta['filename']}"
    return default
