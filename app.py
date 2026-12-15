"""ClearVoice Live — free cloud AI vocal isolation server.

Deploy as a public Hugging Face Docker Space (free CPU Basic tier) or run
locally:

    pip install -r requirements.txt
    python download_model.py --out ./model
    FASTENHANCER_MODEL_DIR=./model FASTENHANCER_MODEL=base uvicorn app:app --port 7860

WebSocket protocol (protocol v1, see /ws):
  server -> client (text):  {"type":"hello","protocol":1,"model":"base","sampleRate":48000,"hop":512}
  client -> server (text):  {"type":"ping","id":"p1","t":123.4}      -> {"type":"pong","id":"p1","t":123.4}
  client -> server (text):  {"type":"reset"}                          -> {"type":"reset-ok"}
  client -> server (bytes): 2048 bytes = 512 little-endian float32 mono samples @ 48 kHz
  server -> client (bytes): 2048 bytes = 512 little-endian float32 raw model output
  For every binary input chunk the server returns exactly one binary output chunk.
  The first output chunk is the model's warm-up hop; the client discards it and
  aligns later chunks one hop earlier (FastEnhancer streaming delay).

No audio is stored or logged. The browser extension sends only mono center audio.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse

from engine import EngineCache, ModelError, configured_tier
from model_meta import CHUNK_BYTES, CHUNK_FRAMES, HOP, PROTOCOL_VERSION, SAMPLE_RATE, SUPPORTED_TIERS

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("clearvoice")

TIER = configured_tier()
WORKERS = max(1, int(os.environ.get("FASTENHANCER_WORKERS", "2")))
MAX_MESSAGE_BYTES = 64 * 1024

ENGINE_CACHE = EngineCache()
RUNTIME: dict[str, Any] = {"ready": False, "error": None, "tier": TIER, "executor": None}


def _load_engine_sync() -> None:
    try:
        ENGINE_CACHE.get(TIER)
        RUNTIME["ready"] = True
        RUNTIME["error"] = None
        logger.info("Loaded FastEnhancer tier=%s (protocol=%s, hop=%s)", TIER, PROTOCOL_VERSION, HOP)
    except ModelError as exc:
        RUNTIME["ready"] = False
        RUNTIME["error"] = str(exc)
        logger.error("Model failed to load: %s", exc)
    except Exception as exc:  # noqa: BLE001
        RUNTIME["ready"] = False
        RUNTIME["error"] = f"Unexpected model loading error: {exc}"
        logger.exception("Unexpected error while loading model")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info(
        "Starting ClearVoice cloud server: tier=%s workers=%s tiers_available=%s",
        TIER,
        WORKERS,
        ",".join(SUPPORTED_TIERS),
    )
    # One bounded inference pool per app lifetime (created on startup, not at
    # import time, so tests/tools can import this module safely).
    executor = ThreadPoolExecutor(max_workers=WORKERS, thread_name_prefix="cv-infer")
    RUNTIME["executor"] = executor
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(None, _load_engine_sync)
    try:
        yield
    finally:
        RUNTIME["executor"] = None
        executor.shutdown(wait=False, cancel_futures=True)


app = FastAPI(title="ClearVoice Live Cloud", version="1.0.0", lifespan=lifespan, docs_url=None, redoc_url=None)


def health_payload() -> dict[str, Any]:
    return {
        "ok": bool(RUNTIME["ready"]),
        "service": "clearvoice-live-cloud",
        "protocol": PROTOCOL_VERSION,
        "model": TIER,
        "sampleRate": SAMPLE_RATE,
        "hop": HOP,
        "engine": "onnxruntime",
        "error": RUNTIME["error"],
    }


@app.get("/healthz")
async def healthz() -> JSONResponse:
    payload = health_payload()
    return JSONResponse(payload, status_code=200 if payload["ok"] else 503)


@app.get("/")
async def index() -> HTMLResponse:
    ok = bool(RUNTIME["ready"])
    status = "ready" if ok else "unavailable"
    html = f"""<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>ClearVoice Live Cloud</title>
    <style>
      body {{
        margin: 0; min-height: 100vh; display: grid; place-items: center;
        background: #080c11; color: #e8eef5;
        font: 15px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      }}
      main {{ max-width: 520px; padding: 32px; }}
      h1 {{ margin: 0 0 6px; font-size: 22px; letter-spacing: -0.02em; }}
      p {{ margin: 6px 0; color: #93a4b8; }}
      code {{ background: rgba(148,163,184,.12); padding: 2px 6px; border-radius: 6px; color: #99f6e4; }}
      .dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 7px;
              background: {"#34d399" if ok else "#f87171"}; box-shadow: 0 0 10px {"#34d399" if ok else "#f87171"}; }}
      dl {{ display: grid; grid-template-columns: auto 1fr; gap: 4px 14px; margin-top: 18px;
            padding: 14px 16px; border: 1px solid rgba(148,163,184,.16); border-radius: 12px;
            background: rgba(15,23,32,.7); }}
      dt {{ color: #6f8093; }} dd {{ margin: 0; font-family: ui-monospace, Consolas, monospace; font-size: 13px; }}
    </style>
  </head>
  <body>
    <main>
      <h1>ClearVoice Live — Cloud AI</h1>
      <p><span class="dot"></span>Service status: <strong>{status}</strong></p>
      <p>This is the free inference server for the ClearVoice Live Chrome extension.
         It removes background music from mono center audio using FastEnhancer streaming.</p>
      <dl>
        <dt>WebSocket</dt><dd>/ws</dd>
        <dt>Protocol</dt><dd>v{PROTOCOL_VERSION}</dd>
        <dt>Model</dt><dd>{TIER}</dd>
        <dt>Audio</dt><dd>{SAMPLE_RATE} Hz · mono · hop {HOP} · float32 LE</dd>
      </dl>
      <p>Audio is processed in memory only and never stored or logged. Paste this
         site's address (<code>https://&lt;this-space&gt;.hf.space</code>) into the extension popup.</p>
    </main>
  </body>
</html>
"""
    return HTMLResponse(html, headers={"Cache-Control": "no-store"})


def _protocol_error(message: str) -> str:
    return json.dumps({"type": "error", "code": "protocol", "message": message})


@app.websocket("/ws")
async def websocket_audio(websocket: WebSocket) -> None:
    await websocket.accept()

    loop = asyncio.get_running_loop()
    try:
        if not RUNTIME["ready"]:
            # Retry loading once (e.g. transient storage delay on cold start).
            await loop.run_in_executor(None, _load_engine_sync)
        if not RUNTIME["ready"]:
            await websocket.send_text(
                json.dumps(
                    {
                        "type": "error",
                        "code": "server",
                        "message": f"Model is unavailable on the server: {RUNTIME['error'] or 'not loaded'}",
                    }
                )
            )
            await websocket.close(code=1011)
            return
        engine = await loop.run_in_executor(None, ENGINE_CACHE.get, TIER)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to obtain engine for connection")
        try:
            await websocket.send_text(
                json.dumps({"type": "error", "code": "server", "message": f"Server engine error: {exc}"})
            )
            await websocket.close(code=1011)
        except Exception:  # noqa: BLE001
            pass
        return

    client_host = websocket.client.host if websocket.client else "?"
    logger.info("WebSocket connected from %s", client_host)

    caches = engine.new_state()

    try:
        await websocket.send_text(
            json.dumps(
                {
                    "type": "hello",
                    "protocol": PROTOCOL_VERSION,
                    "model": engine.tier,
                    "sampleRate": SAMPLE_RATE,
                    "hop": HOP,
                }
            )
        )

        while True:
            message = await websocket.receive()
            msg_type = message.get("type")
            if msg_type == "websocket.disconnect":
                break

            data = message.get("bytes")
            text = message.get("text")

            if data is not None:
                if len(data) != CHUNK_BYTES:
                    await websocket.send_text(
                        _protocol_error(
                            f"Expected {CHUNK_BYTES}-byte float32 chunk ({CHUNK_FRAMES} samples), got {len(data)} bytes."
                        )
                    )
                    await websocket.close(code=1003)
                    break

                samples = np.frombuffer(data, dtype="<f4")
                if samples.shape[0] != CHUNK_FRAMES:
                    await websocket.send_text(_protocol_error("Malformed float32 chunk."))
                    await websocket.close(code=1003)
                    break
                samples = np.ascontiguousarray(samples, dtype=np.float32)

                executor = RUNTIME.get("executor")
                if executor is None:
                    raise RuntimeError("Inference executor is not running.")
                raw, caches = await loop.run_in_executor(executor, engine.process_chunk, caches, samples)
                await websocket.send_bytes(np.ascontiguousarray(raw, dtype="<f4").tobytes())
                continue

            if text is not None:
                if len(text) > MAX_MESSAGE_BYTES:
                    await websocket.send_text(_protocol_error("Text message too large."))
                    await websocket.close(code=1009)
                    break
                try:
                    payload = json.loads(text)
                except (json.JSONDecodeError, ValueError):
                    await websocket.send_text(_protocol_error("Invalid JSON message."))
                    continue
                if not isinstance(payload, dict):
                    await websocket.send_text(_protocol_error("Message must be a JSON object."))
                    continue

                kind = payload.get("type")
                if kind == "ping":
                    await websocket.send_text(
                        json.dumps({"type": "pong", "id": payload.get("id"), "t": payload.get("t")})
                    )
                elif kind == "reset":
                    caches = engine.new_state()
                    await websocket.send_text(json.dumps({"type": "reset-ok"}))
                else:
                    await websocket.send_text(_protocol_error(f"Unknown message type: {kind!r}"))
                continue

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected (%s)", client_host)
    except Exception:  # noqa: BLE001
        logger.exception("WebSocket error (%s)", client_host)
        try:
            await websocket.close(code=1011)
        except Exception:  # noqa: BLE001
            pass
    finally:
        # Release per-connection cache references promptly.
        caches = []
