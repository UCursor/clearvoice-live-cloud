#!/usr/bin/env python3
"""Download and verify FastEnhancer ONNX weights for the cloud server.

This runs on the SERVER only (Docker build or local setup). The extension
never contains or downloads these files.

Usage:
    python download_model.py                       # all tiers -> /app/model
    python download_model.py --out ./models        # local directory
    python download_model.py --tiers tiny,base     # subset
    python download_model.py --verify-only         # verify existing files
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from model_meta import DEFAULT_MODEL_DIR, MODELS, SUPPORTED_TIERS, model_url

USER_AGENT = "clearvoice-live-model-fetcher/1.0"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_file(path: Path, tier: str) -> tuple[bool, str]:
    """Return (ok, reason)."""
    meta = MODELS[tier]
    if not path.is_file():
        return False, "missing"
    size = path.stat().st_size
    if size != meta["bytes"]:
        return False, f"size {size} != expected {meta['bytes']}"
    digest = sha256_file(path)
    if digest != meta["sha256"]:
        return False, f"sha256 {digest} != expected {meta['sha256']}"
    return True, "ok"


def download_tier(tier: str, out_dir: Path, base_url: str | None, *, retries: int = 3) -> None:
    meta = MODELS[tier]
    dest = out_dir / meta["filename"]
    ok, reason = verify_file(dest, tier)
    if ok:
        print(f"[models] {tier}: already present and verified ({meta['bytes']} bytes)")
        return
    if dest.exists():
        print(f"[models] {tier}: existing file failed verification ({reason}); re-downloading")

    url = model_url(tier, base_url)
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        tmp_fd, tmp_name = tempfile.mkstemp(prefix=f".{meta['filename']}.", suffix=".part", dir=str(out_dir))
        tmp_path = Path(tmp_name)
        try:
            print(f"[models] {tier}: downloading {url} (attempt {attempt}/{retries})")
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            started = time.monotonic()
            total = 0
            with urllib.request.urlopen(request, timeout=120) as response, os.fdopen(tmp_fd, "wb") as out:
                tmp_fd = -1
                while True:
                    block = response.read(64 * 1024)
                    if not block:
                        break
                    out.write(block)
                    total += len(block)
                    if total > meta["bytes"] * 2:
                        raise ValueError(f"download is unexpectedly large ({total} bytes)")
            elapsed = max(0.001, time.monotonic() - started)
            ok, reason = verify_file(tmp_path, tier)
            if not ok:
                raise ValueError(f"verification failed: {reason}")
            os.replace(tmp_path, dest)
            print(
                f"[models] {tier}: saved {dest} ({meta['bytes']} bytes, "
                f"sha256 {meta['sha256'][:16]}…, {elapsed:.1f}s)"
            )
            return
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            last_error = exc
            print(f"[models] {tier}: attempt {attempt} failed: {exc}", file=sys.stderr)
            time.sleep(min(8, 2 * attempt))
        finally:
            if tmp_fd != -1:
                try:
                    os.close(tmp_fd)
                except OSError:
                    pass
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
    raise SystemExit(
        f"[models] ERROR: could not download {tier}.onnx ({last_error}).\n"
        f"         URL: {url}\n"
        f"         If huggingface.co is blocked in your network, set HF_ENDPOINT to a mirror "
        f"(for example https://hf-mirror.com) and rebuild, or pass --base-url."
    )


def parse_tiers(raw: str) -> list[str]:
    tiers = [part.strip().lower() for part in raw.split(",") if part.strip()]
    if not tiers:
        raise SystemExit("No tiers given.")
    unknown = [t for t in tiers if t not in SUPPORTED_TIERS]
    if unknown:
        raise SystemExit(f"Unknown tier(s): {', '.join(unknown)}. Choose from: {', '.join(SUPPORTED_TIERS)}")
    # Preserve canonical order, drop duplicates.
    return [t for t in SUPPORTED_TIERS if t in tiers]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download and verify FastEnhancer ONNX models (server-side only).")
    parser.add_argument("--tiers", default=",".join(SUPPORTED_TIERS), help="Comma-separated tiers: tiny,base,small")
    parser.add_argument("--out", default=DEFAULT_MODEL_DIR, help="Output directory for .onnx files")
    parser.add_argument("--base-url", default=None, help="Override model URL or base directory (mirror)")
    parser.add_argument("--verify-only", action="store_true", help="Verify existing files without downloading")
    args = parser.parse_args(argv)

    tiers = parse_tiers(args.tiers)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    failures = []
    for tier in tiers:
        dest = out_dir / MODELS[tier]["filename"]
        if args.verify_only:
            ok, reason = verify_file(dest, tier)
            print(f"[models] {tier}: {'OK' if ok else 'FAILED — ' + reason}")
            if not ok:
                failures.append(tier)
        else:
            download_tier(tier, out_dir, args.base_url)
    if failures:
        return 1
    total = sum(MODELS[t]["bytes"] for t in tiers)
    print(f"[models] all {len(tiers)} model(s) ready in {out_dir} ({total} bytes total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
