---
title: ClearVoice Live Cloud
emoji: 🎙️
colorFrom: teal
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Free FastEnhancer vocal isolation for ClearVoice Live
---

# ClearVoice Live — Cloud AI Server

Free CPU inference server for the **ClearVoice Live** Chrome extension. It removes
background music from mono center audio in real time using the tiny
[FastEnhancer](https://github.com/hernan-lc/fastenhancer-students) student models
exported to ONNX ([melser/fastenhancer-students-onnx](https://huggingface.co/melser/fastenhancer-students-onnx))
running on ONNX Runtime CPU.

- WebSocket endpoint: `/ws` (protocol v1, 48 kHz mono, 512-sample float32 LE hops)
- Health check: `/healthz`
- Default tier: `base` (set `FASTENHANCER_MODEL` to `tiny`, `base`, or `small`)
- Models are downloaded and SHA-256 verified at image build time; the browser
  extension ships no weights.
- Audio is processed in memory only — nothing is stored, recorded, or logged.

This Space is intended to be deployed with the helper in the extension repo:

```bash
python cloud/deploy.py --repo-id <your-hf-username>/clearvoice-live
```

Free CPU Basic Spaces sleep after a period of inactivity and cold-start on the
next request; the extension retries automatically and shows "Connecting to
Cloud" while the Space wakes up.
