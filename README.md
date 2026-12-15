# ClearVoice Live — Cloud AI Server

Free inference server for the **ClearVoice Live** Chrome extension. It removes
background music from mono center audio in real time using the tiny
[FastEnhancer](https://github.com/hernan-lc/fastenhancer-students) student models
exported to ONNX ([melser/fastenhancer-students-onnx](https://huggingface.co/melser/fastenhancer-students-onnx))
running on ONNX Runtime CPU.

- WebSocket endpoint: `/ws` (protocol v1, 48 kHz mono, 512-sample float32 LE hops)
- Health check: `/healthz`
- Default tier: `tiny` (set `FASTENHANCER_MODEL` to `tiny`, `base`, or `small`)
- Models are downloaded and SHA-256 verified at image build time; the browser
  extension ships no weights.
- Audio is processed in memory only — nothing is stored, recorded, or logged.

## Deploy

**Free Render Web Service (recommended):** from the extension repo run

```powershell
$env:GITHUB_TOKEN   = "ghp_..."   # classic token with 'repo' scope
$env:RENDER_API_KEY = "rnd_..."   # Render API key
python cloud/deploy_render.py
```

The script publishes these server files to a public GitHub repo
(`<you>/clearvoice-live-cloud`), creates a free Docker web service on Render
(`render.yaml` is included), waits for `/healthz`, and writes the service URL
into the extension.

**Hugging Face Docker Space:** works with a PRO subscription (free accounts now
get `402 Payment Required` when creating Docker Spaces on `cpu-basic`):

```bash
python cloud/deploy.py --repo-id <your-hf-username>/clearvoice-live
```

Free instances sleep after a period of inactivity and cold-start on the next
request (roughly 30–60 s); the extension retries automatically and shows
"Connecting to Cloud" while the server wakes up, with local DSP fallback
playing meanwhile.
