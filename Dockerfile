# ClearVoice Live — free cloud inference server.
#
# Works on Render's free Web Service (Docker, 0.1 CPU / 512 MB, no card) and on
# any container host (including a Hugging Face Docker Space with PRO).
#
# Build downloads the three tiny FastEnhancer student ONNX weights from the
# Hugging Face model repo into the image and verifies their SHA-256. The Chrome
# extension itself ships no model weights and does no AI inference locally.
FROM python:3.11-slim

# FASTENHANCER_MODEL defaults to the fastest "tiny" student so a 0.1-CPU free
# instance keeps up with real-time audio. Override with "base" or "small" on
# stronger hardware (Render dashboard env var / docker build arg).
ARG FASTENHANCER_MODEL=tiny
ARG FASTENHANCER_TIERS="tiny,base,small"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    FASTENHANCER_MODEL=${FASTENHANCER_MODEL} \
    FASTENHANCER_MODEL_DIR=/app/model \
    FASTENHANCER_THREADS=1 \
    FASTENHANCER_WORKERS=1 \
    PORT=7860

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Model download + verification happen at image build time so cold starts do
# not need network access to huggingface.co. Set HF_ENDPOINT to use a mirror.
COPY model_meta.py download_model.py ./
RUN python download_model.py --tiers "${FASTENHANCER_TIERS}" --out /app/model \
    && python download_model.py --tiers "${FASTENHANCER_TIERS}" --out /app/model --verify-only

COPY engine.py app.py ./

# Run as an unprivileged user.
RUN useradd --create-home --uid 1000 --shell /usr/sbin/nologin appuser \
    && chown -R appuser:appuser /app
USER appuser

# Render (and most PaaS hosts) inject PORT; local Docker / HF default to 7860.
EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os,urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT','7860') + '/healthz', timeout=4).status == 200 else 1)"

CMD ["sh", "-c", "exec uvicorn app:app --host 0.0.0.0 --port ${PORT:-7860} --proxy-headers --forwarded-allow-ips='*' --ws websockets --ws-max-size 65536"]
