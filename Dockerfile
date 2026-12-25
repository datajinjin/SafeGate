# syntax=docker/dockerfile:1
# SafeGate gateway with the int8 ONNX model: onnxruntime only, no torch.
#
#   make onnx                      # once, on a machine with torch: writes models/lora-small-greet31-inddc-rt-s13/onnx/
#   docker build -t safegate .
#   docker run --rm -p 8000:8000 -v "$PWD/models:/app/models:ro" safegate
#
# The model is mounted, not copied: models/ is not in the repository, and the image stays the same when the model
# changes. The gateway finds the model's threshold in eval/results/, which is copied in.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY pyproject.toml README.md ./
COPY safegate ./safegate
# serve extra + onnxruntime + the tokenizer part of transformers (same pins as pyproject.toml).
# Behind a TLS-inspecting proxy, pass its CA for this step only (not stored in the image):
#   docker build --secret id=proxy_ca,src=/path/to/ca.crt -t safegate .
RUN --mount=type=secret,id=proxy_ca,target=/run/secrets/proxy_ca,required=false \
    if [ -f /run/secrets/proxy_ca ]; then export PIP_CERT=/run/secrets/proxy_ca; fi \
    && pip install ".[serve]" "onnxruntime==1.29.0" "transformers==5.26.0" \
    && useradd --create-home safegate && mkdir -p runs && chown safegate runs
COPY eval/results ./eval/results

USER safegate
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')"
CMD ["uvicorn", "safegate.gateway:app", "--host", "0.0.0.0", "--port", "8000"]
