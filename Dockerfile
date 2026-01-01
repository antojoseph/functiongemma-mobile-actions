FROM --platform=linux/amd64 python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir torch safetensors sentencepiece && \
    pip install --no-cache-dir -U ai-edge-torch-nightly ai-edge-litert-nightly

COPY convert_docker.py .

CMD ["python", "convert_docker.py"]
