FROM python:3.11-slim

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY automation ./automation
COPY scripts ./scripts

ENV PORT=8787
ENV UPLOAD_IMAGE_URL=https://hahaha123456.zeabur.app/upload-image

EXPOSE 8787

CMD ["python", "scripts/compositor_service.py"]
