FROM python:3.12-slim

# Install Tesseract OCR for scanned PDF support.
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

# Ensure local data directory exists and run as a non-root user.
RUN useradd --create-home appuser && mkdir -p /app/data/raw /app/data/index && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
