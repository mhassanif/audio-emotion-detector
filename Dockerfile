# Base image
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Install system dependencies
# libsndfile1: for soundfile
# ffmpeg: for librosa/audio processing
# build-essential: for compiling some python packages if needed
RUN apt-get update && apt-get install -y \
    libsndfile1 \
    ffmpeg \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for caching
COPY requirements.txt .

# Install python dependencies
# Using --no-cache-dir to keep image small
# Installing torch CPU version separately to save space
# Upgrade pip to handle metadata inconsistencies better
RUN pip install --upgrade pip \
    && pip install "typing-extensions>=4.10.0" \
    && pip install --no-cache-dir "torch>=2.6.0" --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application
COPY . .

# Set environment variables
# HF_HOME: Cache directory for Hugging Face models
# XDG_CACHE_HOME: For Whisper and other tools
# SENTENCE_TRANSFORMERS_HOME: For sentence-transformers
ENV HF_HOME=/app/model_cache \
    XDG_CACHE_HOME=/app/model_cache \
    SENTENCE_TRANSFORMERS_HOME=/app/model_cache \
    PYTHONUNBUFFERED=1

# Default command (starts API server)
EXPOSE 8000
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
