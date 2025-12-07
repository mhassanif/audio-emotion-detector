# Emotion Detection System
FROM python:3.11.9-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    ffmpeg \
    libsndfile1 \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python packages
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Set cache location
ENV HF_HOME=/app/.cache

# Pre-download models
RUN echo "Loading models..." && \
    python -c "from transformers import AutoFeatureExtractor, AutoModelForAudioClassification; \
    print('Loading emotion model...'); \
    AutoFeatureExtractor.from_pretrained('superb/wav2vec2-base-superb-er'); \
    AutoModelForAudioClassification.from_pretrained('superb/wav2vec2-base-superb-er'); \
    print('✓ Emotion model loaded')" && \
    \
    python -c "from transformers import pipeline; \
    print('Loading speech model...'); \
    asr = pipeline('automatic-speech-recognition', model='openai/whisper-small', device=-1); \
    print('✓ Speech model loaded')" && \
    \
    python -c "from transformers import AutoTokenizer, AutoModelForSequenceClassification; \
    print('Loading sentiment model...'); \
    AutoTokenizer.from_pretrained('cardiffnlp/twitter-roberta-base-sentiment-latest'); \
    AutoModelForSequenceClassification.from_pretrained('cardiffnlp/twitter-roberta-base-sentiment-latest'); \
    print('✓ Sentiment model loaded')" && \
    \
    echo "✓ All models loaded successfully"

# Copy app files
COPY Intent_detector.py text.py ./

# Create directories
RUN mkdir -p audio_samples outputs

CMD ["tail", "-f", "/dev/null"]