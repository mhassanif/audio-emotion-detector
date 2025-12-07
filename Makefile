.PHONY: help build up down restart shell logs clean audio text both batch-audio batch-text

help:
	@echo "Emotion Detection Commands"
	@echo "=========================="
	@echo ""
	@echo "Setup:"
	@echo "  make build       - Build Docker image"
	@echo "  make up          - Start container"
	@echo "  make down        - Stop container"
	@echo "  make restart     - Restart container"
	@echo ""
	@echo "Analysis:"
	@echo "  make audio AUDIO=file.wav   - Audio emotion detection"
	@echo "  make text AUDIO=file.wav    - Text sentiment analysis"
	@echo "  make both AUDIO=file.wav    - Run both"
	@echo ""
	@echo "Batch:"
	@echo "  make batch-audio            - Process all files (audio)"
	@echo "  make batch-text             - Process all files (text)"
	@echo ""
	@echo "Utilities:"
	@echo "  make shell       - Open bash shell"
	@echo "  make logs        - View logs"
	@echo "  make clean       - Remove everything"
	@echo ""

build:
	@mkdir -p audio_samples outputs
	docker-compose build

up:
	@mkdir -p audio_samples outputs
	docker-compose up -d
	@echo "✓ Container started"

down:
	docker-compose down

restart:
	docker-compose restart

shell:
	docker-compose exec emotion-detector /bin/bash

logs:
	docker-compose logs -f

audio:
ifndef AUDIO
	@echo "Usage: make audio AUDIO=audio_samples/file.wav"
else
	docker-compose exec emotion-detector python Intent_detector.py $(AUDIO)
endif

text:
ifndef AUDIO
	@echo "Usage: make text AUDIO=audio_samples/file.wav"
else
	docker-compose exec emotion-detector python text.py $(AUDIO) --pretty
endif

both:
ifndef AUDIO
	@echo "Usage: make both AUDIO=audio_samples/file.wav"
else
	@echo "=== Audio Emotion ==="
	@docker-compose exec emotion-detector python Intent_detector.py $(AUDIO)
	@echo ""
	@echo "=== Text Sentiment ==="
	@docker-compose exec emotion-detector python text.py $(AUDIO) --pretty
endif

batch-audio:
	docker-compose exec emotion-detector bash -c \
		'for f in audio_samples/*.{wav,mp3,m4a}; do [ -f "$$f" ] && python Intent_detector.py "$$f"; done'

batch-text:
	docker-compose exec emotion-detector bash -c \
		'for f in audio_samples/*.{wav,mp3,m4a}; do [ -f "$$f" ] && python text.py "$$f" --pretty; done'

clean:
	docker-compose down -v
	docker rmi emotion-detection-emotion-detector 2>/dev/null || true
	@echo "✓ Cleaned"