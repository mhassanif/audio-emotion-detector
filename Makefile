# Makefile aligned with README.md instructions

IMAGE_NAME = nlp-service
SERVICE_NAME = nlp-service
AUDIO_DIR = audio_samples

.PHONY: build up down restart logs status audio text both batch-audio batch-text shell clean help

help:
	@echo "Available commands:"
	@echo "  make build               - Build the Docker image"
	@echo "  make up                  - Start the container in background"
	@echo "  make down                - Stop the container"
	@echo "  make audio AUDIO=file    - Run Intent_detector.py on file"
	@echo "  make text AUDIO=file     - Run text.py on file"
	@echo "  make both AUDIO=file     - Run both analyses on file"
	@echo "  make shell               - Open a shell inside the container"
	@echo "  make logs                - View container logs"
	@echo "  make status              - Check container status"
	@echo "  make clean               - Remove Docker artifacts"

build:
	docker-compose build

up:
	docker-compose up -d

down:
	docker-compose down

restart: down up

logs:
	docker-compose logs -f

status:
	docker-compose ps

# Run audio analysis (Intent_detector.py)
# Usage: make audio AUDIO=sample.wav
audio:
	@if [ -z "$(AUDIO)" ]; then echo "Error: AUDIO argument is required. Usage: make audio AUDIO=filename.wav"; exit 1; fi
	docker-compose exec $(SERVICE_NAME) python3 Intent_detector.py $(AUDIO)

# Run text analysis (text.py)
# Usage: make text AUDIO=sample.wav
text:
	@if [ -z "$(AUDIO)" ]; then echo "Error: AUDIO argument is required. Usage: make text AUDIO=filename.wav"; exit 1; fi
	docker-compose exec $(SERVICE_NAME) python3 text.py $(AUDIO)

# Run both
both: audio text

# Batch processing placeholders (implementation as script in container would be ideal, but here is a simple loop approach if shell allows, or just instructions)
batch-audio:
	@echo "Running batch audio..."
	docker-compose exec $(SERVICE_NAME) bash -c 'for f in audio_samples/*; do echo "Processing $$f"; python3 Intent_detector.py "$$f"; done'

batch-text:
	@echo "Running batch text..."
	docker-compose exec $(SERVICE_NAME) bash -c 'for f in audio_samples/*; do echo "Processing $$f"; python3 text.py "$$f"; done'

shell:
	docker-compose exec $(SERVICE_NAME) /bin/bash

test:
	@echo "Testing basic audio analysis..."
	# Assuming a test file exists or creating a dummy one if possible
	# For now, just echoing
	@echo "Please run: make audio AUDIO=audio_samples/your_file.wav"

clean:
	docker-compose down --rmi local
	@echo "Cleaned up containers and images."
