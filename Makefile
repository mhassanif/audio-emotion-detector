IMAGE_NAME = nlp-service
SERVICE_NAME = nlp-service
AUDIO_DIR = audio_samples

.PHONY: build up down restart logs status audio text both batch-audio batch-text shell clean help api-test

help:
	@echo "Available commands:"
	@echo "  make build               - Build the Docker image"
	@echo "  make up                  - Start the stack (API + Prom + Grafana)"
	@echo "  make down                - Stop the stack"
	@echo "  make logs                - View container logs"
	@echo "  make api-test AUDIO=file - Test API with a file"
	@echo "  make shell               - Open a shell inside the container"
	@echo "  make status              - Check container status"
	@echo "  make clean               - Remove Docker artifacts"

build:
	docker-compose build

up:
	docker-compose up -d
	@echo "Services started:"
	@echo "  - Streamlit UI: http://localhost:8501 (Use this!)"
	@echo "  - NLP API:      http://localhost:8000/docs"
	@echo "  - Grafana:      http://localhost:3000 (admin/admin)"
	@echo "  - Prometheus:   http://localhost:9090"

down:
	docker-compose down

restart: down up

logs:
	docker-compose logs -f

status:
	docker-compose ps

# Test the API with a sample file
api-test:
	@if [ -z "$(AUDIO)" ]; then echo "Error: AUDIO argument is required. Usage: make api-test AUDIO=audio_samples/file.wav"; exit 1; fi
	curl -X POST "http://localhost:8000/analyze" \
	-H "accept: application/json" \
	-H "Content-Type: multipart/form-data" \
	-F "file=@$(AUDIO)"

# Legacy CLI commands (still work via exec)
audio:
	@if [ -z "$(AUDIO)" ]; then echo "Error: AUDIO argument is required. Usage: make audio AUDIO=filename.wav"; exit 1; fi
	docker-compose exec $(SERVICE_NAME) python3 Intent_detector.py $(AUDIO)

text:
	@if [ -z "$(AUDIO)" ]; then echo "Error: AUDIO argument is required. Usage: make text AUDIO=filename.wav"; exit 1; fi
	docker-compose exec $(SERVICE_NAME) python3 text.py $(AUDIO) --pretty

both:
	@if [ -z "$(AUDIO)" ]; then echo "Error: AUDIO argument is required. Usage: make audio AUDIO=filename.wav"; exit 1; fi
	@echo "======================================================================"
	@echo "  Running BOTH Audio + Text Analysis"
	@echo "======================================================================"
	docker-compose exec $(SERVICE_NAME) python3 Intent_detector.py $(AUDIO)

shell:
	docker-compose exec $(SERVICE_NAME) /bin/bash

# Batch placeholders
batch-audio:
	docker-compose exec $(SERVICE_NAME) bash -c 'for f in audio_samples/*; do echo "Processing $$f"; python3 Intent_detector.py "$$f"; done'

batch-text:
	docker-compose exec $(SERVICE_NAME) bash -c 'for f in audio_samples/*; do echo "Processing $$f"; python3 text.py "$$f"; done'

clean:
	docker-compose down --rmi local
