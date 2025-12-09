# 🎭 Multi-Modal Emotion Detection System

A fully Dockerized, monitored, and UI-enabled system for analyzing emotions in audio files.

---

## 🚀 Quick Start (Production Ready)

**One command to rule them all:**

```bash
# 1. Build the images (API + UI)
make build

# 2. Start the Full Stack (API, UI, Grafana, Prometheus)
make up
```

Once started, open these links in your browser:

| Service | URL | Login | Description |
|---------|-----|-------|-------------|
| **Streamlit UI** | [http://localhost:8501](http://localhost:8501) | - | **Start Here!** Drag & drop audio files. |
| **Grafana** | [http://localhost:3000](http://localhost:3000) | `admin`/`admin` | View "NLP Dashboard" for live metrics. |
| **API Docs** | [http://localhost:8000/docs](http://localhost:8000/docs) | - | Technical API documentation. |
| **Prometheus** | [http://localhost:9090](http://localhost:9090) | - | Raw metric data. |

---

## 🏗️ Architecture

This project is now a microservice architecture:

1.  **NLP Service (`nlp-service`)**: FastAPI backend. Loads models **once** at startup. Exposes `/analyze` endpoint and `/metrics`.
2.  **Frontend (`frontend`)**: Streamlit app. Provides a user-friendly interface to upload files and view results.
3.  **Prometheus**: Scrapes metrics from `nlp-service` every 15s.
4.  **Grafana**: Visualizes those metrics in a pre-configured Dashboard.

---

## 📊 Monitoring & Metrics

We track real business and performance metrics:

-   **Customer Satisfaction**: Is the caller Happy, Sad, or Neutral?
-   **Latency**: How long does inference take?
-   **Confidence**: How sure is the model?
-   **Error Rate**: Are any requests failing?

**To see metrics:**
1.  Open **Grafana** ([http://localhost:3000](http://localhost:3000)).
2.  Go to **Dashboards** -> **NLP Dashboard**.
3.  Upload a few files in the **Streamlit UI** to generate traffic.
4.  Watch the graphs update in real-time!

*(Note: CPU inference is slow (~30s), so be patient for data points to appear)*

---

## 🛠️ Commands (Makefile)

| Command | Description |
|---------|-------------|
| `make build` | Rebuilds all Docker images. Run this if you change code. |
| `make up` | Starts the entire monitoring stack. |
| `make down` | Stops and removes containers. |
| `make logs` | View logs from all services (Press Ctrl+C to exit). |
| `make api-test AUDIO=file.wav` | Manually test the API via CLI using `curl`. |
| `make shell` | Open a shell inside the `nlp-service` container for debugging. |

---

## 📋 Prerequisites

-   **Docker Desktop** (with 4GB+ RAM allocated)
-   **Audio Files**: WAV, MP3, or M4A format (16kHz recommended, but auto-converted).

---

## 📁 Project Structure

```
.
├── 📄 docker-compose.yml      # Orchestration of 4 services
├── 📄 Makefile               # Shortcut commands
├── 📄 README.md              # This file
│
├── 📂 nlp-service/           # Backend
│   ├── Dockerfile
│   ├── api.py               # FastAPI entrypoint
│   ├── Intent_detector.py   # Core Logic
│   └── requirements.txt
│
├── 📂 frontend/              # UI
│   ├── Dockerfile.frontend
│   ├── ui.py                # Streamlit App
│   └── requirements-frontend.txt
│
└── 📂 monitoring/            # Observability
    ├── prometheus.yml
    └── grafana/
        ├── provisioning/    # Auto-load dashboards
        └── dashboards/      # JSON dashboard definitions
```

---

## 🐛 Troubleshooting

**"Latency graph is empty!"**
-   The dashboard uses a 5-minute average. If you only process 1 file, it might take a moment to show up as a smooth line. Process 3-4 files to see a trend.

**"Upload failed in UI"**
-   Check `make logs`. The backend might be busy processing the previous file (CPU allows 1 concurrent request by default).

**"Model download is slow"**
-   The first run downloads ~2GB of models to `./model_cache`. This is a one-time process.

## Screenshots

![Dashboard](screenshots/dashboard.png)
![API's](screenshots/apis.png)
![Grafana](screenshots/grafana.png)
![Prometheus](screenshots/prometheus.png)
