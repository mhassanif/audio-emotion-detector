from fastapi import FastAPI, UploadFile, File, HTTPException
from prometheus_fastapi_instrumentator import Instrumentator
from prometheus_client import Counter, Histogram
import shutil
import os
import time
from Intent_detector import MultimodalCallAnalyzer

# Initialize FastAPI app
app = FastAPI(title="NLP Emotion Service", description="Analyzes emotion in audio files")

# Metadata
SERVICE_NAME = "nlp_service"

# --- Metrics ---
# Track total calls processed
CALLS_PROCESSED = Counter(
    "nlp_calls_processed_total",
    "Total number of audio calls processed"
)

# Track detected emotions (Business Metric)
EMOTION_DETECTED = Counter(
    "nlp_emotion_detected_total",
    "Total emotions detected",
    ["emotion"]  # Label: happy, sad, neural
)

# Track Model Confidence (Scientific Metric)
EMOTION_CONFIDENCE = Histogram(
    "nlp_model_confidence",
    "Model confidence score (0.0 - 1.0)",
    buckets=[0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
)

# Track API Errors
API_ERRORS = Counter(
    "nlp_api_errors_total",
    "Total API errors encountered"
)

# Track processing time properly (Buckets tailored for CPU inference)
PROCESSING_TIME = Histogram(
    "nlp_processing_seconds",
    "Time spent processing audio files",
    buckets=[1, 5, 10, 20, 30, 45, 60, 120]
)

# --- Global Model Loader ---
print("Initializing Global Models... (This runs once at startup)")
try:
    # Initialize the analyzer GLOBALLY so models stay in memory
    analyzer = MultimodalCallAnalyzer()
    print("✔ Global Models Loaded Successfully")
except Exception as e:
    print(f"❌ Failed to load models: {e}")
    analyzer = None

# --- Instrumentation ---
# This automatically exposes /metrics endpoint for Prometheus
Instrumentator().instrument(app).expose(app)

@app.get("/")
def health_check():
    """Health check endpoint."""
    if analyzer is None:
        raise HTTPException(status_code=503, detail="Models not loaded")
    return {"status": "ok", "service": SERVICE_NAME}

@app.post("/analyze")
async def analyze_audio(file: UploadFile = File(...)):
    """
    Upload an audio file (.wav, .mp3) and get emotion analysis.
    """
    if analyzer is None:
        raise HTTPException(status_code=503, detail="Service not ready (Models failed to load)")

    # create a unique temp filename
    temp_filename = f"temp_{int(time.time())}_{file.filename}"
    temp_path = os.path.join("audio_samples", temp_filename)
    
    # Ensure directory exists
    os.makedirs("audio_samples", exist_ok=True)

    try:
        # Save uploaded file
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Track metrics
        CALLS_PROCESSED.inc()
        
        # Analyze (Measure time)
        with PROCESSING_TIME.time():
            result = analyzer.process(temp_path)
        
        # Extract primary metric (Customer Satisfaction)
        # Result structure: {'customer_satisfaction': {'satisfaction_label': 'Satisfied', ...}}
        primary_emotion = "unknown"
        confidence_score = 0.0
        
        if isinstance(result, dict):
            satisfaction = result.get('customer_satisfaction', {})
            primary_emotion = satisfaction.get('satisfaction_label', 'unknown')
            confidence_score = satisfaction.get('satisfaction_score', 0) / 100.0  # Normalize to 0-1

        # Increment specific counters
        EMOTION_DETECTED.labels(emotion=primary_emotion.lower()).inc()
        EMOTION_CONFIDENCE.observe(confidence_score)
        
        # Return JSON response
        return {
            "filename": file.filename,
            "result": result
        }

    except Exception as e:
        API_ERRORS.inc()
        raise HTTPException(status_code=500, detail=str(e))
    
    finally:
        # Cleanup temp file
        if os.path.exists(temp_path):
            os.remove(temp_path)
