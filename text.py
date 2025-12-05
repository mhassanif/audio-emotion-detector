import soundfile as sf
import os
import numpy as np
import torch
from typing import Dict, Any, Optional

from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification

class TextSentimentAnalyzer:
    """
    Pipeline:
        1) Automatic Speech Recognition (Whisper via HF transformers)
        2) Text Sentiment Analysis (RoBERTa - Supports Positive/Neutral/Negative)

    """

    def __init__(
        self,
        asr_model_name: str = "openai/whisper-small",
        # CHANGED: Using a model that supports NEUTRAL class
        sentiment_model_name: str = "cardiffnlp/twitter-roberta-base-sentiment-latest",
        device: Optional[int] = None,
    ):
        self.device = device if device is not None else -1
        
        # 1. Load ASR (Whisper)
        print(f"Loading ASR model: {asr_model_name}...")
        self.asr = pipeline(
            task="automatic-speech-recognition",
            model=asr_model_name,
            device=self.device,
            chunk_length_s=30,
            stride_length_s=(5, 5),
            return_timestamps=False,
        )
        print("✔ ASR model loaded.")

        # 2. Load Sentiment (RoBERTa)
        print(f"Loading Sentiment model: {sentiment_model_name}...")
        self.sentiment_tokenizer = AutoTokenizer.from_pretrained(sentiment_model_name)
        self.sentiment_model = AutoModelForSequenceClassification.from_pretrained(sentiment_model_name)
        
        self.sentiment_pipe = pipeline(
            task="sentiment-analysis",
            model=self.sentiment_model,
            tokenizer=self.sentiment_tokenizer,
            device=self.device,
        )
        print("✔ Sentiment model loaded.")

    def _load_audio(self, audio_path: str):
        """
        Helper method to load audio using soundfile, falling back to librosa.
        Returns: (audio_array, sampling_rate)
        """
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        print(f"\nReading audio file: {audio_path}")
        
        # Attempt 1: SoundFile (Fast, standard formats)
        try:
            audio_data, sr = sf.read(audio_path, dtype='float32')
            if audio_data.ndim > 1:
                audio_data = audio_data.mean(axis=1) # Convert stereo to mono
            print(f"  > Loaded via SoundFile (sr={sr})")
            return audio_data, sr
        except Exception as e:
            print(f"  > SoundFile failed ({e}). Trying Librosa...")

        # Attempt 2: Librosa (Slower, supports more formats like MP3/m4a)
        try:
            import librosa
            # Whisper expects 16000 usually, but the pipeline handles resampling
            audio_data, sr = librosa.load(audio_path, sr=None, mono=True)
            print(f"  > Loaded via Librosa (sr={sr})")
            return audio_data, sr
        except ImportError:
            raise RuntimeError("Librosa is not installed. Please run: pip install librosa")
        except Exception as e:
            raise RuntimeError(f"Could not load audio file. Error: {e}")

    def transcribe(self, audio_path: str) -> str:
        """Run Whisper ASR on the audio file."""
        audio_data, sr = self._load_audio(audio_path)

        # Prepare input for pipeline
        asr_input = {"array": audio_data, "sampling_rate": sr}
        
        # Run inference
        # generate_kwargs forces English if desired, or let it auto-detect
        asr_output = self.asr(asr_input, generate_kwargs={"language": "english"})

        # Extract text
        if isinstance(asr_output, dict):
            transcript = asr_output.get("text", "").strip()
        elif isinstance(asr_output, list) and len(asr_output) > 0:
            transcript = asr_output[0].get("text", "").strip()
        else:
            transcript = ""

        print(f"Transcript generated ({len(transcript)} chars).")
        return transcript

    def analyze_text_sentiment(self, text: str) -> Dict[str, Any]:
        """
        Run RoBERTa sentiment analysis.
        Handles labels: Negative, Neutral, Positive.
        """
        if not text.strip():
            return {"label": "NEUTRAL", "score": 0.0}

        print("Running sentiment analysis...")
        
        # Run pipeline with truncation enabled to handle long text without crashing
        result = self.sentiment_pipe(
            text, 
            truncation=True, 
            max_length=512, 
            top_k=1 # Get only the top prediction
        )
        
        # The result is a list of lists if top_k is used, or a list of dicts.
        # Structure usually: [{'label': 'positive', 'score': 0.9}]
        best_result = result[0] if isinstance(result, list) else result
        
        # Normalize Labels (RoBERTa sometimes uses 'positive' or 'LABEL_2')
        label = best_result['label'].lower()
        
        # Map generic labels if necessary (specific to this model family)
        # LABEL_0 = Negative, LABEL_1 = Neutral, LABEL_2 = Positive
        if label == 'label_0': label = 'NEGATIVE'
        elif label == 'label_1': label = 'NEUTRAL'
        elif label == 'label_2': label = 'POSITIVE'
        
        print(f"  > Sentiment: {label.upper()} (confidence={best_result['score']:.4f})")
        
        return {
            "label": label.upper(),
            "score": float(best_result["score"]),
        }

    def analyze_audio_file(self, audio_path: str) -> Dict[str, Any]:
        """Full pipeline execution."""
        transcript = self.transcribe(audio_path)
        sentiment = self.analyze_text_sentiment(transcript)

        return {
            "audio_path": audio_path,
            "transcript": transcript,
            "sentiment": sentiment,
        }

# ---------------------------------------------------------------------- #
#  Main Execution
# ---------------------------------------------------------------------- #

def main():
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Audio Sentiment Analysis (RoBERTa + Whisper)")
    parser.add_argument("audio_path", type=str, help="Path to audio file")
    parser.add_argument("--device", type=int, default=-1, help="-1 for CPU, 0 for GPU")
    parser.add_argument("--pretty", action="store_true", help="Print formatted JSON")

    args = parser.parse_args()

    try:
        analyzer = TextSentimentAnalyzer(device=args.device)
        result = analyzer.analyze_audio_file(args.audio_path)

        print("\n================= FINAL RESULT =================")
        if args.pretty:
            print(json.dumps(result, indent=4, ensure_ascii=False))
        else:
            print(result)
            
    except Exception as e:
        print(f"\n[ERROR] An error occurred: {e}")

if __name__ == "__main__":
    main()