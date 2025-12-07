"""
Speech Emotion Recognition System
==================================
Production-ready emotion detection for audio files.
Detects: Happy, Sad, Neutral

Author: Production System
Version: 1.0.0
Python: 3.11.9+
"""

import torch
import librosa
import numpy as np
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')


class EmotionRecognizer:
    """
    Stable emotion recognition system with consistent results.
    
    Uses Wav2Vec2 model fine-tuned for emotion recognition.
    Ensures deterministic output - same audio always produces same result.
    """
    
    def __init__(self, model_name: str = "superb/wav2vec2-base-superb-er"):
        """
        Initialize the emotion recognizer.
        
        Args:
            model_name: HuggingFace model identifier
        """
        print("Loading emotion recognition model...")
        
        # Set seeds for reproducibility
        torch.manual_seed(42)
        np.random.seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)
        
        # Set deterministic behavior
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        
        # Load model and processor
        try:
            from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
            
            self.processor = AutoFeatureExtractor.from_pretrained(model_name)
            self.model = AutoModelForAudioClassification.from_pretrained(model_name)
            self.model.eval()  # Set to evaluation mode
            
            # Get emotion labels
            self.id2label = self.model.config.id2label
            
            print(f"Model loaded: {model_name}")
            print(f"Available emotions: {list(self.id2label.values())}")
            print()
            
        except Exception as e:
            raise RuntimeError(f"Failed to load model: {e}")
        
        # Emotion mapping to 3 categories
        self.emotion_map = self._create_emotion_mapping()
    
    def _create_emotion_mapping(self) -> Dict[str, str]:
        """
        Map model emotions to 3 standard categories.
        
        Returns:
            Dictionary mapping model labels to Happy/Sad/Neutral
        """
        mapping = {}
        
        for label in self.id2label.values():
            label_lower = label.lower()
            
            # Happy category (including abbreviated form)
            if any(word in label_lower for word in ['happy', 'joy', 'excited', 'positive', 'hap']):
                mapping[label] = 'Happy'
            
            # Sad category (includes all negative emotions, including abbreviated forms)
            elif any(word in label_lower for word in ['sad', 'angry', 'anger', 'fear', 'fearful', 'disgust', 'ang', 'fea', 'dis']):
                mapping[label] = 'Sad'
            
            # Neutral category (including abbreviated form)
            else:
                mapping[label] = 'Neutral'
        
        return mapping
    
    def _load_audio(self, audio_path: str, target_sr: int = 16000) -> np.ndarray:
        """
        Load and preprocess audio file.
        
        Args:
            audio_path: Path to audio file
            target_sr: Target sample rate (Hz)
            
        Returns:
            Audio array
        """
        try:
            # Load audio (librosa automatically resamples)
            audio, sr = librosa.load(audio_path, sr=target_sr, mono=True)
            
            # Ensure minimum length (at least 1 second)
            if len(audio) < target_sr:
                print(f"Warning: Audio is very short ({len(audio)/target_sr:.2f}s)")
            
            return audio
            
        except Exception as e:
            raise RuntimeError(f"Failed to load audio: {e}")
    
    def _predict_emotion(self, audio: np.ndarray) -> Tuple[str, float, Dict[str, float]]:
        """
        Predict emotion from audio using model.
        
        Args:
            audio: Audio array
            
        Returns:
            Tuple of (emotion, confidence, all_probabilities)
        """
        # Process audio
        inputs = self.processor(
            audio, 
            sampling_rate=16000, 
            return_tensors="pt", 
            padding=True
        )
        
        # Predict with no gradient computation
        with torch.no_grad():
            logits = self.model(**inputs).logits
            probabilities = torch.nn.functional.softmax(logits, dim=-1)
        
        # Get all probabilities
        all_probs = probabilities[0].cpu().numpy()
        
        # Aggregate into 3 categories
        category_probs = {'Happy': 0.0, 'Sad': 0.0, 'Neutral': 0.0}
        
        for idx, prob in enumerate(all_probs):
            original_label = self.id2label[idx]
            category = self.emotion_map[original_label]
            category_probs[category] += float(prob)
        
        # Get winning category
        emotion = max(category_probs, key=category_probs.get)
        confidence = category_probs[emotion]
        
        return emotion, confidence, category_probs
    
    def analyze(self, audio_path: str) -> Dict:
        """
        Analyze emotion from audio file.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Dictionary with emotion analysis results
        """
        print(f"Analyzing: {audio_path}")
        
        # Load audio
        audio = self._load_audio(audio_path)
        
        # Predict emotion
        emotion, confidence, all_probs = self._predict_emotion(audio)
        
        # Format result
        result = {
            'speaker': 1,
            'emotion': emotion,
            'confidence': round(confidence, 2),
            'probabilities': {
                'Happy': round(all_probs['Happy'], 2),
                'Sad': round(all_probs['Sad'], 2),
                'Neutral': round(all_probs['Neutral'], 2)
            }
        }
        
        return result
    
    def display_result(self, result: Dict):
        """
        Display emotion analysis result in clean format.
        
        Args:
            result: Result dictionary from analyze()
        """
        print()
        print("="*60)
        print("EMOTION ANALYSIS RESULT")
        print("="*60)
        print(f"Speaker: {result['speaker']}")
        print(f"Emotion: {result['emotion']}")
        print(f"Confidence: {result['confidence']:.2f}")
        print()
        print("All Emotions:")
        print(f"  Happy:   {result['probabilities']['Happy']:.2f}")
        print(f"  Sad:     {result['probabilities']['Sad']:.2f}")
        print(f"  Neutral: {result['probabilities']['Neutral']:.2f}")
        print("="*60)


def main():
    """Main function for command-line usage."""
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python emotion_recognition.py <audio_file>")
        print("\nExample:")
        print("  python emotion_recognition.py audio.wav")
        sys.exit(1)
    
    audio_path = sys.argv[1]
    
    # Initialize recognizer
    recognizer = EmotionRecognizer()
    
    # Analyze audio
    result = recognizer.analyze(audio_path)
    
    # Display result
    recognizer.display_result(result)


if __name__ == "__main__":
    main()