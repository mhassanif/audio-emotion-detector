#!/usr/bin/env python3
"""
Multimodal Call Sentiment Analysis
===================================
Analyzes sentiment from BOTH:
  1. VOICE (audio) - pitch, tone, emotion in speech
  2. TEXT (words) - what is being said

Speaker identification uses voice fingerprinting.
Role detection uses zero-shot ML (no hardcoding).

Usage:
    python call_sentiment_multimodal.py audio.wav
    python call_sentiment_multimodal.py audio.wav --voice-weight 0.6 --text-weight 0.4
"""

import sys
import json
import warnings
import numpy as np
from typing import List, Tuple, Dict

warnings.filterwarnings("ignore")


# ==============================================================================
# VOICE-BASED SPEAKER IDENTIFICATION
# ==============================================================================

class VoiceSpeakerIdentifier:
    """Identifies speakers using ONLY voice characteristics."""
    
    def __init__(self, sr: int = 16000, num_speakers: int = 2):
        self.sr = sr
        self.num_speakers = num_speakers
        self.speaker_profiles = {}
        self.speaker_embeddings = {i: [] for i in range(num_speakers)}
    
    def extract_voice_embedding(self, audio: np.ndarray) -> np.ndarray:
        """Extract voice fingerprint from audio."""
        import librosa
        
        if len(audio) < self.sr * 0.2:
            return None
        
        features = []
        
        # MFCCs - voice timbre
        mfcc = librosa.feature.mfcc(y=audio, sr=self.sr, n_mfcc=20)
        features.extend(np.mean(mfcc, axis=1))
        features.extend(np.std(mfcc, axis=1))
        
        # Delta MFCCs
        delta = librosa.feature.delta(mfcc)
        features.extend(np.mean(delta, axis=1))
        
        # Pitch - speaker specific
        try:
            f0, _, _ = librosa.pyin(audio, fmin=50, fmax=500, sr=self.sr)
            f0_clean = f0[~np.isnan(f0)]
            if len(f0_clean) > 0:
                features.extend([np.mean(f0_clean), np.std(f0_clean), np.median(f0_clean)])
            else:
                features.extend([150, 30, 150])
        except:
            features.extend([150, 30, 150])
        
        # Spectral features
        spec_cent = librosa.feature.spectral_centroid(y=audio, sr=self.sr)
        spec_bw = librosa.feature.spectral_bandwidth(y=audio, sr=self.sr)
        features.extend([np.mean(spec_cent), np.mean(spec_bw)])
        
        return np.array(features)
    
    def compute_similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """Cosine similarity between voice embeddings."""
        if emb1 is None or emb2 is None:
            return 0.0
        norm1, norm2 = np.linalg.norm(emb1), np.linalg.norm(emb2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return float(np.dot(emb1, emb2) / (norm1 * norm2))
    
    def diarize(self, y: np.ndarray) -> List[Tuple[float, float, int]]:
        """Separate audio into speakers."""
        import librosa
        from sklearn.cluster import AgglomerativeClustering
        from sklearn.preprocessing import StandardScaler
        
        duration = len(y) / self.sr
        embeddings, times, energies = [], [], []
        
        for start in np.arange(0, max(0.1, duration - 1.0), 0.3):
            segment = y[int(start * self.sr):int((start + 1.0) * self.sr)]
            if len(segment) < self.sr * 0.2:
                continue
            
            rms = np.sqrt(np.mean(segment ** 2))
            if rms < 0.005:
                continue
            
            emb = self.extract_voice_embedding(segment)
            if emb is not None:
                embeddings.append(emb)
                times.append((start, start + 1.0))
                energies.append(rms)
        
        if len(embeddings) < 4:
            return [(0, duration/2, 0), (duration/2, duration, 1)]
        
        embeddings = np.array(embeddings)
        energies = np.array(energies)
        
        scaler = StandardScaler()
        embeddings_norm = scaler.fit_transform(embeddings)
        
        clustering = AgglomerativeClustering(n_clusters=self.num_speakers, linkage='ward')
        labels = clustering.fit_predict(embeddings_norm)
        
        # Build profiles from clear speech
        for emb, label, energy in zip(embeddings, labels, energies):
            if energy > np.median(energies):
                self.speaker_embeddings[int(label)].append(emb)
        
        for spk_id, embs in self.speaker_embeddings.items():
            if len(embs) > 0:
                self.speaker_profiles[spk_id] = np.mean(embs, axis=0)
        
        return self._build_timeline(times, labels, duration)
    
    def identify_speaker(self, audio_segment: np.ndarray) -> Tuple[int, float]:
        """Identify speaker from voice."""
        if not self.speaker_profiles:
            return 0, 0.5
        
        seg_emb = self.extract_voice_embedding(audio_segment)
        if seg_emb is None:
            return 0, 0.5
        
        similarities = {spk: self.compute_similarity(seg_emb, prof) 
                       for spk, prof in self.speaker_profiles.items() if prof is not None}
        
        if not similarities:
            return 0, 0.5
        
        best = max(similarities, key=similarities.get)
        return best, similarities[best]
    
    def _build_timeline(self, times, labels, duration):
        time_speaker = {}
        for (start, end), label in zip(times, labels):
            for t in np.arange(start, end, 0.05):
                time_speaker[round(t, 2)] = int(label)
        
        if not time_speaker:
            return [(0, duration/2, 0), (duration/2, duration, 1)]
        
        segments = []
        current_speaker, segment_start = None, 0
        
        for t in sorted(time_speaker.keys()):
            speaker = time_speaker[t]
            if speaker != current_speaker:
                if current_speaker is not None:
                    segments.append((segment_start, t, current_speaker))
                current_speaker, segment_start = speaker, t
        
        if current_speaker is not None:
            segments.append((segment_start, max(time_speaker.keys()) + 0.05, current_speaker))
        
        return self._smooth(segments) or [(0, duration/2, 0), (duration/2, duration, 1)]
    
    def _smooth(self, segments, min_dur=0.3):
        if len(segments) <= 1:
            return segments
        merged = []
        for s, e, spk in segments:
            if merged and spk == merged[-1][2]:
                merged[-1] = (merged[-1][0], e, spk)
            elif e - s < min_dur and merged:
                merged[-1] = (merged[-1][0], e, merged[-1][2])
            else:
                merged.append((s, e, spk))
        return merged


# ==============================================================================
# VOICE SENTIMENT ANALYSIS (From Audio)
# ==============================================================================

class VoiceSentimentAnalyzer:
    """
    Analyzes sentiment from AUDIO signal (not text!).
    
    Uses:
    1. Speech Emotion Recognition (SER) neural network - if available
    2. Acoustic features (pitch, energy, rate) - as fallback
    
    This analyzes HOW something is said, not WHAT is said.
    """
    
    def __init__(self, model_name: str = "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition"):
        self.model_name = model_name
        self.model = None
        self.feature_extractor = None
        self.sr = 16000
        
        # Map detected emotions to sentiment
        self.emotion_to_sentiment = {
            "happy": "happy", "joy": "happy", "excited": "happy", "surprised": "happy",
            "sad": "sad", "angry": "sad", "fear": "sad", "fearful": "sad", 
            "disgust": "sad", "frustrated": "sad",
            "neutral": "neutral", "calm": "neutral", "bored": "neutral"
        }
    
    def _load_model(self):
        """Load the Speech Emotion Recognition model."""
        if self.model is not None:
            return True
        
        try:
            from transformers import Wav2Vec2ForSequenceClassification, Wav2Vec2FeatureExtractor
            
            print(f"      Loading Voice Sentiment (SER) model: {self.model_name}", file=sys.stderr)
            self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(self.model_name)
            self.model = Wav2Vec2ForSequenceClassification.from_pretrained(self.model_name)
            self.model.eval()
            print(f"      Voice Sentiment model loaded!", file=sys.stderr)
            return True
            
        except Exception as e:
            print(f"      SER model unavailable ({e}). Using acoustic features.", file=sys.stderr)
            self.model = None
            return False
    
    def analyze(self, audio: np.ndarray, sr: int = 16000) -> Dict:
        """
        Analyze sentiment from AUDIO.
        
        Returns:
            {
                "sentiment": "happy/sad/neutral",
                "confidence": 0.0-1.0,
                "method": "ser_model" or "acoustic_features",
                "detected_emotion": "happy/angry/sad/...",
                "audio_features": {pitch, energy, ...}
            }
        """
        import librosa
        
        if len(audio) < sr * 0.1:
            return {
                "sentiment": "neutral", "confidence": 0.5,
                "method": "too_short", "detected_emotion": None,
                "audio_features": {}
            }
        
        # Extract acoustic features (always useful for debugging)
        audio_features = self._extract_acoustic_features(audio, sr)
        
        # Try SER model first
        if self._load_model() and self.model is not None:
            try:
                import torch
                
                # Resample if needed
                if sr != self.sr:
                    audio = librosa.resample(audio, orig_sr=sr, target_sr=self.sr)
                
                # Ensure minimum length
                min_len = int(0.5 * self.sr)
                if len(audio) < min_len:
                    audio = np.pad(audio, (0, min_len - len(audio)))
                
                # Run through model
                inputs = self.feature_extractor(
                    audio, sampling_rate=self.sr,
                    return_tensors="pt", padding=True
                )
                
                with torch.no_grad():
                    outputs = self.model(**inputs)
                    probs = torch.softmax(outputs.logits, dim=-1).squeeze().numpy()
                
                # Get emotion
                id2label = self.model.config.id2label
                best_idx = np.argmax(probs)
                detected_emotion = id2label[best_idx].lower()
                confidence = float(probs[best_idx])
                
                # Map to sentiment
                sentiment = self.emotion_to_sentiment.get(detected_emotion, "neutral")
                
                return {
                    "sentiment": sentiment,
                    "confidence": round(confidence, 3),
                    "method": "ser_model",
                    "detected_emotion": detected_emotion,
                    "all_emotions": {id2label[i].lower(): round(float(p), 3) for i, p in enumerate(probs)},
                    "audio_features": audio_features
                }
                
            except Exception as e:
                print(f"      SER error: {e}", file=sys.stderr)
        
        # Fallback: Use acoustic features
        return self._acoustic_sentiment(audio_features)
    
    def _extract_acoustic_features(self, audio: np.ndarray, sr: int) -> Dict:
        """Extract acoustic features from audio."""
        import librosa
        
        features = {}
        
        # Pitch (F0)
        try:
            f0, voiced, _ = librosa.pyin(audio, fmin=50, fmax=400, sr=sr)
            f0_clean = f0[~np.isnan(f0)]
            if len(f0_clean) > 0:
                features["pitch_mean_hz"] = round(float(np.mean(f0_clean)), 1)
                features["pitch_std_hz"] = round(float(np.std(f0_clean)), 1)
                features["pitch_range_hz"] = round(float(np.max(f0_clean) - np.min(f0_clean)), 1)
            else:
                features["pitch_mean_hz"] = 150.0
                features["pitch_std_hz"] = 30.0
                features["pitch_range_hz"] = 50.0
        except:
            features["pitch_mean_hz"] = 150.0
            features["pitch_std_hz"] = 30.0
            features["pitch_range_hz"] = 50.0
        
        # Energy (loudness)
        rms = librosa.feature.rms(y=audio)[0]
        features["energy_mean"] = round(float(np.mean(rms)), 4)
        features["energy_std"] = round(float(np.std(rms)), 4)
        
        # Speaking rate (via zero crossings)
        zcr = librosa.feature.zero_crossing_rate(audio)[0]
        features["speaking_rate_proxy"] = round(float(np.mean(zcr)), 4)
        
        # Spectral centroid (brightness)
        spec_cent = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
        features["spectral_brightness"] = round(float(np.mean(spec_cent)), 1)
        
        return features
    
    def _acoustic_sentiment(self, features: Dict) -> Dict:
        """Determine sentiment from acoustic features."""
        
        # Research-based heuristics:
        # Happy: higher pitch, more variation, higher energy
        # Sad: lower pitch, less variation, lower energy
        
        pitch = features.get("pitch_mean_hz", 150)
        pitch_var = features.get("pitch_std_hz", 30)
        energy = features.get("energy_mean", 0.03)
        
        # Normalize (approximate z-scores)
        pitch_z = (pitch - 150) / 50
        var_z = (pitch_var - 30) / 20
        energy_z = (energy - 0.03) / 0.02
        
        # Weighted score
        happy_score = 0.4 * pitch_z + 0.3 * var_z + 0.3 * energy_z
        
        if happy_score > 0.5:
            sentiment = "happy"
            confidence = min(0.8, 0.5 + happy_score * 0.15)
        elif happy_score < -0.5:
            sentiment = "sad"
            confidence = min(0.8, 0.5 - happy_score * 0.15)
        else:
            sentiment = "neutral"
            confidence = 0.6
        
        return {
            "sentiment": sentiment,
            "confidence": round(confidence, 3),
            "method": "acoustic_features",
            "detected_emotion": None,
            "acoustic_score": round(happy_score, 3),
            "audio_features": features
        }


# ==============================================================================
# TEXT SENTIMENT ANALYSIS (From Words)
# ==============================================================================

class TextSentimentAnalyzer:
    """
    Analyzes sentiment from TEXT (transcribed words).
    
    This analyzes WHAT is said, not HOW it's said.
    Pure ML - no hardcoded keywords.
    """
    
    def __init__(self, model_name: str = "cardiffnlp/twitter-roberta-base-sentiment-latest"):
        from transformers import pipeline
        
        print(f"      Loading Text Sentiment model...", file=sys.stderr)
        self.classifier = pipeline(
            "sentiment-analysis",
            model=model_name,
            truncation=True,
            max_length=512
        )
        
        self.label_map = {
            "positive": "happy", "negative": "sad", "neutral": "neutral",
            "POSITIVE": "happy", "NEGATIVE": "sad", "NEUTRAL": "neutral"
        }
    
    def analyze(self, text: str) -> Dict:
        """
        Analyze sentiment from TEXT.
        
        Returns:
            {
                "sentiment": "happy/sad/neutral",
                "confidence": 0.0-1.0,
                "method": "transformer_model"
            }
        """
        if not text or not text.strip():
            return {
                "sentiment": "neutral",
                "confidence": 0.5,
                "method": "empty_text"
            }
        
        try:
            result = self.classifier(text[:512])[0]
            raw_label = result["label"]
            confidence = result["score"]
            
            sentiment = self.label_map.get(raw_label, "neutral")
            
            return {
                "sentiment": sentiment,
                "confidence": round(confidence, 3),
                "method": "transformer_model",
                "raw_label": raw_label
            }
            
        except Exception as e:
            return {
                "sentiment": "neutral",
                "confidence": 0.5,
                "method": "error",
                "error": str(e)
            }


# ==============================================================================
# MULTIMODAL FUSION
# ==============================================================================

class MultimodalFusion:
    """
    Combines VOICE and TEXT sentiment.
    
    Why both matter:
    - "Oh great, thanks a lot" 
      - Text: positive (great, thanks)
      - Voice: sarcastic/frustrated tone
      - Fused: Detects sarcasm!
    """
    
    def __init__(self, voice_weight: float = 0.4, text_weight: float = 0.6):
        total = voice_weight + text_weight
        self.voice_weight = voice_weight / total
        self.text_weight = text_weight / total
    
    def fuse(self, voice_result: Dict, text_result: Dict) -> Dict:
        """
        Fuse voice and text sentiment.
        
        Returns:
            {
                "final_sentiment": "happy/sad/neutral",
                "final_confidence": 0.0-1.0,
                "voice_sentiment": {...},
                "text_sentiment": {...},
                "modalities_agree": True/False,
                "sarcasm_detected": True/False
            }
        """
        sentiments = ["happy", "sad", "neutral"]
        
        voice_sent = voice_result.get("sentiment", "neutral")
        voice_conf = voice_result.get("confidence", 0.5)
        text_sent = text_result.get("sentiment", "neutral")
        text_conf = text_result.get("confidence", 0.5)
        
        # Create probability distributions
        voice_probs = {s: 0.1 for s in sentiments}
        voice_probs[voice_sent] = voice_conf
        
        text_probs = {s: 0.1 for s in sentiments}
        text_probs[text_sent] = text_conf
        
        # Weighted fusion
        fused_probs = {s: self.voice_weight * voice_probs[s] + self.text_weight * text_probs[s] 
                      for s in sentiments}
        
        # Normalize
        total = sum(fused_probs.values())
        fused_probs = {s: p / total for s, p in fused_probs.items()}
        
        # Get final
        final_sentiment = max(fused_probs, key=fused_probs.get)
        final_confidence = fused_probs[final_sentiment]
        
        # Check agreement
        modalities_agree = (voice_sent == text_sent)
        
        # Boost confidence if they agree
        if modalities_agree:
            final_confidence = min(0.95, final_confidence + 0.1)
        
        # Detect potential sarcasm (positive text + negative voice)
        sarcasm_detected = (text_sent == "happy" and voice_sent == "sad")
        
        return {
            "final_sentiment": final_sentiment,
            "final_confidence": round(final_confidence, 3),
            "voice_sentiment": voice_result,
            "text_sentiment": text_result,
            "modalities_agree": modalities_agree,
            "sarcasm_detected": sarcasm_detected,
            "fusion_weights": {
                "voice": round(self.voice_weight, 2),
                "text": round(self.text_weight, 2)
            },
            "fused_probabilities": {s: round(p, 3) for s, p in fused_probs.items()}
        }


# ==============================================================================
# ROLE DETECTOR (Zero-Shot ML)
# ==============================================================================

class ZeroShotRoleDetector:
    """Detects Agent/Customer roles using ML (no hardcoded patterns)."""
    
    def __init__(self):
        try:
            from transformers import pipeline
            print("      Loading Role Detection model...", file=sys.stderr)
            self.classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
        except:
            self.classifier = None
    
    def detect(self, speaker_texts: Dict[int, str]) -> Dict[int, str]:
        """Detect roles for each speaker."""
        if not self.classifier:
            return {spk: f"Speaker_{spk+1}" for spk in speaker_texts}
        
        agent_labels = ["person providing service", "employee helping customer", "representative"]
        customer_labels = ["customer asking for help", "person receiving service", "client"]
        all_labels = agent_labels + customer_labels
        
        scores = {}
        for spk_id, text in speaker_texts.items():
            if not text.strip():
                scores[spk_id] = {"agent": 0, "customer": 0}
                continue
            
            try:
                result = self.classifier(text[:1000], candidate_labels=all_labels, multi_label=True)
                agent_score = sum(s for l, s in zip(result["labels"], result["scores"]) if l in agent_labels)
                customer_score = sum(s for l, s in zip(result["labels"], result["scores"]) if l in customer_labels)
                scores[spk_id] = {"agent": agent_score, "customer": customer_score}
            except:
                scores[spk_id] = {"agent": 0, "customer": 0}
        
        if len(scores) >= 2:
            spk_ids = list(scores.keys())
            s0, s1 = spk_ids[0], spk_ids[1]
            net_0 = scores[s0]["agent"] - scores[s0]["customer"]
            net_1 = scores[s1]["agent"] - scores[s1]["customer"]
            
            if net_0 > net_1:
                return {s0: "Agent", s1: "Customer"}
            else:
                return {s1: "Agent", s0: "Customer"}
        
        return {spk: f"Speaker_{spk+1}" for spk in scores}


# ==============================================================================
# SATISFACTION ANALYZER
# ==============================================================================

class SatisfactionAnalyzer:
    """Analyzes customer satisfaction using semantic similarity."""
    
    def __init__(self):
        from sentence_transformers import SentenceTransformer
        print("      Loading Satisfaction model...", file=sys.stderr)
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        
        self.satisfied_examples = [
            "Thank you so much, you've been very helpful",
            "Great, that solves my problem",
            "I'm happy with this"
        ]
        self.dissatisfied_examples = [
            "This is unacceptable",
            "You haven't helped me at all",
            "I'm frustrated"
        ]
        
        self.sat_emb = self.model.encode(self.satisfied_examples)
        self.dissat_emb = self.model.encode(self.dissatisfied_examples)
    
    def analyze(self, segments: List[Dict]) -> Dict:
        from sklearn.metrics.pairwise import cosine_similarity
        
        customer_segs = [s for s in segments if "customer" in s.get("speaker", "").lower()]
        if not customer_segs:
            customer_segs = [s for s in segments if "agent" not in s.get("speaker", "").lower()]
        
        if not customer_segs:
            return {"satisfied": "unknown", "score": 50, "label": "UNKNOWN"}
        
        all_text = " ".join(s.get("text", "") for s in customer_segs)
        emb = self.model.encode([all_text])[0]
        
        sat_sim = float(np.mean(cosine_similarity([emb], self.sat_emb)))
        dissat_sim = float(np.mean(cosine_similarity([emb], self.dissat_emb)))
        
        # Count sentiments
        sent_counts = {"happy": 0, "sad": 0, "neutral": 0}
        voice_counts = {"happy": 0, "sad": 0, "neutral": 0}
        
        for seg in customer_segs:
            sent_counts[seg.get("final_sentiment", "neutral")] += 1
            voice_sent = seg.get("voice_analysis", {}).get("sentiment", "neutral")
            voice_counts[voice_sent] += 1
        
        total = len(customer_segs)
        
        # Calculate score
        score = 50
        score += (sat_sim - dissat_sim) * 40
        if total > 0:
            score += (sent_counts["happy"] - sent_counts["sad"]) / total * 20
            score += (voice_counts["happy"] - voice_counts["sad"]) / total * 15
        
        score = max(0, min(100, score))
        
        if score >= 65:
            satisfied, label = "satisfied", "SATISFIED ✓"
        elif score >= 40:
            satisfied, label = "neutral", "NEUTRAL"
        else:
            satisfied, label = "not_satisfied", "NOT SATISFIED ✗"
        
        return {
            "satisfied": satisfied,
            "satisfaction_score": round(score, 1),
            "satisfaction_label": label,
            "details": {
                "segments_analyzed": total,
                "final_sentiment_distribution": sent_counts,
                "voice_sentiment_distribution": voice_counts,
                "semantic_similarity": {"satisfied": round(sat_sim, 3), "dissatisfied": round(dissat_sim, 3)}
            }
        }


# ==============================================================================
# MAIN PIPELINE
# ==============================================================================

class MultimodalCallAnalyzer:
    """
    Full multimodal call analyzer.
    
    Analyzes:
    - Speaker identity: Voice fingerprinting
    - Roles: Zero-shot ML
    - Sentiment: BOTH voice (audio) AND text (words)
    - Satisfaction: Semantic + sentiment analysis
    """
    
    def __init__(self, voice_weight: float = 0.4, text_weight: float = 0.6):
        import whisper
        
        print("=" * 70, file=sys.stderr)
        print("  MULTIMODAL Call Sentiment Analyzer", file=sys.stderr)
        print("  Sentiment from: VOICE (audio) + TEXT (words)", file=sys.stderr)
        print(f"  Weights: Voice={voice_weight:.0%}, Text={text_weight:.0%}", file=sys.stderr)
        print("=" * 70, file=sys.stderr)
        
        print("\n[Loading Models]", file=sys.stderr)
        print("      Loading Whisper ASR...", file=sys.stderr)
        self.asr = whisper.load_model("base")
        
        self.speaker_identifier = VoiceSpeakerIdentifier()
        self.role_detector = ZeroShotRoleDetector()
        
        # BOTH voice and text sentiment
        self.voice_sentiment = VoiceSentimentAnalyzer()
        self.text_sentiment = TextSentimentAnalyzer()
        self.fusion = MultimodalFusion(voice_weight, text_weight)
        
        self.satisfaction = SatisfactionAnalyzer()
        self.sr = 16000
        
        print("\n[Pipeline Ready]", file=sys.stderr)
        print("=" * 70, file=sys.stderr)
    
    def process(self, audio_path: str) -> Dict:
        import librosa
        
        print(f"\n{'='*70}", file=sys.stderr)
        print(f"Processing: {audio_path}", file=sys.stderr)
        print(f"{'='*70}", file=sys.stderr)
        
        # Load
        print("\n[1/6] Loading audio...", file=sys.stderr)
        y, sr = librosa.load(audio_path, sr=self.sr)
        duration = len(y) / sr
        print(f"       Duration: {duration:.1f}s", file=sys.stderr)
        
        # Transcribe
        print("\n[2/6] Transcribing with Whisper...", file=sys.stderr)
        transcription = self.asr.transcribe(audio_path, word_timestamps=True)
        asr_segments = transcription.get("segments", [])
        print(f"       {len(asr_segments)} segments transcribed", file=sys.stderr)
        
        # Speaker identification (voice-based)
        print("\n[3/6] Speaker identification (voice fingerprinting)...", file=sys.stderr)
        speaker_timeline = self.speaker_identifier.diarize(y)
        print(f"       Found {len(self.speaker_identifier.speaker_profiles)} distinct speakers", file=sys.stderr)
        
        # Map segments
        print("\n[4/6] Mapping segments to speakers...", file=sys.stderr)
        segments_data, speaker_texts = [], {}
        
        for seg in asr_segments:
            text = seg.get("text", "").strip()
            if not text:
                continue
            
            start, end = seg.get("start", 0), seg.get("end", 0)
            audio_seg = y[int(start * sr):int(end * sr)]
            
            spk_id, voice_conf = self.speaker_identifier.identify_speaker(audio_seg)
            
            segments_data.append({
                "speaker_id": spk_id,
                "text": text,
                "start": start,
                "end": end
            })
            
            speaker_texts.setdefault(spk_id, "")
            speaker_texts[spk_id] += " " + text
        
        # Role detection
        print("\n[5/6] Role detection (zero-shot ML)...", file=sys.stderr)
        roles = self.role_detector.detect(speaker_texts)
        for spk_id, role in roles.items():
            print(f"       Speaker {spk_id} → {role}", file=sys.stderr)
        
        # Sentiment analysis (BOTH voice and text!)
        print("\n[6/6] Multimodal sentiment analysis...", file=sys.stderr)
        print("       Analyzing VOICE (audio) + TEXT (words) for each segment", file=sys.stderr)
        
        results = []
        for i, seg in enumerate(segments_data):
            spk_id = seg["speaker_id"]
            text = seg["text"]
            start, end = seg["start"], seg["end"]
            
            audio_seg = y[int(start * sr):int(end * sr)]
            
            # VOICE sentiment (from audio)
            voice_result = self.voice_sentiment.analyze(audio_seg, sr)
            
            # TEXT sentiment (from words)
            text_result = self.text_sentiment.analyze(text)
            
            # FUSE both
            fused = self.fusion.fuse(voice_result, text_result)
            
            results.append({
                "speaker": roles.get(spk_id, f"Speaker_{spk_id+1}"),
                "text": text,
                "final_sentiment": fused["final_sentiment"],
                "final_confidence": fused["final_confidence"],
                "voice_analysis": {
                    "sentiment": voice_result["sentiment"],
                    "confidence": voice_result["confidence"],
                    "method": voice_result["method"],
                    "detected_emotion": voice_result.get("detected_emotion"),
                    "audio_features": voice_result.get("audio_features", {})
                },
                "text_analysis": {
                    "sentiment": text_result["sentiment"],
                    "confidence": text_result["confidence"]
                },
                "multimodal": {
                    "modalities_agree": fused["modalities_agree"],
                    "sarcasm_detected": fused["sarcasm_detected"],
                    "weights": fused["fusion_weights"]
                }
            })
        
        # Merge consecutive
        merged = self._merge(results)
        
        # Satisfaction
        satisfaction = self.satisfaction.analyze(merged)
        
        print(f"\n{'='*70}", file=sys.stderr)
        print(f"RESULT: {satisfaction['satisfaction_label']}", file=sys.stderr)
        print(f"Score: {satisfaction['satisfaction_score']}/100", file=sys.stderr)
        print(f"{'='*70}", file=sys.stderr)
        
        return {
            "speakers_detected": len(self.speaker_identifier.speaker_profiles),
            "analysis_type": "multimodal (voice + text)",
            "conversation": merged,
            "customer_satisfaction": satisfaction
        }
    
    def _merge(self, segments):
        if not segments:
            return []
        
        merged = []
        current = segments[0].copy()
        
        for seg in segments[1:]:
            if seg["speaker"] == current["speaker"]:
                current["text"] += " " + seg["text"]
            else:
                merged.append(current)
                current = seg.copy()
        
        merged.append(current)
        return merged


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    import argparse
    import os
    
    parser = argparse.ArgumentParser(
        description="Multimodal Call Sentiment (Voice + Text)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python call_sentiment_multimodal.py call.wav
  python call_sentiment_multimodal.py call.wav --voice-weight 0.6 --text-weight 0.4
  python call_sentiment_multimodal.py call.wav -o results.json
        """
    )
    parser.add_argument("audio", help="Path to audio file")
    parser.add_argument("-o", "--output", help="Output JSON file")
    parser.add_argument("--voice-weight", type=float, default=0.4,
                       help="Weight for voice (audio) sentiment (default: 0.4)")
    parser.add_argument("--text-weight", type=float, default=0.6,
                       help="Weight for text sentiment (default: 0.6)")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.audio):
        print(f"Error: File not found: {args.audio}", file=sys.stderr)
        sys.exit(1)
    
    analyzer = MultimodalCallAnalyzer(
        voice_weight=args.voice_weight,
        text_weight=args.text_weight
    )
    
    results = analyzer.process(args.audio)
    
    output = json.dumps(results, indent=2, ensure_ascii=False)
    
    if args.output:
        with open(args.output, 'w') as f:
            f.write(output)
        print(f"\nSaved to: {args.output}", file=sys.stderr)
    
    print(output)


if __name__ == "__main__":
    main()
