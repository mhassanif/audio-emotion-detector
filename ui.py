import streamlit as st
import requests
import json
import pandas as pd
import time

# --- Config ---
API_URL = "http://nlp-service:8000/analyze"
GRAFANA_URL = "http://localhost:3000"  # This is for the user's browser

st.set_page_config(
    page_title="EmoSense",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS ---
st.markdown("""
<style>
    .metric-card {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 2px 2px 5px rgba(0,0,0,0.1);
    }
    .stProgress > div > div > div > div {
        background-color: #4CAF50;
    }
</style>
""", unsafe_allow_html=True)

# --- Sidebar ---
with st.sidebar:
    st.image("https://img.icons8.com/dusk/64/000000/drama.png", width=64)
    st.title("EmoSense")
    st.markdown("---")
    st.markdown("### 📊 Dashboard")
    st.markdown(f"[View Live Metrics (Grafana)]({GRAFANA_URL})")
    st.info("Upload an audio file to analyze sentiment from both **Voice** and **Text**.")

# --- Main Content ---
st.title("🎭 Multimodal Emotion Analysis")
st.markdown("##### AI-Powered Voice & Text Sentiment Detection")

# File Uploader
uploaded_file = st.file_uploader("Drop your audio file here...", type=['wav', 'mp3', 'm4a'])

if uploaded_file is not None:
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.audio(uploaded_file, format='audio/wav')
        
    if st.button("🚀 Analyze Audio", type="primary"):
        with st.spinner("🎧 Listening & Analyzing... (This may take 30-60s for CPU inference)"):
            try:
                # Prepare file for API
                files = {"file": (uploaded_file.name, uploaded_file, "audio/wav")}
                
                # Call Backend
                start_time = time.time()
                response = requests.post(API_URL, files=files)
                duration = time.time() - start_time
                
                if response.status_code == 200:
                    data = response.json()
                    result = data["result"]
                    
                    # --- Results Display ---
                    st.success(f"Analysis Complete in {duration:.2f}s!")
                    
                    # Top Level Metrics
                    m1, m2, m3 = st.columns(3)
                    
                    # Satisfaction
                    satisfaction = result.get('customer_satisfaction', {})
                    sat_label = satisfaction.get('satisfaction_label', 'Unknown')
                    sat_score = satisfaction.get('satisfaction_score', 0)
                    
                    sat_color = "🟢" if sat_label == "Satisfied" else "🔴" if sat_label == "Dissatisfied" else "🟡"
                    
                    m1.metric("Customer Satisfaction", f"{sat_color} {sat_label}", f"{sat_score}/100")
                    m2.metric("Speakers Detected", result.get("speakers_detected", 0))
                    
                    # Primary Emotion (from fusion)
                    # We need to dig into the first segment usually or average it
                    conversation = result.get("conversation", [])
                    if conversation:
                        first_seg = conversation[0]
                        primary_emotion = first_seg.get("final_sentiment", "Neutral")
                        conf = first_seg.get("final_confidence", 0.0)
                        m3.metric("Primary Emotion", primary_emotion.title(), f"{conf*100:.1f}%")

                    # Conversation Timeline
                    st.markdown("### 📝 Conversation Timeline")
                    
                    for seg in conversation:
                        with st.chat_message(seg['speaker'].lower().split('_')[0]): # Attempt to handle Speaker_1 vs Agent
                            st.write(f"**{seg['speaker']}**: {seg['text']}")
                            
                            # Emotion Badges
                            v_em = seg['voice_analysis']['detected_emotion']
                            t_em = seg['text_analysis']['sentiment']
                            final = seg['final_sentiment']
                            
                            st.caption(f"🎤 Voice: {v_em} | 💬 Text: {t_em} → 🏁 Final: **{final}**")
                            
                            # Debug info in expander
                            with st.expander("Details"):
                                st.json(seg)

                    # Debug Full JSON
                    with st.expander("🔍 View Raw API Response"):
                        st.json(result)

                else:
                    st.error(f"Error {response.status_code}: {response.text}")

            except requests.exceptions.ConnectionError:
                st.error("❌ Could not connect to NLP Service. Is the backend running?")
            except Exception as e:
                st.error(f"❌ An error occurred: {e}")
