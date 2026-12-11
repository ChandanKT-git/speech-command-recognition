import os
import time
import json
import torch
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt
import streamlit as st

from src.config import (
    CLASSES, NUM_CLASSES, TARGET_LENGTH, SAMPLE_RATE,
    MODELS_DIR, SAMPLES_DIR, N_MFCC, N_FRAMES
)
from src.features import load_and_preprocess_audio, extract_mfcc_cpu
from src.models import create_model_for_experiment

# Set Streamlit Page Configuration
st.set_page_config(
    page_title="Speech Command Recognition | Fine-Tuned MLP",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.3rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #F3F4F6;
        border-radius: 10px;
        padding: 1rem;
        border-left: 5px solid #2563EB;
    }
    .prediction-badge {
        background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%);
        color: white;
        padding: 1.2rem;
        border-radius: 12px;
        text-align: center;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_trained_model(exp_id):
    """Loads model weights and returns the PyTorch model."""
    ckpt_path = os.path.join(MODELS_DIR, f"{exp_id}_best.pt")
    if not os.path.exists(ckpt_path):
        st.error(f"Checkpoint {ckpt_path} not found! Please train the model first.")
        return None, None

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model, cfg = create_model_for_experiment(exp_id)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    return model, ckpt

def predict_audio(audio_data, model):
    """Preprocesses audio and predicts top probabilities."""
    audio = load_and_preprocess_audio(audio_data)
    mfcc_mat, mfcc_vec = extract_mfcc_cpu(audio)

    input_tensor = torch.tensor(mfcc_vec, dtype=torch.float32).unsqueeze(0)
    
    t0 = time.time()
    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1).numpy()[0]
    inference_time = (time.time() - t0) * 1000

    top_indices = np.argsort(probs)[::-1][:5]
    top_results = [(CLASSES[i], probs[i] * 100) for i in top_indices]

    return audio, mfcc_mat, top_results, inference_time

def main():
    st.markdown('<div class="main-header">🎙️ Speech Command Recognition System</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Fine-Tuned Multilayer Perceptron on Google Speech Commands v0.02 (36 Classes)</div>', unsafe_allow_html=True)

    # Sidebar
    st.sidebar.image("https://upload.wikimedia.org/wikipedia/commons/2/21/Speaker_Icon.svg", width=60)
    st.sidebar.title("Model Configuration")
    model_choice = st.sidebar.selectbox(
        "Select Model Architecture",
        [
            ("E_Best_Combined", "Best Combined MLP (1024-512-256 + BN + GELU)"),
            ("E1_Baseline", "Baseline MLP (512-256-128 + ReLU)"),
            ("E6_BatchNorm", "Batch Normalization MLP (512-256-128)"),
            ("E2_Architecture_Large", "Large MLP (1024-512-256)")
        ],
        format_func=lambda x: x[1]
    )
    exp_id = model_choice[0]
    model, ckpt = load_trained_model(exp_id)

    st.sidebar.markdown("---")
    st.sidebar.subheader("Model Information")
    if ckpt:
        st.sidebar.markdown(f"**Test Accuracy:** `{ckpt.get('test_acc', 0)*100:.2f}%`")
        st.sidebar.markdown(f"**Test Macro F1:** `{ckpt.get('test_macro_f1', 0):.4f}`")
        st.sidebar.markdown(f"**Parameters:** `{ckpt.get('total_params', 0):,}`")

    st.sidebar.markdown("---")
    st.sidebar.subheader("Audio Specification")
    st.sidebar.markdown("""
    - **Sampling Rate:** 16,000 Hz (Mono)
    - **Duration:** 1.0 second (16,000 samples)
    - **Feature Extraction:** 40 MFCCs (101 frames)
    - **Feature Vector:** 4,040 dimensions
    - **Vocabulary:** 35 words + Silence (36 classes)
    """)

    # Main Area: Input Selection
    col_input, col_viz = st.columns([1, 1.2])

    with col_input:
        st.subheader("1. Audio Input Source")
        tab1, tab2, tab3 = st.tabs(["📁 Sample Audio Library", "📤 Upload WAV File", "🎤 Record Audio"])

        audio_bytes = None
        selected_audio = None

        with tab1:
            sample_files = sorted(os.listdir(SAMPLES_DIR)) if os.path.exists(SAMPLES_DIR) else []
            if sample_files:
                chosen_sample = st.selectbox("Choose a pre-recorded keyword:", sample_files, index=sample_files.index("stop.wav") if "stop.wav" in sample_files else 0)
                sample_path = os.path.join(SAMPLES_DIR, chosen_sample)
                selected_audio = sample_path
                with open(sample_path, "rb") as f:
                    audio_bytes = f.read()
            else:
                st.info("No sample files found in samples/ directory.")

        with tab2:
            uploaded_file = st.file_uploader("Upload a 1-second WAV audio file (16 kHz)", type=["wav"])
            if uploaded_file is not None:
                audio_bytes = uploaded_file.read()
                selected_audio = audio_bytes

        with tab3:
            st.info("Record a short 1-second voice command using the audio recorder:")
            recorded_audio = st.audio_input("Record voice command")
            if recorded_audio is not None:
                audio_bytes = recorded_audio.read()
                selected_audio = audio_bytes

        if audio_bytes is not None:
            st.markdown("#### Audio Playback")
            st.audio(audio_bytes, format="audio/wav")

    with col_viz:
        st.subheader("2. Acoustic Analysis & Prediction")

        if selected_audio is not None and model is not None:
            audio_wave, mfcc_mat, top_results, inf_time = predict_audio(selected_audio, model)
            top_word, top_conf = top_results[0]

            # Prediction Display Badge
            st.markdown(f"""
            <div class="prediction-badge">
                <div style="font-size: 0.9rem; text-transform: uppercase; letter-spacing: 1px; opacity: 0.85;">Top Predicted Spoken Keyword</div>
                <div style="font-size: 2.8rem; font-weight: 800; margin: 0.2rem 0;">{top_word.upper()}</div>
                <div style="font-size: 1.1rem; opacity: 0.95;">Confidence: <b>{top_conf:.1f}%</b> | Latency: <b>{inf_time:.2f} ms</b></div>
            </div>
            """, unsafe_allow_html=True)

            # Top 5 Bar Chart
            st.markdown("##### Top 5 Classification Probabilities")
            fig_bar, ax_bar = plt.subplots(figsize=(8, 3))
            words = [r[0] for r in top_results][::-1]
            confs = [r[1] for r in top_results][::-1]
            colors = ['#93C5FD' if i < len(words) - 1 else '#1D4ED8' for i in range(len(words))]
            
            bars = ax_bar.barh(words, confs, color=colors, edgecolor='none', height=0.6)
            ax_bar.set_xlim(0, 100)
            ax_bar.set_xlabel("Probability (%)", fontsize=10)
            for bar in bars:
                w = bar.get_width()
                ax_bar.text(w + 1.5, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va='center', fontsize=9, fontweight='bold')
            ax_bar.grid(axis='x', linestyle='--', alpha=0.5)
            plt.tight_layout()
            st.pyplot(fig_bar)
            plt.close()

            # Waveform & MFCC Visualizer
            with st.expander("🔍 View Preprocessed Waveform & MFCC Matrix", expanded=True):
                fig_spec, (ax_w, ax_m) = plt.subplots(2, 1, figsize=(8, 4.5), sharex=False)
                
                # Waveform
                t = np.linspace(0, 1.0, len(audio_wave))
                ax_w.plot(t, audio_wave, color='#059669', linewidth=1)
                ax_w.set_title("Standardized Audio Waveform (16,000 samples, 1.0s)", fontsize=10, fontweight='bold')
                ax_w.set_ylabel("Amplitude")
                ax_w.set_ylim(-1.1, 1.1)

                # MFCC Matrix
                im = ax_m.imshow(mfcc_mat, origin='lower', aspect='auto', cmap='magma', interpolation='nearest')
                ax_m.set_title("Extracted MFCC Matrix (40 Coefficients × 101 Frames = 4,040 features)", fontsize=10, fontweight='bold')
                ax_m.set_ylabel("MFCC")
                ax_m.set_xlabel("Time Frame (10 ms)")
                plt.tight_layout()
                st.pyplot(fig_spec)
                plt.close()
        else:
            st.info("👈 Please select or record an audio sample from the left panel to run real-time inference.")

    # Bottom Section: Experimental Summary Comparison Table
    st.markdown("---")
    st.subheader("3. Controlled Fine-Tuning Experimental Results")
    summary_path = os.path.join(MODELS_DIR, "experiments_summary.json")
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            summary_data = json.load(f)
        import pandas as pd
        df = pd.DataFrame(summary_data)
        st.dataframe(df, use_container_width=True)

if __name__ == '__main__':
    main()
