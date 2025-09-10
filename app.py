# app.py
"""
EchoVerse - Streamlit app
Features:
 - Accept text via paste or .txt upload
 - Tone-adaptive rewrite via IBM watsonx Granite model
 - Convert rewritten text to audio via IBM Watson Text-to-Speech
 - Side-by-side comparison and download/playback of mp3
"""

import os
import io
import base64
import streamlit as st
from tempfile import NamedTemporaryFile
from dotenv import load_dotenv
import requests
from pathlib import Path
from typing import Tuple

# Load env
load_dotenv()

# === Configuration from env ===
WATSONX_API_KEY = os.getenv("WATSONX_API_KEY")    # watsonx runtime or SDK key
WATSONX_URL = os.getenv("WATSONX_URL")          # watsonx runtime endpoint
WATSONX_MODEL = os.getenv("WATSONX_MODEL", "ibm/granite-13b-instruct-v2")

TTS_API_KEY = os.getenv("TTS_API_KEY")          # IBM Text to Speech API Key
TTS_URL = os.getenv("TTS_URL")                  # TTS service URL (example: https://api.us-south.text-to-speech.watson.cloud.ibm.com)
TTS_VOICE = os.getenv("TTS_VOICE", "AllisonV3Voice")  # changeable


# ====== Helper: watsonx rewrite (prompt-chaining style) ======
def rewrite_with_tone_watsonx(input_text: str, tone: str) -> str:
    """
    Uses a watsonx Granite model via REST inference endpoint to rewrite text in the chosen tone.
    Note: many watsonx customers use the watsonx.ai runtime or the IBM watsonx python SDK.
    This function shows a straightforward HTTP POST approach (replace URL/headers to match your watsonx runtime).
    """
    # Basic prompt chaining: 1) analyze meaning; 2) rewrite in requested tone preserving meaning
    analyze_prompt = (
        "Summarize the core meaning and facts in the following text in 2-3 short bullet points. "
        "Do not add new facts.\n\nText:\n" + input_text
    )
    rewrite_prompt = (
        "Using the bullets below as the semantic constraints and the original text, rewrite the original text into a "
        f"single fluent passage with the requested tone: **{tone}**. Preserve the meaning and essential facts, do not invent details. "
        "Keep readability high, vary sentence rhythm, and make it engaging.\n\nBullets:\n{bullets}\n\nOriginal:\n" + input_text
    )

    # 1) Call watsonx to get bullets (semantic extraction)
    # NOTE: The exact runtime API shape can vary by setup — adapt headers/paths if using the official SDK.
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {WATSONX_API_KEY}"
    }

    # Step 1: get bullets
    payload1 = {
        "model": WATSONX_MODEL,
        "input": analyze_prompt,
        "max_output_tokens": 256,
        "temperature": 0.0
    }
    r1 = requests.post(f"{WATSONX_URL}/v1/generate", json=payload1, headers=headers, timeout=30)
    if r1.status_code != 200:
        st.error(f"watsonx analysis call failed ({r1.status_code}): {r1.text}")
        return input_text
    data1 = r1.json()
    # This example expects model output at data1['output'][0]['content'] or similar — adapt if your runtime returns a different field.
    bullets = extract_text_from_watsonx_response(data1)

    # Step 2: rewrite using the bullets
    final_prompt = rewrite_prompt.replace("{bullets}", bullets)
    payload2 = {
        "model": WATSONX_MODEL,
        "input": final_prompt,
        "max_output_tokens": 1024,
        "temperature": 0.7
    }
    r2 = requests.post(f"{WATSONX_URL}/v1/generate", json=payload2, headers=headers, timeout=60)
    if r2.status_code != 200:
        st.error(f"watsonx rewrite call failed ({r2.status_code}): {r2.text}")
        return input_text
    data2 = r2.json()
    rewritten = extract_text_from_watsonx_response(data2)
    return rewritten


def extract_text_from_watsonx_response(resp_json) -> str:
    """
    Small helper to pull text out of watsonx REST response.
    Adjust depending on your runtime's JSON structure.
    """
    # Common patterns: resp_json['output'][0]['content'][0]['text'] or resp_json['outputs'][0]['content']
    try:
        # Try a few heuristics
        if "output" in resp_json and isinstance(resp_json["output"], list):
            parts = []
            for item in resp_json["output"]:
                if isinstance(item, dict):
                    txt = item.get("content") or item.get("text") or item.get("generated_text")
                    if isinstance(txt, list):
                        # join nested
                        for t in txt:
                            if isinstance(t, dict) and "text" in t:
                                parts.append(t["text"])
                            elif isinstance(t, str):
                                parts.append(t)
                    elif isinstance(txt, str):
                        parts.append(txt)
            return "\n".join(parts).strip() or str(resp_json)
        # fallback
        if "generations" in resp_json:
            return "\n".join([g.get("text","") for g in resp_json["generations"]]).strip()
    except Exception:
        pass
    # last-resort: return entire json as text
    return str(resp_json)


# ====== Helper: IBM Watson Text to Speech ======
def synthesize_audio_ibm_tts(text: str, voice: str = TTS_VOICE) -> Tuple[bytes, str]:
    """
    Synthesizes speech using IBM Watson Text-to-Speech REST API and returns (audio_bytes, content_type)
    """
    # Use basic auth with apikey for Watson TTS
    tts_endpoint = f"{TTS_URL}/v1/synthesize"
    auth = ("apikey", TTS_API_KEY)

    headers = {
        "Content-Type": "application/json",
        "Accept": "audio/mp3"
    }
    payload = {"text": text, "voice": voice, "accept": "audio/mp3"}

    r = requests.post(tts_endpoint, auth=auth, json=payload, headers=headers, stream=True, timeout=60)
    if r.status_code != 200:
        # Surface error to user
        st.error(f"TTS synth failed ({r.status_code}): {r.text}")
        return b"", "audio/mp3"
    return r.content, r.headers.get("Content-Type", "audio/mp3")


# ====== Streamlit UI ======
st.set_page_config(page_title="EchoVerse — AI Audiobook Creator", layout="wide")
st.title("🎧 EchoVerse — Tone-Adaptive Audiobook Generator")

col1, col2 = st.columns([3, 2])

with col1:
    st.header("Input")
    uploaded = st.file_uploader("Upload .txt file (or paste below)", type=["txt"])
    input_text = st.text_area("Or paste text here", height=300)

    if uploaded is not None and (not input_text.strip()):
        try:
            raw = uploaded.read()
            # try decode
            input_text = raw.decode("utf-8")
        except Exception:
            input_text = raw.decode("latin-1", errors="ignore")

    st.write("Select tone and voice:")
    tone = st.selectbox("Tone", ["Neutral", "Suspenseful", "Inspiring"])
    voice = st.selectbox("Voice", ["AllisonV3Voice", "Lisa", "Michael", "Allison"], index=0)

    generate_btn = st.button("Rewrite & Generate Audio")

with col2:
    st.header("Controls & Settings")
    st.markdown("""
    **Tips**:
    - Short chapters (~300-800 words) work best for single audio files.
    - Use the side-by-side comparison to tune style before downloading.
    """)
    st.markdown("### Credentials check")
    st.write("watsonx key loaded:", bool(WATSONX_API_KEY))
    st.write("TTS key loaded:", bool(TTS_API_KEY))

# Main flow
if generate_btn:
    if not input_text.strip():
        st.warning("Please paste text or upload a .txt file.")
    else:
        with st.spinner("Rewriting text with the requested tone..."):
            rewritten = rewrite_with_tone_watsonx(input_text, tone)
        # Show side-by-side
        st.subheader("Comparison")
        c1, c2 = st.columns(2)
        c1.markdown("**Original**")
        c1.write(input_text)
        c2.markdown(f"**{tone} (Rewritten)**")
        c2.write(rewritten)

        # Convert to speech
        with st.spinner("Converting rewritten text to audio..."):
            audio_bytes, content_type = synthesize_audio_ibm_tts(rewritten, voice)
        if audio_bytes:
            st.success("Audio ready! Play below or download as MP3.")
            # Play in-app
            st.audio(audio_bytes, format=content_type)

            # Provide download
            b64 = base64.b64encode(audio_bytes).decode()
            href = f'<a href="data:audio/mp3;base64,{b64}" download="echoverse_narration.mp3">Download MP3</a>'
            st.markdown(href, unsafe_allow_html=True)
