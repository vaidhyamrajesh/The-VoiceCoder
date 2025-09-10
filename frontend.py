# app.py
import base64
import streamlit as st
from backend.rewrite_service import rewrite_text
from backend.tts_service import synthesize

st.set_page_config(page_title="EchoVerse", layout="wide")
st.title("🎧 EchoVerse — AI Audiobook Creator")

# Sidebar
st.sidebar.header("Settings")
tone = st.sidebar.selectbox("Select Tone", ["Neutral", "Suspenseful", "Inspiring"])
voice = st.sidebar.selectbox("Select Voice", ["AllisonV3Voice", "Lisa", "Michael"])

# Input area
uploaded = st.file_uploader("Upload a .txt file", type=["txt"])
input_text = st.text_area("Or paste text here", height=300)

if uploaded is not None and not input_text.strip():
    input_text = uploaded.read().decode("utf-8", errors="ignore")

if st.button("Generate Audiobook"):
    if not input_text.strip():
        st.warning("Please enter or upload some text.")
    else:
        with st.spinner("Rewriting text..."):
            rewritten = rewrite_text(input_text, tone)

        st.subheader("Comparison")
        col1, col2 = st.columns(2)
        col1.markdown("**Original Text**")
        col1.write(input_text)
        col2.markdown(f"**{tone} Version**")
        col2.write(rewritten)

        with st.spinner("Synthesizing audio..."):
            audio = synthesize(rewritten, voice)

        if audio:
            st.success("Audio generated!")
            st.audio(audio, format="audio/mp3")

            b64 = base64.b64encode(audio).decode()
            st.markdown(
                f'<a href="data:audio/mp3;base64,{b64}" download="echoverse.mp3">📥 Download MP3</a>',
                unsafe_allow_html=True
            )
        else:
            st.error("Audio synthesis failed. Check API keys.")
