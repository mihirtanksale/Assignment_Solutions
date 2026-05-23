import io
import os
import tempfile
from pathlib import Path

import cv2
import requests
import streamlit as st
from dotenv import load_dotenv
from gtts import gTTS
from PIL import Image
from transformers import pipeline

APP_DIR = Path(__file__).resolve().parent
load_dotenv(APP_DIR / ".env")


def get_secret(key: str) -> str:
    """Read a key from Streamlit secrets first, then environment variables."""
    if key in st.secrets:
        return st.secrets[key]
    return os.getenv(key, "")

st.set_page_config(page_title="Multimodal AI Assignment App", layout="wide")
st.title("Multimodal AI Playground")
st.caption("Assignment-03: Text, Image, Audio, and Video workflows")

with st.sidebar.expander("API Key Setup", expanded=False):
    st.write("Add keys in .env or .streamlit/secrets.toml when using provider APIs.")
    for name in ["OPENAI_API_KEY", "GOOGLE_API_KEY", "ANTHROPIC_API_KEY", "GROQ_API_KEY"]:
        status = "Configured" if get_secret(name) else "Not configured"
        st.write(f"- {name}: {status}")


@st.cache_resource
def get_text_generator():
    return pipeline("text-generation", model="distilgpt2")


@st.cache_resource
def get_image_captioner():
    return pipeline("image-to-text", model="Salesforce/blip-image-captioning-base")


@st.cache_resource
def get_asr_model():
    return pipeline("automatic-speech-recognition", model="openai/whisper-tiny")


def run_text_to_text(prompt: str) -> str:
    generator = get_text_generator()
    output = generator(prompt, max_new_tokens=80, num_return_sequences=1)
    return output[0]["generated_text"]


def run_text_to_image(prompt: str) -> bytes:
    # Pollinations is a free image-generation endpoint suitable for assignment demos.
    url = f"https://image.pollinations.ai/prompt/{requests.utils.quote(prompt)}"
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    return response.content


def run_image_to_text(image: Image.Image) -> str:
    captioner = get_image_captioner()
    output = captioner(image)
    return output[0]["generated_text"]


def run_audio_to_text(audio_path: str) -> str:
    asr = get_asr_model()
    result = asr(audio_path)
    return result["text"]


def run_text_to_audio(text: str) -> bytes:
    tts = gTTS(text=text, lang="en")
    audio_buffer = io.BytesIO()
    tts.write_to_fp(audio_buffer)
    audio_buffer.seek(0)
    return audio_buffer.read()


def extract_video_frames(video_path: str, max_frames: int = 3):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return []

    indices = [int(total_frames * (i + 1) / (max_frames + 1)) for i in range(max_frames)]
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if ok:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(frame_rgb))
    cap.release()
    return frames


def run_video_to_text(video_path: str) -> str:
    frames = extract_video_frames(video_path)
    if not frames:
        return "Could not read video frames."

    captioner = get_image_captioner()
    captions = []
    for idx, frame in enumerate(frames, start=1):
        caption = captioner(frame)[0]["generated_text"]
        captions.append(f"Frame {idx}: {caption}")
    return "\n".join(captions)


tabs = st.tabs(
    [
        "Text -> Text",
        "Text -> Image",
        "Image -> Text",
        "Text -> Audio",
        "Audio -> Text",
        "Video -> Text",
    ]
)

with tabs[0]:
    prompt = st.text_area("Enter prompt", "Explain transformers in simple terms")
    if st.button("Generate text"):
        with st.spinner("Running text model..."):
            result = run_text_to_text(prompt)
        st.write(result)

with tabs[1]:
    img_prompt = st.text_input("Image prompt", "A futuristic city with rain and neon lights")
    if st.button("Generate image"):
        with st.spinner("Generating image..."):
            image_bytes = run_text_to_image(img_prompt)
        st.image(image_bytes, caption="Generated image")

with tabs[2]:
    uploaded_image = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"], key="image")
    if uploaded_image is not None:
        image = Image.open(uploaded_image)
        st.image(image, caption="Uploaded image", width=320)
        if st.button("Describe image"):
            with st.spinner("Captioning image..."):
                caption = run_image_to_text(image)
            st.write(caption)

with tabs[3]:
    tts_text = st.text_area("Text to synthesize", "Hello, this is a multimodal AI assignment demo.", key="tts")
    if st.button("Generate audio"):
        with st.spinner("Synthesizing audio..."):
            audio_bytes = run_text_to_audio(tts_text)
        st.audio(audio_bytes, format="audio/mp3")
        st.download_button("Download mp3", data=audio_bytes, file_name="generated_audio.mp3")

with tabs[4]:
    uploaded_audio = st.file_uploader("Upload audio", type=["wav", "mp3", "m4a"], key="audio")
    if uploaded_audio is not None:
        suffix = Path(uploaded_audio.name).suffix or ".wav"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_audio:
            temp_audio.write(uploaded_audio.read())
            temp_audio_path = temp_audio.name

        if st.button("Transcribe audio"):
            with st.spinner("Transcribing audio..."):
                transcript = run_audio_to_text(temp_audio_path)
            st.write(transcript)

with tabs[5]:
    uploaded_video = st.file_uploader("Upload video", type=["mp4", "mov", "avi"], key="video")
    if uploaded_video is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp_video:
            temp_video.write(uploaded_video.read())
            temp_video_path = temp_video.name

        st.video(temp_video_path)
        if st.button("Summarize video frames"):
            with st.spinner("Analyzing video frames..."):
                summary = run_video_to_text(temp_video_path)
            st.text(summary)

st.markdown("---")
st.write("Tip: First run may be slow because models are downloaded.")
