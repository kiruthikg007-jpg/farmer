# app.py
"""
Streamlit demo: Farmer Query Assistant (Multilingual) - Hackathon prototype

Features:
- Upload an image (pest/leaf/soil) and/or an audio question (short voice note).
- Simple placeholder "vision" prediction (stub) that returns label + confidence.
- Simple placeholder "STT" for audio (stub).
- LLM-style templated answer generation (deterministic, safe).
- TTS audio generation using pyttsx3 (offline) if available; falls back to gTTS (online).
- Option to choose dialect / language for audio reply (e.g., English, Hindi, Tamil).
- Clearly labeled hooks where you can integrate real ML models / APIs.

How to run:
1. pip install streamlit pillow pydub gTTS pyttsx3
   (pyttsx3 may have system-level audio engine dependencies; gTTS requires internet.)
2. streamlit run app.py
"""

import streamlit as st
from PIL import Image
import io
import base64
import tempfile
import os
import random
import datetime

# Optional libraries for audio/text -> speech
try:
    import pyttsx3
    _HAS_PYTTSX3 = True
except Exception:
    _HAS_PYTTSX3 = False

try:
    from gtts import gTTS
    _HAS_GTTS = True
except Exception:
    _HAS_GTTS = False

# -----------------------------------------------------------------------
# ---- Utility / placeholder ML functions (replace with real models) ---
# -----------------------------------------------------------------------

# Simple pest database for demo purposes
PEST_DB = {
    "brown_spot": {
        "name": "Brown Spot (Leaf blight)",
        "crops": ["rice", "tomato"],
        "immediate": [
            "Remove strongly infected leaves and burn/dispose away from field.",
            "Avoid overhead irrigation to reduce leaf wetness."
        ],
        "spray": "Apply neem oil or copper fungicide in evening; follow label instructions.",
        "safety": "Wear gloves and avoid contact with skin. Keep children away."
    },
    "early_blight": {
        "name": "Early Blight",
        "crops": ["tomato", "potato"],
        "immediate": [
            "Remove infected leaves and improve airflow between plants.",
            "Water at the base, not overhead."
        ],
        "spray": "Use recommended copper fungicide or neem formulations.",
        "safety": "Use protective gear when spraying. Follow local regulations."
    },
    "aphids": {
        "name": "Aphid infestation",
        "crops": ["many vegetables"],
        "immediate": [
            "Wash plants with a strong jet of water to dislodge aphids.",
            "Encourage natural predators (ladybirds)."
        ],
        "spray": "If severe, use soap-based organic spray or approved insecticide.",
        "safety": "Do not spray during high bee activity. Wear PPE."
    },
    "nutrient_def": {
        "name": "Possible Nutrient Deficiency (Nitrogen/Potassium)",
        "crops": ["general"],
        "immediate": [
            "Check soil moisture and drainage.",
            "Inspect older vs newer leaves for pattern of yellowing."
        ],
        "spray": "Apply balanced NPK fertilizer as per soil test recommendations.",
        "safety": "Avoid over-application of fertilizers."
    },
}

def dummy_image_predict(image: Image.Image):
    """
    Placeholder vision model:
    - Randomly picks a 'prediction' from the PEST_DB with a pseudo-confidence.
    Replace this function with your actual vision model inference.
    """
    keys = list(PEST_DB.keys())
    choice = random.choice(keys)
    confidence = round(random.uniform(0.65, 0.95), 2)
    return {"key": choice, "label": PEST_DB[choice]["name"], "confidence": confidence}

def dummy_audio_transcribe(audio_bytes: bytes):
    """
    Placeholder STT:
    - Returns a simple canned transcription or randomized short questions.
    Replace this with an actual STT (whisper / VOSK / cloud STT).
    """
    sample_transcriptions = [
        "What is this pest on my tomato leaves?",
        "Leaves turning yellow, what to do?",
        "How do I control insects on my crop?",
        "Is it safe to spray pesticide now?"
    ]
    return random.choice(sample_transcriptions)

def generate_answer_text(crop: str,
                         image_label: str,
                         confidence: float,
                         transcription: str,
                         dialect: str):
    """
    Very small 'LLM-like' templated reply generator.
    Replace this with an LLM prompt call (with constraints) in production.
    """
    # Find DB entry by matching label (simple lookup)
    entry = None
    for k, v in PEST_DB.items():
        if v["name"] == image_label or k in image_label.lower():
            entry = v
            break
    if entry is None:
        # fallback
        answer = (
            f"I cannot confidently identify the issue from the photo (confidence {confidence}). "
            "Please provide another close-up photo or short video of affected areas."
        )
    else:
        steps = entry["immediate"]
        spray = entry["spray"]
        safety = entry["safety"]
        answer = (
            f"Likely: {entry['name']} (confidence {confidence}).\n"
            f"Immediate: {steps[0]} {steps[1] if len(steps)>1 else ''}\n"
            f"Treatment suggestion: {spray}\n"
            f"Safety: {safety}\n"
            "If >20% of plants affected, contact local agriculture extension."
        )
    # Make reply concise for spoken audio
    spoken = (
        f"{entry['name']}. {steps[0]}. {spray}. Safety: {safety}."
        if entry else answer
    )
    return {"text": answer, "spoken": spoken}

# -----------------------------------------------------------------------
# ---- TTS helpers ------------------------------------------------------
# -----------------------------------------------------------------------

def tts_generate_offline(text: str, lang: str = "en", filename: str = None):
    """
    Try to use pyttsx3 (offline). Returns path to audio file (wav).
    If pyttsx3 is unavailable, raises Exception.
    """
    if not _HAS_PYTTSX3:
        raise RuntimeError("pyttsx3 not available in this environment.")
    engine = pyttsx3.init()
    # Optionally set voice properties: for real dialects, swap the voice id here
    engine.setProperty('rate', 160)
    if filename is None:
        fd, filename = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
    engine.save_to_file(text, filename)
    engine.runAndWait()
    return filename

def tts_generate_gtts(text: str, lang: str = "en", filename: str = None):
    """
    Use gTTS to create an mp3. Requires Internet.
    """
    if not _HAS_GTTS:
        raise RuntimeError("gTTS not available in this environment.")
    if filename is None:
        fd, filename = tempfile.mkstemp(suffix=".mp3")
        os.close(fd)
    tts = gTTS(text=text, lang=lang)
    tts.save(filename)
    return filename

def make_audio_from_text(text: str, dialect: str):
    """
    Unified wrapper:
    - dialect: "English", "Hindi", "Tamil" for this demo maps to language codes.
    - Prefer offline (pyttsx3) if available, otherwise try gTTS.
    - Returns path to audio file ready to play with st.audio.
    """
    lang_map = {"English": "en", "Hindi": "hi", "Tamil": "ta"}
    lang_code = lang_map.get(dialect, "en")
    # Try offline first
    try:
        if _HAS_PYTTSX3:
            path = tts_generate_offline(text, lang=lang_code)
            return path
    except Exception:
        pass
    # Fallback to gTTS
    try:
        if _HAS_GTTS:
            path = tts_generate_gtts(text, lang=lang_code)
            return path
    except Exception as e:
        st.warning("TTS not available: " + str(e))
    return None

# -----------------------------------------------------------------------
# ---- Streamlit UI ----------------------------------------------------
# -----------------------------------------------------------------------

st.set_page_config(page_title="Farmer Query Assistant - Demo", layout="wide")
st.title("🌾 Farmer Query Assistant — Hackathon Prototype")
st.write(
    "Upload a *photo* of the crop problem and/or a short *voice note*. "
    "This demo shows the **flow**: image -> identification -> advice -> spoken reply."
)

col1, col2 = st.columns([1, 1])

with col1:
    st.header("1) Input")
    uploaded_image = st.file_uploader("Upload image (leaf / pest / soil)", type=["png", "jpg", "jpeg"])
    uploaded_audio = st.file_uploader("Upload voice note (optional, mp3/wav)", type=["mp3", "wav", "m4a"], accept_multiple_files=False)
    st.write("Select crop and dialect for localized reply:")
    crop = st.selectbox("Crop (for context)", ["tomato", "rice", "potato", "mixed/other"])
    dialect = st.selectbox("Reply dialect / language", ["English", "Hindi", "Tamil"])
    run_demo = st.button("Run analysis and generate spoken reply")

with col2:
    st.header("2) Results")
    result_placeholder = st.empty()
    audio_placeholder = st.empty()
    log = st.empty()

# storage for last outputs
last_prediction = None
last_transcription = None
last_answer = None
last_audio_path = None

if run_demo:
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log.info(f"Running demo at {now}...")

    # 1) Show image if present and run image predictor
    if uploaded_image:
        image = Image.open(uploaded_image).convert("RGB")
        st.image(image, caption="Uploaded image", use_column_width=True)
        with st.spinner("Running vision model (placeholder)..."):
            prediction = dummy_image_predict(image)
        last_prediction = prediction
        st.success(f"Predicted: **{prediction['label']}**  (confidence {prediction['confidence']})")
    else:
        st.info("No image uploaded — skipping vision step.")
        prediction = {"label": "unknown", "confidence": 0.0}
        last_prediction = prediction

    # 2) Transcribe audio if present (placeholder)
    if uploaded_audio:
        # read bytes
        audio_bytes = uploaded_audio.read()
        with st.spinner("Transcribing audio (placeholder)..."):
            transcription = dummy_audio_transcribe(audio_bytes)
        last_transcription = transcription
        st.write("**Transcription (simulated):**", transcription)
    else:
        transcription = ""
        st.info("No audio uploaded.")

    # 3) Generate LLM-style answer
    with st.spinner("Composing answer..."):
        answer = generate_answer_text(
            crop=crop,
            image_label=prediction["label"],
            confidence=prediction["confidence"],
            transcription=transcription,
            dialect=dialect
        )
    last_answer = answer
    st.markdown("**Advice (text):**")
    st.write(answer["text"])

    # 4) Generate TTS audio
    st.info("Generating spoken reply...")
    spoken_text = answer["spoken"] if "spoken" in answer else answer["text"]
    # Add a short leading prompt in dialect
    lead = {
        "English": "Hello farmer. ",
        "Hindi": "नमस्ते किसान. ",
        "Tamil": "வணக்கம் விவசாயி. "
    }.get(dialect, "")
    final_spoken = lead + spoken_text

    try:
        audio_path = make_audio_from_text(final_spoken, dialect)
        if audio_path:
            last_audio_path = audio_path
            st.success("Spoken reply ready.")
            audio_bytes = open(audio_path, "rb").read()
            audio_placeholder.audio(audio_bytes, format="audio/wav" if audio_path.endswith(".wav") else "audio/mp3")
            # Offer download
            b64 = base64.b64encode(audio_bytes).decode()
            href = f'<a href="data:audio/mpeg;base64,{b64}" download="reply_audio.mp3">Download spoken reply</a>'
            st.markdown(href, unsafe_allow_html=True)
        else:
            st.warning("TTS not available in this environment. Displaying text instead.")
            st.write(final_spoken)
    except Exception as e:
        st.error(f"TTS generation failed: {e}")
        st.write(final_spoken)

    # 5) Show "next steps" action buttons
    st.markdown("---")
    st.write("**Next actions (demo):**")
    cols = st.columns(3)
    if cols[0].button("Save case to DB"):
        st.success("Saved (demo). You can wire this to your DB in `save_case()`.")
    if cols[1].button("Request expert review"):
        st.info("Expert review requested (demo). In production this would enqueue for agronomist.")
    if cols[2].button("Ask follow-up question"):
        st.info("Follow-up: What is the approximate % of plants affected? (demo)")

# Footer / instructions for developers
st.markdown("---")
st.header("Developer notes — where to integrate real models")
st.markdown("""
- **Vision model:** replace `dummy_image_predict()` with your trained classifier or CLIP-based detector. Return a structured result: `{key, label, confidence, heatmaps}`.
- **STT:** replace `dummy_audio_transcribe()` with an offline STT (Whisper local, VOSK) or cloud STT when connectivity allows.
- **LLM reasoning:** replace `generate_answer_text()` with a safe prompt to an LLM (local or hosted). Always pass a small, verified KB and safety guardrails. Consider a deterministic post-check that maps LLM answers to approved treatment snippets.
- **TTS/dialect:** for quick offline demos use `pyttsx3`. For higher-quality dialect voices, integrate a fine-tuned TTS model or a cloud TTS provider (or gTTS as fallback).
- **Offline mode:** keep a small on-device classifier and canned answer bank so core flows work with no internet.
""")

st.caption("This prototype is for demo / hackathon use. Do not use for medical or pesticide decisions without proper expert validation and compliance.")
