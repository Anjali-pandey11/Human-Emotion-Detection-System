import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import time

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="MoodLens AI",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---------------- SESSION STATE FOR PAGE NAV ----------------
if "page" not in st.session_state:
    st.session_state.page = "Home"

# ---------------- CUSTOM CSS (DEEP DARK EDITION) ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght=300;400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif;
    color: #f0f2f6 !important;
}

/* Hide Streamlit default header/toolbar */
header[data-testid="stHeader"] { display: none; }
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }

/* Tightened page spacing */
.block-container { 
    padding-top: 0.5rem !important; 
    padding-bottom: 1rem !important; 
}

/* Pure Deep Dark Animated Background */
.stApp {
    background: linear-gradient(-45deg, #0d0d13, #131324, #09090e, #0b1120);
    background-size: 400% 400%;
    animation: gradientShift 15s ease infinite;
}

@keyframes gradientShift {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

/* ===== NAVBAR SYSTEM ===== */
.navbar-brand {
    display: flex;
    align-items: center;
    gap: 12px;
    font-size: 1.6rem;
    font-weight: 700;
    color: #ffffff !important;
}

.brand-text {
    background: linear-gradient(90deg, #00f5d4, #00bbf9, #9b5de5);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.logo-svg {
    filter: drop-shadow(0 0 8px rgba(0, 245, 212, 0.6));
    animation: logoGlow 3s ease-in-out infinite alternate;
}

@keyframes logoGlow {
    0% { filter: drop-shadow(0 0 4px rgba(0, 245, 212, 0.4)); transform: scale(1); }
    100% { filter: drop-shadow(0 0 12px rgba(0, 187, 249, 0.8)); transform: scale(1.04); }
}

div[data-testid="column"] div.stButton {
    text-align: center;
    margin: 0px auto !important;
}

div[data-testid="column"] div.stButton > button {
    background: rgba(255, 255, 255, 0.02);
    border: 2px solid transparent !important;
    color: #a8b2d1 !important;
    font-weight: 500;
    font-size: 0.95rem;
    padding: 6px 14px !important;
    border-radius: 10px !important;
    transition: all 0.3s cubic-bezier(.4,0,.2,1);
    width: 100%;
    line-height: 1.2 !important;
}

div[data-testid="column"] div.stButton > button:hover {
    color: #00f5d4 !important;
    background: rgba(0, 245, 212, 0.05) !important;
    border-color: rgba(0, 245, 212, 0.2) !important;
    transform: translateY(-1px);
}

/* FORCE HIGH-TECH BOX GLOW INTERFACE FOR THE ACTIVE COMPONENT */
div.nav-active div.stButton > button {
    color: #00f5d4 !important;
    background: rgba(0, 245, 212, 0.08) !important;
    border: 2px solid #00f5d4 !important;
    box-shadow: 0 0 14px rgba(0, 245, 212, 0.45), inset 0 0 6px rgba(0, 245, 212, 0.2) !important;
}

@keyframes fadeInDown {
    from { opacity: 0; transform: translateY(-20px); }
    to { opacity: 1; transform: translateY(0); }
}

@keyframes fadeIn {
    from { opacity: 0; }
    to { opacity: 1; }
}

/* Headline interfaces */
.main-title {
    text-align: center;
    font-size: 3rem;
    font-weight: 700;
    background: linear-gradient(90deg, #00f5d4, #00bbf9, #9b5de5);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: fadeInDown 0.8s ease-out;
    margin-top: 10px;
    margin-bottom: 2px;
}

.sub-title {
    text-align: center;
    color: #a8b2d1;
    font-size: 1.1rem;
    margin-bottom: 25px;
    animation: fadeIn 1.2s ease-out;
    font-style: italic;
}

.about-text {
    color: #ccd6f6;
    font-size: 1.1rem;
    line-height: 1.6;
    margin-bottom: 25px;
    text-align: center;
}

/* Card container - Deep Dark glassmorphism */
.glass-card {
    background: rgba(10, 10, 16, 0.5);
    border-radius: 20px;
    padding: 24px;
    backdrop-filter: blur(20px) saturate(200%);
    -webkit-backdrop-filter: blur(20px) saturate(200%);
    border: 1px solid rgba(255, 255, 255, 0.05);
    box-shadow: 0 12px 40px rgba(0, 0, 0, 0.6);
    animation: fadeInUp 0.6s ease-out;
    margin-bottom: 20px;
}

@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(15px); }
    to { opacity: 1; transform: translateY(0); }
}

/* Emotion badge */
.emotion-badge {
    text-align: center;
    font-size: 2.3rem;
    font-weight: 700;
    padding: 12px;
    border-radius: 15px;
    margin: 10px 0;
    animation: pulse 1.5s infinite;
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
}

@keyframes pulse {
    0% { transform: scale(1); }
    50% { transform: scale(1.02); }
    100% { transform: scale(1); }
}

.stCheckbox label {
    font-size: 1.1rem;
    font-weight: 600;
    color: #00f5d4 !important;
}
div[data-testid="stCheckbox"] p {
    color: #00f5d4 !important;
}

.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, rgba(0,245,212,0.2), rgba(0,187,249,0.2));
    border: 1px solid rgba(0, 245, 212, 0.4);
    border-radius: 12px;
    color: #ffffff;
    font-weight: 600;
    transition: all 0.3s ease;
}

.stButton > button[kind="primary"]:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 20px rgba(0, 245, 212, 0.2);
    border-color: rgba(0, 245, 212, 0.7);
}

/* ===== HIGH TECH HOVER ANIMATION FOR UPLOAD DROPZONE ===== */
[data-testid="stFileUploader"] {
    background: rgba(5, 5, 10, 0.4) !important;
    border: 2px dashed rgba(255, 255, 255, 0.1) !important;
    border-radius: 16px;
    padding: 24px;
    transition: all 0.4s cubic-bezier(0.16, 1, 0.3, 1) !important;
}

[data-testid="stFileUploader"]:hover {
    background: rgba(0, 245, 212, 0.04) !important;
    border: 2px solid #00f5d4 !important;
    box-shadow: 0 0 20px rgba(0, 245, 212, 0.3), inset 0 0 10px rgba(0, 245, 212, 0.1) !important;
    transform: translateY(-2px);
}

.conf-row {
    display: flex;
    align-items: center;
    margin: 8px 0;
}

.conf-label {
    width: 90px;
    font-size: 0.9rem;
    color: #ccd6f6;
}

.conf-bar-bg {
    flex: 1;
    background: rgba(255,255,255,0.04);
    border-radius: 10px;
    overflow: hidden;
    height: 14px;
    margin: 0 8px;
}

.conf-bar-fill {
    height: 100%;
    border-radius: 10px;
    transition: width 0.6s ease;
}

.conf-pct {
    width: 45px;
    font-size: 0.85rem;
    color: #8892b0;
    text-align: right;
}

.status-dot {
    height: 10px;
    width: 10px;
    border-radius: 50%;
    display: inline-block;
    margin-right: 6px;
    animation: blink 1.5s infinite;
}

@keyframes blink { 0%, 100% { opacity: 1; } 50% { opacity: 0.3; } }
.status-live { background-color: #00f5a0; box-shadow: 0 0 10px #00f5a0; }
.status-off { background-color: #ff5e5e; box-shadow: 0 0 10px #ff5e5e; }

.camera-off-box {
    text-align: center;
    padding: 80px 20px;
    border: 2px dashed rgba(255,255,255,0.06);
    border-radius: 15px;
    color: #626980;
    background: rgba(0,0,0,0.15);
}

/* ===== GRID SYSTEM ANIMATED ABOUT MATRIX ===== */
.emotion-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 16px;
    margin-top: 20px;
}

.emotion-card {
    background: rgba(255, 255, 255, 0.02);
    border: 1px solid rgba(255, 255, 255, 0.05);
    border-radius: 14px;
    padding: 20px;
    text-align: center;
    font-size: 1.25rem;
    font-weight: 600;
    transition: all 0.4s cubic-bezier(.4,0,.2,1);
    cursor: default;
    box-shadow: 0 4px 15px rgba(0,0,0,0.2);
}

.emotion-card.happy:hover { border-color: #00f5a0; box-shadow: 0 0 22px rgba(0, 245, 160, 0.3); transform: translateY(-4px); color: #00f5a0; }
.emotion-card.sad:hover { border-color: #5a6e8c; box-shadow: 0 0 22px rgba(90, 110, 140, 0.3); transform: translateY(-4px); color: #5a6e8c; }
.emotion-card.angry:hover { border-color: #ff4d4d; box-shadow: 0 0 22px rgba(255, 77, 77, 0.3); transform: translateY(-4px); color: #ff4d4d; }
.emotion-card.fear:hover { border-color: #9b59b6; box-shadow: 0 0 22px rgba(155, 89, 182, 0.3); transform: translateY(-4px); color: #9b59b6; }
.emotion-card.neutral:hover { border-color: #00bbf9; box-shadow: 0 0 22px rgba(0, 187, 249, 0.3); transform: translateY(-4px); color: #00bbf9; }
.emotion-card.surprise:hover { border-color: #ffd166; box-shadow: 0 0 22px rgba(255, 209, 102, 0.3); transform: translateY(-4px); color: #ffd166; }
</style>
""", unsafe_allow_html=True)

# ---------------- DATA ----------------
emotion_labels = ['angry', 'fear', 'happy', 'neutral', 'sad', 'surprise']

emotion_colors = {
    'angry':    "#ff4d4d",
    'fear':     "#9b59b6",
    'happy':    "#00f5a0",
    'neutral':  "#00bbf9",
    'sad':      "#5a6e8c",
    'surprise': "#ffd166",
}

emotion_emojis = {
    'angry': "😠",
    'fear': "😨",
    'happy': "😄",
    'neutral': "😐",
    'sad': "😢",
    'surprise': "😲",
}

# ---------------- NAVBAR ----------------
nav_col1, nav_col2, nav_col3, nav_col4 = st.columns([3.5, 1.0, 1.0, 1.0])

with nav_col1:
    logo_html = """
    <div class="navbar-brand">
        <svg class="logo-svg" width="34" height="34" viewBox="0 0 100 100" fill="none" xmlns="http://www.w3.org/2000/svg">
            <path d="M50 15C30.67 15 15 30.67 15 50C15 62.24 21.28 72.98 30.82 79.16L35 75C27.5 70.1 22.5 60.6 22.5 50C22.5 34.8 34.8 22.5 50 22.5C65.2 22.5 77.5 34.8 77.5 50C77.5 60.6 72.5 70.1 65 75L69.18 79.16C78.72 72.98 85 62.24 85 50C85 30.67 69.33 15 50 15Z" fill="url(#logo-grad-1)"/>
            <circle cx="50" cy="35" r="5" fill="#00f5d4" />
            <circle cx="35" cy="55" r="4" fill="#00bbf9" />
            <circle cx="65" cy="55" r="4" fill="#9b5de5" />
            <circle cx="50" cy="70" r="5" fill="#ffd166" />
            <line x1="50" y1="35" x2="35" y2="55" stroke="rgba(255,255,255,0.4)" stroke-width="1.5" />
            <line x1="50" y1="35" x2="65" y2="55" stroke="rgba(255,255,255,0.4)" stroke-width="1.5" />
            <line x1="35" y1="55" x2="50" y2="70" stroke="rgba(255,255,255,0.4)" stroke-width="1.5" />
            <line x1="65" y1="55" x2="50" y2="70" stroke="rgba(255,255,255,0.4)" stroke-width="1.5" />
            <defs>
                <linearGradient id="logo-grad-1" x1="15" y1="15" x2="85" y2="85" gradientUnits="userSpaceOnUse">
                    <stop offset="0%" stop-color="#00f5d4" />
                    <stop offset="50%" stop-color="#00bbf9" />
                    <stop offset="100%" stop-color="#9b5de5" />
                </linearGradient>
            </defs>
        </svg>
        <span class="brand-text">MoodLens AI</span>
    </div>
    """
    st.markdown(logo_html, unsafe_allow_html=True)

with nav_col2:
    active = "nav-active" if st.session_state.page == "Home" else ""
    st.markdown(f'<div class="{active}">', unsafe_allow_html=True)
    if st.button("Home", use_container_width=True):
        st.session_state.page = "Home"
    st.markdown('</div>', unsafe_allow_html=True)

with nav_col3:
    active = "nav-active" if st.session_state.page == "About" else ""
    st.markdown(f'<div class="{active}">', unsafe_allow_html=True)
    if st.button("About", use_container_width=True):
        st.session_state.page = "About"
    st.markdown('</div>', unsafe_allow_html=True)

with nav_col4:
    active = "nav-active" if st.session_state.page == "Upload" else ""
    st.markdown(f'<div class="{active}">', unsafe_allow_html=True)
    if st.button("Upload", use_container_width=True):
        st.session_state.page = "Upload"
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("<hr style='margin-top:4px; margin-bottom:15px; border-color: rgba(255,255,255,0.06);'>", unsafe_allow_html=True)

# =========================================================
# ====================== HOME PAGE =======================
# =========================================================
if st.session_state.page == "Home":

    st.markdown('<div class="main-title">Feelings? We got a map for that!</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Because reading minds is too expensive, and guessing always goes wrong!</div>', unsafe_allow_html=True)

    @st.cache_resource
    def get_model():
        return load_model("mobilenet_emotion.keras")

    model = get_model()
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        status_placeholder = st.empty()
        run = st.checkbox("🎥 Start Camera", value=False)
        FRAME_WINDOW = st.empty()
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("### 🧠 Detected Emotion")
        emotion_placeholder = st.empty()
        st.markdown("### 📊 Confidence Levels")
        conf_placeholder = st.empty()
        st.markdown('</div>', unsafe_allow_html=True)

    def render_confidence_bars(pred):
        html = ""
        for i, label in enumerate(emotion_labels):
            pct = float(pred[i]) * 100
            color = emotion_colors[label]
            html += f"""
            <div class="conf-row">
                <div class="conf-label">{emotion_emojis[label]} {label}</div>
                <div class="conf-bar-bg">
                    <div class="conf-bar-fill" style="width:{pct:.1f}%; background:{color};"></div>
                </div>
                <div class="conf-pct">{pct:.1f}%</div>
            </div>
            """
        return html

    def render_emotion_badge(emotion):
        color = emotion_colors[emotion]
        emoji = emotion_emojis[emotion]
        return f"""
        <div class="emotion-badge" style="background: {color}22; color:{color}; border: 2px solid {color};">
            {emoji} {emotion.upper()}
        </div>
        """

    if run:
        status_placeholder.markdown('<span class="status-dot status-live"></span><b style="color:#00f5a0;">LIVE SCANNING</b>', unsafe_allow_html=True)
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            st.error("❌ Could not access the camera.")
        else:
            while run:
                ret, frame = cap.read()
                if not ret: break

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, 1.3, 5)
                current_emotion, current_pred = None, None

                for (x, y, w, h) in faces:
                    face = frame[y:y+h, x:x+w]
                    face = cv2.resize(face, (96, 96))
                    face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
                    face = face.astype("float32")
                    face = np.expand_dims(face, axis=0)
                    face = preprocess_input(face)

                    pred = model.predict(face, verbose=0)[0]
                    idx = int(np.argmax(pred))
                    emotion = emotion_labels[idx]
                    color_bgr = tuple(int(emotion_colors[emotion].lstrip('#')[i:i+2], 16) for i in (4, 2, 0))

                    cv2.rectangle(frame, (x, y), (x+w, y+h), color_bgr, 2)
                    cv2.putText(frame, f"{emotion}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color_bgr, 2)
                    current_emotion, current_pred = emotion, pred

                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                FRAME_WINDOW.image(frame_rgb, channels="RGB", use_container_width=True)

                if current_emotion is not None:
                    emotion_placeholder.markdown(render_emotion_badge(current_emotion), unsafe_allow_html=True)
                    conf_placeholder.markdown(render_confidence_bars(current_pred), unsafe_allow_html=True)
                else:
                    emotion_placeholder.markdown('<div style="text-align:center; color:#888; padding:20px;">Searching for expressions... 👀</div>', unsafe_allow_html=True)
                    conf_placeholder.empty()
                time.sleep(0.01)
            cap.release()
    else:
        status_placeholder.markdown('<span class="status-dot status-off"></span><b style="color:#ff5e5e;">OFFLINE</b>', unsafe_allow_html=True)
        FRAME_WINDOW.markdown('<div class="camera-off-box">📷 Sensor array offline<br><small style="color: #4f5569;">Toggle "Start Camera" to initialize matrix reading</small></div>', unsafe_allow_html=True)
        emotion_placeholder.markdown('<div style="text-align:center; color:#888; padding:20px;">Awaiting feed...</div>', unsafe_allow_html=True)

# =========================================================
# ====================== ABOUT PAGE ======================
# =========================================================
elif st.session_state.page == "About":

    st.markdown('<div class="main-title">The 6 Matrix Classes We Decode</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">How MoodLens AI maps human expressions into data loops instantly.</div>', unsafe_allow_html=True)

    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="about-text">The goal of MoodLens AI is to bridge the gap between human emotions and machines, enabling smarter interaction in applications like mental health analysis, smart surveillance, education tools, and user experience personalization.</div>', unsafe_allow_html=True)
    st.markdown("### 📊 Metrics Matrix Overview")
    st.write("Hover your mouse cursor over the metrics below to reveal hidden visual color effects:")
    
    labels_html = """
    <div class="emotion-grid">
        <div class="emotion-card happy">😄 Happy</div>
        <div class="emotion-card sad">😢 Sad</div>
        <div class="emotion-card angry">😠 Angry</div>
        <div class="emotion-card fear">😨 Fear</div>
        <div class="emotion-card neutral">😐 Neutral</div>
        <div class="emotion-card surprise">😲 Surprise</div>
    </div>
    """
    st.markdown(labels_html, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

# =========================================================
# ====================== UPLOAD PAGE =====================
# =========================================================
elif st.session_state.page == "Upload":

    st.markdown('<div class="main-title">Static Array Processing</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Drop raw matrix configurations here to execute neural tracking checks.</div>', unsafe_allow_html=True)

    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Upload Image File", type=["jpg", "jpeg", "png"], label_visibility="collapsed")

    if uploaded_file is not None:
        if st.button("🔍 Run Full Diagnostic", type="primary", use_container_width=True):
            with st.spinner("Decoding facial orientation matrices..."):
                model_up = load_model("mobilenet_emotion.keras")
                cascade_up = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

                file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
                img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                faces = cascade_up.detectMultiScale(gray, 1.3, 5)

                if len(faces) == 0:
                    st.warning("⚠️ Diagnostics complete: Zero structural faces recorded in current array loop.")
                    st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), use_container_width=True)
                else:
                    pred_res = None
                    for (x, y, w, h) in faces:
                        face = img[y:y+h, x:x+w]
                        face = cv2.resize(face, (96, 96))
                        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
                        face = face.astype("float32")
                        face = np.expand_dims(face, axis=0)
                        face = preprocess_input(face)
                        pred_res = model_up.predict(face, verbose=0)[0]
                        idx = int(np.argmax(pred_res))
                        color_bgr = tuple(int(emotion_colors[emotion_labels[idx]].lstrip('#')[i:i+2], 16) for i in (4, 2, 0))
                        cv2.rectangle(img, (x, y), (x+w, y+h), color_bgr, 3)

                    res_c1, res_c2 = st.columns([2, 1])
                    with res_c1:
                        st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), use_container_width=True)
                    with res_c2:
                        st.markdown("#### 📊 Analysis Readout")
                        conf_html = ""
                        for i, label in enumerate(emotion_labels):
                            pct = float(pred_res[i]) * 100
                            conf_html += f"""
                            <div class="conf-row">
                                <div class="conf-label">{emotion_emojis[label]} {label}</div>
                                <div class="conf-bar-bg"><div class="conf-bar-fill" style="width:{pct}%; background:{emotion_colors[label]};"></div></div>
                                <div class="conf-pct">{pct:.1f}%</div>
                            </div>
                            """
                        st.markdown(conf_html, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)