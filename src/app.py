
from pathlib import Path
import textwrap
import streamlit as st
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from torchvision import models, transforms
import matplotlib
import cv2
matplotlib.use("Agg")
import matplotlib.cm as cm


# =========================================================
# 1. CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "efficientnet_b0_best.pth"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGE_SIZE = 224

def render_html(content, **kwargs):
    """Render HTML directly instead of passing it through Markdown parsing."""
    content = textwrap.dedent(content).strip()
    # Callers may still pass unsafe_allow_html=True from older versions.
    kwargs.pop("unsafe_allow_html", None)
    st.html(content)

# =========================================================
# 2. PREMIUM UI CSS
# =========================================================

render_html("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --background: #080D18;
    --panel: #101B2B;
    --panel-light: #142238;
    --border: rgba(148,163,184,0.15);
    --muted: #91A0B7;
    --white: #F4F7FC;
    --blue: #5B9CFF;
    --cyan: #55D6E8;
}

html, body, [data-testid="stAppViewContainer"] {
    background:
        radial-gradient(ellipse at 12% 5%, rgba(36,105,220,.16), transparent 35%),
        radial-gradient(ellipse at 90% 25%, rgba(25,183,220,.09), transparent 32%),
        #080D18 !important;
    color: var(--white);
    font-family: 'DM Sans', sans-serif;
    background-attachment: fixed;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    display: none;
}

.block-container {
    max-width: 1240px;
    padding-top: 1.5rem;
    padding-bottom: 4rem;
}

#MainMenu, footer {
    visibility: hidden;
}

/* TOP NAVIGATION */

.topbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 8px 0 22px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 45px;
}

.brand {
    display: flex;
    align-items: center;
    gap: 12px;
    font-family: 'Manrope', sans-serif;
    font-size: 19px;
    font-weight: 800;
    letter-spacing: -0.7px;
}

.brand-mark {
    width: 38px;
    height: 38px;
    border-radius: 12px;
    display: flex;
    align-items: center;
    justify-content: center;
    background: linear-gradient(135deg, #397DF6, #42C8E8);
    color: white;
    font-size: 20px;
    font-weight: 800;
    box-shadow: 0 0 25px rgba(65,153,255,.35);
}

.status-pill {
    color: #8FE4C0;
    border: 1px solid rgba(143,228,192,.25);
    background: rgba(143,228,192,.07);
    border-radius: 30px;
    padding: 8px 14px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1px;
}

/* ANIMATIONS */

@keyframes fadeUp {
    from {
        opacity: 0;
        transform: translateY(18px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes ambientGlow {
    0%, 100% {
        box-shadow: 0 0 18px rgba(65,153,255,.25);
    }
    50% {
        box-shadow: 0 0 35px rgba(65,153,255,.55);
    }
}

@keyframes borderFlow {
    0%, 100% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
}

@keyframes growBar {
    from { width: 0; }
}

@keyframes scan {
    0% {
        top: 0;
        opacity: 0;
    }
    15% { opacity: 1; }
    85% { opacity: 1; }
    100% {
        top: 100%;
        opacity: 0;
    }
}

@keyframes pulse {
    0%, 100% { opacity: .45; }
    50% { opacity: 1; }
}

/* HERO */

.hero {
    text-align: center;
    padding: 20px 0 48px;
    animation: fadeUp .9s ease-out both;
}

.eyebrow {
    display: inline-block;
    color: #79B7FF;
    font-size: 11px;
    letter-spacing: 2.5px;
    font-weight: 700;
    text-transform: uppercase;
    margin-bottom: 20px;
}

.hero h1 {
    font-family: 'Manrope', sans-serif;
    font-size: clamp(38px, 5.5vw, 66px);
    line-height: 1.12;
    letter-spacing: -3px;
    font-weight: 800;
    color: #F5F8FF;
    margin: 0 auto 18px;
    text-shadow: 0 0 35px rgba(65,150,255,.12);
}

.gradient-text {
    background: linear-gradient(95deg, #62A5FF, #5CE0E8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero p {
    color: #9AAAC1;
    font-size: 15px;
    line-height: 1.9;
    max-width: 630px;
    margin: auto;
}

/* HEADINGS */

.section-heading {
    font-family: 'Manrope', sans-serif;
    font-size: 23px;
    font-weight: 750;
    letter-spacing: -.7px;
    color: #F3F6FC;
    margin-bottom: 6px;
}

.section-sub {
    color: var(--muted);
    font-size: 13px;
    margin-bottom: 22px;
}

.panel-label {
    color: #A6B6CB;
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin-bottom: 17px;
}

/* PANELS */

.panel {
    background: linear-gradient(145deg, #111D2E, #0D1726);
    border: 1px solid var(--border);
    border-radius: 19px;
    padding: 24px;
    transition: .25s ease;
}

.panel:hover {
    border-color: rgba(91,156,255,.4);
    box-shadow: 0 12px 35px rgba(0,0,0,.2);
    transform: translateY(-2px);
}

.result-card {
    border-radius: 18px;
    padding: 25px;
    border: 1px solid var(--border);
    background: linear-gradient(145deg, #142238, #101A2A);
    margin: 12px 0 20px;
    animation: fadeUp .7s ease-out both;
    transition: .25s ease;
}

.result-card:hover {
    transform: translateY(-3px);
}

.result-real {
    border-color: rgba(73,211,160,.35);
    box-shadow: inset 0 0 35px rgba(73,211,160,.035);
}

.result-fake {
    border-color: rgba(255,105,125,.4);
    box-shadow: inset 0 0 35px rgba(255,105,125,.045);
}

.result-label {
    color: #A6B6CB;
    font-size: 11px;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    font-weight: 700;
}

.result-value {
    font-family: 'Manrope', sans-serif;
    font-size: 42px;
    font-weight: 800;
    margin: 8px 0;
    letter-spacing: -1.5px;
}

.real-text { color: #62DDB0; }
.fake-text { color: #FF8292; }

/* METRIC CARDS */

.metric-box {
    background: #101B2B;
    border: 1px solid var(--border);
    padding: 17px;
    border-radius: 13px;
    transition: .25s ease;
}

.metric-box:hover {
    border-color: rgba(91,156,255,.4);
    transform: translateY(-3px);
}

.metric-name {
    color: #8FA0B8;
    font-size: 12px;
    margin-bottom: 8px;
}

.metric-value {
    color: #F4F7FC;
    font-family: 'Manrope', sans-serif;
    font-size: 23px;
    font-weight: 750;
}

/* UPLOADER */

div[data-testid="stFileUploader"] {
    background: #101B2B;
    border: 1px dashed rgba(105,163,255,.5);
    border-radius: 14px;
    padding: 15px;
}

div[data-testid="stFileUploader"] section {
    background: transparent;
}

/* BUTTON */

.stButton > button {
    width: 100%;
    height: 49px;
    border: none;
    border-radius: 11px;
    color: white;
    font-family: 'DM Sans', sans-serif;
    font-weight: 700;
    font-size: 14px;
    background: linear-gradient(100deg, #347FF5, #39BDE1);
    transition: all .25s ease;
}

.stButton > button:hover {
    border: none;
    color: white;
    filter: brightness(1.12);
    box-shadow: 0 7px 25px rgba(50,130,245,.3);
    transform: translateY(-2px);
}

/* SCORE BARS */

.score-track {
    height: 9px;
    background: #253247;
    border-radius: 20px;
    overflow: hidden;
    margin-top: 9px;
}

.score-fill {
    height: 100%;
    border-radius: 20px;
    animation: growBar 1.3s cubic-bezier(.2,.8,.2,1) both;
}

/* HEATMAP */

.heatmap-frame {
    padding: 5px;
    border-radius: 16px;
    background: linear-gradient(135deg, #347FF5, #45D5E8, #347FF5);
    background-size: 200% 200%;
    animation: borderFlow 5s ease infinite;
}

.heatmap-inner {
    background: #101B2B;
    border-radius: 12px;
    padding: 5px;
}

/* SCANNING VISUAL */

.scan-container {
    position: relative;
    overflow: hidden;
    border-radius: 13px;
}

.scan-line {
    position: absolute;
    left: 0;
    right: 0;
    height: 3px;
    background: linear-gradient(
        90deg,
        transparent,
        #55D6E8,
        #5B9CFF,
        transparent
    );
    box-shadow: 0 0 18px #55D6E8;
    animation: scan 2.4s linear infinite;
    pointer-events: none;
}

/* STATUS */

[data-testid="stStatusWidget"] {
    background: #101B2B;
    border: 1px solid rgba(91,156,255,.25);
    border-radius: 13px;
}

/* IMAGES */

[data-testid="stImage"] img {
    border-radius: 13px;
}

/* FOOTER */

.footer {
    text-align: center;
    color: #687991;
    font-size: 11px;
    letter-spacing: 1px;
    padding-top: 35px;
    margin-top: 55px;
    border-top: 1px solid var(--border);
}

/* ACCESSIBILITY */

@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation-duration: .01ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: .01ms !important;
    }
}

</style>
""")


# =========================================================
# 3. MODEL LOADING
# =========================================================

@st.cache_resource
def load_model():

    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(1280, 2)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {MODEL_PATH}"
        )

    try:
        checkpoint = torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=True
        )
    except TypeError:
        checkpoint = torch.load(
            MODEL_PATH,
            map_location=DEVICE
        )

    if isinstance(checkpoint, dict):
        if "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        elif "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    cleaned_state_dict = {}

    for key, value in state_dict.items():
        new_key = key.replace("module.", "", 1)
        cleaned_state_dict[new_key] = value

    model.load_state_dict(cleaned_state_dict)

    model.to(DEVICE)
    model.eval()

    return model

# =========================================================
# 3.1 FACE DETECTION AND CROPPING
# =========================================================

@st.cache_resource
def load_face_detector():

    cascade_path = (
        cv2.data.haarcascades
        + "haarcascade_frontalface_default.xml"
    )

    detector = cv2.CascadeClassifier(cascade_path)

    if detector.empty():
        raise RuntimeError(
            "Could not load Haar Cascade face detector."
        )

    return detector


def detect_and_crop_face(image, padding=0.20):

    detector = load_face_detector()

    rgb = np.array(image.convert("RGB"))

    gray = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2GRAY
    )

    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40)
    )

    if len(faces) == 0:
        return None

    # Select the largest detected face
    x, y, w, h = max(
        faces,
        key=lambda face: face[2] * face[3]
    )

    height, width = rgb.shape[:2]

    pad_x = int(w * padding)
    pad_y = int(h * padding)

    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)

    x2 = min(width, x + w + pad_x)
    y2 = min(height, y + h + pad_y)

    face_crop = rgb[y1:y2, x1:x2]

    return Image.fromarray(face_crop)


# =========================================================
# 4. IMAGE TRANSFORMATION
# =========================================================

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# =========================================================
# 5. GRAD-CAM IMPLEMENTATION
# =========================================================

def generate_gradcam(model, input_tensor, target_class):

    activations = []
    gradients = []

    target_layer = model.features[-1]

    def forward_hook(module, inputs, output):
        activations.append(output)

        output.register_hook(
            lambda grad: gradients.append(grad)
        )

    handle = target_layer.register_forward_hook(forward_hook)

    try:
        model.zero_grad(set_to_none=True)

        input_tensor = (
            input_tensor.clone()
            .detach()
            .requires_grad_(True)
        )

        output = model(input_tensor)

        score = output[:, target_class]
        score.backward()

        if not activations or not gradients:
            raise RuntimeError(
                "Grad-CAM activation or gradient was not captured."
            )

        feature_maps = activations[0].detach()
        grads = gradients[0].detach()

        weights = grads.mean(
            dim=(2, 3),
            keepdim=True
        )

        cam = (weights * feature_maps).sum(dim=1)
        cam = torch.relu(cam)

        cam = torch.nn.functional.interpolate(
            cam.unsqueeze(1),
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False
        ).squeeze()

        cam = cam.cpu().numpy()

        cam -= cam.min()
        cam /= (cam.max() + 1e-8)

        return cam

    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)


# =========================================================
# 6. GRAD-CAM OVERLAY
# =========================================================

def create_gradcam_overlay(original_image, cam):

    original = original_image.resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    )

    original_array = (
        np.array(original).astype(np.float32) / 255.0
    )

    heatmap = matplotlib.colormaps["jet"](cam)[:, :, :3]

    overlay = (
        0.55 * original_array +
        0.45 * heatmap
    )

    overlay = np.clip(overlay, 0, 1)

    return Image.fromarray(
        (overlay * 255).astype(np.uint8)
    )


# =========================================================
# 7. HEADER AND HERO
# =========================================================

render_html("""
<div class="topbar">

    <div class="brand">
        <div class="brand-mark">D</div>
        <div>
            DeepFake
            <span style="color:#65A7FF;">Detective</span>
        </div>
    </div>

    <div class="status-pill">
        AI ANALYSIS STUDIO
    </div>

</div>

<div class="hero">

    <div class="eyebrow">
        IMAGE AUTHENTICITY INTELLIGENCE
    </div>

    <h1>
        See beyond the
        <span class="gradient-text">synthetic.</span>
    </h1>

    <p>
        Analyse an image with deep learning.
        Detect potential manipulation and explore the
        visual regions influencing the model's prediction.
    </p>

</div>
""", unsafe_allow_html=True)


# =========================================================
# 8. IMAGE ANALYSIS WORKSPACE
# =========================================================

render_html("""
<div class="section-heading">
    Image analysis
</div>

<div class="section-sub">
    Upload an image to begin your authenticity assessment.
</div>
""", unsafe_allow_html=True)

left, right = st.columns(
    [1.05, 0.95],
    gap="large"
)


with left:

    render_html(
        '<div class="panel-label">01 / Upload image</div>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png", "webp"],
        help="Upload a clear image for analysis."
    )

    if uploaded_file is not None:

        try:
            image = Image.open(
                uploaded_file
            ).convert("RGB")

            st.image(
                image,
                caption="Image ready for analysis",
                use_container_width=True
            )

        except Exception:
            st.error("Unable to read this image.")
            image = None

    else:

        image = None

        render_html("""
        <div style="
            min-height:240px;
            display:flex;
            align-items:center;
            justify-content:center;
            text-align:center;
            color:#8395AE;
            background:#0D1726;
            border:1px dashed rgba(105,163,255,.3);
            border-radius:14px;
            padding:25px;">

            <div>
                <div style="
                    font-size:42px;
                    color:#66A8FF;
                    margin-bottom:12px;">
                    +
                </div>

                <div style="
                    font-weight:600;
                    color:#DCE7F7;">
                    Your image will appear here
                </div>

                <div style="
                    font-size:12px;
                    margin-top:8px;">
                    JPG, JPEG, PNG or WEBP
                </div>
            </div>

        </div>
        """, unsafe_allow_html=True)


with right:

    render_html(
        '<div class="panel-label">02 / Analysis settings</div>',
        unsafe_allow_html=True
    )

    render_html(f"""
    <div class="panel">

        <div style="
            font-size:15px;
            font-weight:700;
            color:#F2F6FC;">
            EfficientNet-B0
        </div>

        <div style="
            font-size:12px;
            color:#8FA0B8;
            margin-top:6px;">
            Deep learning image classification
        </div>

        <div style="
            display:flex;
            justify-content:space-between;
            margin-top:22px;
            padding-top:16px;
            border-top:1px solid rgba(148,163,184,.12);
            font-size:12px;">

            <span style="color:#8FA0B8;">
                Input resolution
            </span>

            <span style="
                color:#DCE7F7;
                font-weight:600;">
                224 × 224
            </span>

        </div>

        <div style="
            display:flex;
            justify-content:space-between;
            margin-top:14px;
            font-size:12px;">

            <span style="color:#8FA0B8;">
                Classification
            </span>

            <span style="
                color:#DCE7F7;
                font-weight:600;">
                Real / Fake
            </span>

        </div>

        <div style="
            display:flex;
            justify-content:space-between;
            margin-top:14px;
            font-size:12px;">

            <span style="color:#8FA0B8;">
                Device
            </span>

            <span style="
                color:#DCE7F7;
                font-weight:600;">
                {"CUDA GPU" if DEVICE.type == "cuda" else "CPU"}
            </span>

        </div>

    </div>
    """, unsafe_allow_html=True)

    render_html("""
    <div style="
        color:#91A0B7;
        font-size:12px;
        line-height:1.9;
        margin:18px 0;">

        The uploaded image is processed by the trained
        classification model. Grad-CAM provides a visual
        explanation of regions influencing its prediction.

    </div>
    """, unsafe_allow_html=True)

    analyse_button = st.button(
        "Analyse image",
        disabled=image is None,
        use_container_width=True
    )



# =========================================================
# 9. IMAGE ANALYSIS - FACE-AWARE INFERENCE
# =========================================================

if analyse_button and image is not None:

    try:

        # -------------------------------------------------
        # STEP 1: LOAD MODEL AND DETECT FACE
        # -------------------------------------------------

        with st.status(
            "Running image intelligence analysis...",
            expanded=True
        ) as status:

            st.write("Loading trained EfficientNet-B0 model...")

            model = load_model()

            st.write("Detecting and cropping the face...")

            inference_image = detect_and_crop_face(
                image,
                padding=0.20
            )

            if inference_image is None:

                status.update(
                    label="Face detection unsuccessful",
                    state="error",
                    expanded=False
                )

            else:

                st.write("Preparing face for model inference...")

                input_tensor = (
                    transform(inference_image)
                    .unsqueeze(0)
                    .to(DEVICE)
                )

                st.write("Extracting deep visual features...")

                with torch.no_grad():

                    logits = model(input_tensor)

                    probabilities = torch.softmax(
                        logits,
                        dim=1
                    )[0]

                predicted_class = int(
                    torch.argmax(probabilities).item()
                )

                confidence = float(
                    probabilities[predicted_class].item()
                )

                real_probability = float(
                    probabilities[0].item()
                )

                fake_probability = float(
                    probabilities[1].item()
                )

                st.write("Generating Grad-CAM visual explanation...")

                cam = generate_gradcam(
                    model,
                    input_tensor,
                    predicted_class
                )

                # Grad-CAM must use the same cropped face
                # that was supplied to EfficientNet.
                overlay = create_gradcam_overlay(
                    inference_image,
                    cam
                )

                status.update(
                    label="Image analysis completed",
                    state="complete",
                    expanded=False
                )

        # -------------------------------------------------
        # STEP 2: HANDLE FACE DETECTION FAILURE
        # -------------------------------------------------

        if inference_image is None:

            st.error(
                "No face was detected in the uploaded image. "
                "Please try a clear image with a visible face."
            )

        else:

            # -------------------------------------------------
            # STEP 3: CLASSIFICATION RESULTS
            # -------------------------------------------------

            st.markdown("---")

            render_html("""
            <div class="section-heading">
                Analysis results
            </div>

            <div class="section-sub">
                Classification output and visual explanation.
            </div>
            """)

            result_class = (
                "Real" if predicted_class == 0 else "Fake"
            )

            result_style = (
                "result-real"
                if predicted_class == 0
                else "result-fake"
            )

            text_style = (
                "real-text"
                if predicted_class == 0
                else "fake-text"
            )

            result_col, confidence_col = st.columns(
                [1, 1],
                gap="large"
            )

            with result_col:

                render_html(f"""
                <div class="result-card {result_style}">

                    <div class="result-label">
                        Predicted classification
                    </div>

                    <div class="result-value {text_style}">
                        {result_class}
                    </div>

                    <div style="
                        font-size:13px;
                        color:#9AAAC1;">
                        Model's predicted image category
                    </div>

                </div>
                """)

            with confidence_col:

                render_html(f"""
                <div class="result-card">

                    <div class="result-label">
                        Model confidence
                    </div>

                    <div class="result-value">
                        {confidence * 100:.2f}%
                    </div>

                    <div style="
                        font-size:13px;
                        color:#9AAAC1;">
                        Softmax score for the predicted class
                    </div>

                </div>
                """)

            # -------------------------------------------------
            # STEP 4: CLASS SCORES
            # -------------------------------------------------

            metric1, metric2 = st.columns(2)

            with metric1:

                render_html(f"""
                <div class="metric-box">

                    <div class="metric-name">
                        Real class score
                    </div>

                    <div class="metric-value">
                        {real_probability * 100:.2f}%
                    </div>

                </div>
                """)

            with metric2:

                render_html(f"""
                <div class="metric-box">

                    <div class="metric-name">
                        Fake class score
                    </div>

                    <div class="metric-value">
                        {fake_probability * 100:.2f}%
                    </div>

                </div>
                """)

            # -------------------------------------------------
            # STEP 5: ANIMATED SCORE BARS
            # -------------------------------------------------

            render_html(f"""
            <div style="margin-top:27px;">

                <div style="
                    display:flex;
                    justify-content:space-between;
                    color:#A6B6CB;
                    font-size:12px;">

                    <span>REAL CLASS SCORE</span>

                    <strong>
                        {real_probability * 100:.2f}%
                    </strong>

                </div>

                <div class="score-track">
                    <div class="score-fill"
                         style="
                            width:{real_probability * 100}%;
                            background:linear-gradient(
                                90deg,#278FCE,#55D6E8
                            );">
                    </div>
                </div>

                <div style="
                    display:flex;
                    justify-content:space-between;
                    color:#A6B6CB;
                    font-size:12px;
                    margin-top:19px;">

                    <span>FAKE CLASS SCORE</span>

                    <strong>
                        {fake_probability * 100:.2f}%
                    </strong>

                </div>

                <div class="score-track">
                    <div class="score-fill"
                         style="
                            width:{fake_probability * 100}%;
                            background:linear-gradient(
                                90deg,#E36B83,#FF9B85
                            );">
                    </div>
                </div>

            </div>
            """)

            # -------------------------------------------------
            # STEP 6: FACE CROP AND GRAD-CAM
            # -------------------------------------------------

            st.write("")

            render_html("""
            <div class="section-heading">
                Visual explanation
            </div>

            <div class="section-sub">
                The face crop supplied to the model and its
                Grad-CAM activation visualisation.
            </div>
            """)

            original_col, heatmap_col = st.columns(
                2,
                gap="large"
            )

            with original_col:

                render_html("""
                <div class="panel-label">
                    01 / Detected face crop
                </div>
                """)

                st.image(
                    inference_image,
                    caption="Face used for model inference",
                    use_container_width=True
                )

            with heatmap_col:

                render_html("""
                <div class="panel-label">
                    02 / Grad-CAM overlay
                </div>
                """)

                st.image(
                    overlay,
                    caption="Model activation visualisation",
                    use_container_width=True
                )

            # -------------------------------------------------
            # STEP 7: ORIGINAL UPLOADED IMAGE
            # -------------------------------------------------

            render_html("""
            <div class="section-heading">
                Original uploaded image
            </div>

            <div class="section-sub">
                The complete image provided for analysis.
            </div>
            """)

            st.image(
                image,
                use_container_width=True
            )

            # -------------------------------------------------
            # STEP 8: GRAD-CAM LEGEND
            # -------------------------------------------------

            render_html("""
            <div style="
                margin-top:22px;
                background:#101B2B;
                border:1px solid rgba(148,163,184,.13);
                border-radius:13px;
                padding:18px;">

                <div style="
                    color:#DCE7F7;
                    font-size:12px;
                    font-weight:700;
                    margin-bottom:13px;">
                    Grad-CAM intensity legend
                </div>

                <div style="
                    height:9px;
                    border-radius:20px;
                    background:linear-gradient(
                        90deg,
                        #1529B8,
                        #00B8E8,
                        #39D353,
                        #FFE600,
                        #FF3B18
                    );">
                </div>

                <div style="
                    display:flex;
                    justify-content:space-between;
                    color:#8FA0B8;
                    font-size:11px;
                    margin-top:8px;">

                    <span>Lower activation</span>
                    <span>Higher activation</span>

                </div>

            </div>
            """)

            # -------------------------------------------------
            # STEP 9: DISCLAIMER
            # -------------------------------------------------

            render_html("""
            <div style="
                background:#101B2B;
                border:1px solid rgba(148,163,184,.13);
                border-radius:13px;
                padding:18px;
                margin-top:22px;
                color:#91A0B7;
                font-size:12px;
                line-height:1.9;">

                <strong style="color:#DCE7F7;">
                    Important information
                </strong>

                <br>

                This result represents a machine-learning
                prediction, not definitive proof that an image
                is authentic or manipulated. Softmax scores
                are not calibrated probabilities of authenticity.
                Grad-CAM indicates influential image regions
                and does not identify confirmed manipulation
                locations.

            </div>
            """)

    except Exception as error:

        st.error(
            f"Analysis failed: {error}"
        )

        st.exception(error)

        # =================================================
        # 10. RESULTS
        # =================================================

        st.markdown("---")

        render_html("""
        <div class="section-heading">
            Analysis results
        </div>

        <div class="section-sub">
            Classification output and visual explanation.
        </div>
        """, unsafe_allow_html=True)

        result_class = (
            "Real" if predicted_class == 0 else "Fake"
        )

        result_style = (
            "result-real"
            if predicted_class == 0
            else "result-fake"
        )

        text_style = (
            "real-text"
            if predicted_class == 0
            else "fake-text"
        )

        result_col, confidence_col = st.columns(
            [1, 1],
            gap="large"
        )

        with result_col:

            render_html(f"""
            <div class="result-card {result_style}">

                <div class="result-label">
                    Predicted classification
                </div>

                <div class="result-value {text_style}">
                    {result_class}
                </div>

                <div style="
                    font-size:13px;
                    color:#9AAAC1;">
                    Model's predicted image category
                </div>

            </div>
            """, unsafe_allow_html=True)

        with confidence_col:

            render_html(f"""
            <div class="result-card">

                <div class="result-label">
                    Model confidence
                </div>

                <div class="result-value">
                    {confidence * 100:.2f}%
                </div>

                <div style="
                    font-size:13px;
                    color:#9AAAC1;">
                    Softmax score for the predicted class
                </div>

            </div>
            """, unsafe_allow_html=True)


        # =================================================
        # 11. CLASS SCORES
        # =================================================

        metric1, metric2 = st.columns(2)

        with metric1:

            render_html(f"""
            <div class="metric-box">

                <div class="metric-name">
                    Real class score
                </div>

                <div class="metric-value">
                    {real_probability * 100:.2f}%
                </div>

            </div>
            """, unsafe_allow_html=True)

        with metric2:

            render_html(f"""
            <div class="metric-box">

                <div class="metric-name">
                    Fake class score
                </div>

                <div class="metric-value">
                    {fake_probability * 100:.2f}%
                </div>

            </div>
            """, unsafe_allow_html=True)


        # =================================================
        # 12. ANIMATED SCORE BARS
        # =================================================

        render_html(f"""
        <div style="margin-top:27px;">

            <div style="
                display:flex;
                justify-content:space-between;
                color:#A6B6CB;
                font-size:12px;">

                <span>REAL CLASS SCORE</span>

                <strong>
                    {real_probability * 100:.2f}%
                </strong>

            </div>

            <div class="score-track">
                <div class="score-fill"
                     style="
                        width:{real_probability * 100}%;
                        background:linear-gradient(
                            90deg,#278FCE,#55D6E8
                        );">
                </div>
            </div>

            <div style="
                display:flex;
                justify-content:space-between;
                color:#A6B6CB;
                font-size:12px;
                margin-top:19px;">

                <span>FAKE CLASS SCORE</span>

                <strong>
                    {fake_probability * 100:.2f}%
                </strong>

            </div>

            <div class="score-track">
                <div class="score-fill"
                     style="
                        width:{fake_probability * 100}%;
                        background:linear-gradient(
                            90deg,#E36B83,#FF9B85
                        );">
                </div>
            </div>

        </div>
        """, unsafe_allow_html=True)


        # =================================================
        # 13. GRAD-CAM VISUALIZATION
        # =================================================

        st.write("")

        render_html("""
        <div class="section-heading">
            Visual explanation
        </div>

        <div class="section-sub">
            Explore the image regions that influenced
            the model's classification.
        </div>
        """, unsafe_allow_html=True)

        original_col, heatmap_col = st.columns(
            2,
            gap="large"
        )

        with original_col:

            render_html(
                '<div class="panel-label">01 / Original image</div>',
                unsafe_allow_html=True
            )

            st.image(
                image,
                use_container_width=True
            )

        with heatmap_col:

            render_html(
                '<div class="panel-label">02 / Grad-CAM overlay</div>',
                unsafe_allow_html=True
            )

            render_html(
                '<div class="heatmap-frame"><div class="heatmap-inner">',
                unsafe_allow_html=True
            )

            st.image(
                overlay,
                use_container_width=True
            )

            render_html(
                '</div></div>',
                unsafe_allow_html=True
            )


        # =================================================
        # 14. HEATMAP INTENSITY LEGEND
        # =================================================

        render_html("""
        <div style="
            margin-top:22px;
            background:#101B2B;
            border:1px solid rgba(148,163,184,.13);
            border-radius:13px;
            padding:18px;">

            <div style="
                color:#DCE7F7;
                font-size:12px;
                font-weight:700;
                margin-bottom:13px;">
                Grad-CAM intensity legend
            </div>

            <div style="
                height:9px;
                border-radius:20px;
                background:linear-gradient(
                    90deg,
                    #1529B8,
                    #00B8E8,
                    #39D353,
                    #FFE600,
                    #FF3B18
                );">
            </div>

            <div style="
                display:flex;
                justify-content:space-between;
                color:#8FA0B8;
                font-size:11px;
                margin-top:8px;">

                <span>Lower activation</span>
                <span>Higher activation</span>

            </div>

        </div>
        """, unsafe_allow_html=True)


        # =================================================
        # 15. DISCLAIMER
        # =================================================

        render_html("""
        <div style="
            background:#101B2B;
            border:1px solid rgba(148,163,184,.13);
            border-radius:13px;
            padding:18px;
            margin-top:22px;
            color:#91A0B7;
            font-size:12px;
            line-height:1.9;">

            <strong style="color:#DCE7F7;">
                Important information
            </strong>
            <br>

            This result represents a machine-learning prediction,
            not definitive proof that an image is authentic
            or manipulated. Softmax scores are not calibrated
            probabilities of authenticity. Grad-CAM indicates
            influential image regions and does not identify
            confirmed manipulation locations.

        </div>
        """, unsafe_allow_html=True)


    except Exception as error:

        st.error(
            f"Analysis failed: {error}"
        )

        st.info(
            "Check that your model checkpoint exists and "
            "matches the EfficientNet-B0 architecture."
        )


# =========================================================
# 16. FOOTER
# =========================================================

render_html("""
<div class="footer">

    DEEPFAKE DETECTIVE
    &nbsp; · &nbsp;
    AI-POWERED IMAGE AUTHENTICITY ANALYSIS

    <br><br>

    Designed for research and educational use.

</div>
""", unsafe_allow_html=True)
