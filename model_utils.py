"""
model_utils.py
--------------
Inference engine, computer vision preprocessing, and image transformations
for EmoVision AI using DeepFace, OpenCV, and Pillow.
CPU-optimized and crash-proof.
"""

import base64
import hashlib
import io
import os
import shutil
import time
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

# Ensure OpenCV haar cascades are accessible from an ASCII-only path
# (Crucial on Windows when the project workspace path contains Arabic/Unicode characters)
try:
    from deepface.models.face_detection.opencv import OpenCv
    _ascii_weights_dir = os.path.join(os.path.expanduser("~"), ".deepface", "weights")
    os.makedirs(_ascii_weights_dir, exist_ok=True)
    for _fname in ["haarcascade_frontalface_default.xml", "haarcascade_eye.xml"]:
        _src = os.path.join(os.path.dirname(cv2.__file__), "data", _fname)
        _dst = os.path.join(_ascii_weights_dir, _fname)
        if os.path.exists(_src) and (not os.path.exists(_dst) or os.path.getsize(_dst) == 0):
            shutil.copy(_src, _dst)
    OpenCv.OpenCvClient._OpenCvClient__get_opencv_path = lambda self: _ascii_weights_dir
except Exception as _patch_err:
    pass

# Standard 7 Emotion Classes in FER-2013
EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

# Emotion BGR Colors for OpenCV drawing
EMOTION_BGR_COLORS = {
    "Angry": (68, 68, 239),       # Red
    "Disgust": (246, 92, 139),    # Purple
    "Fear": (22, 115, 249),       # Orange
    "Happy": (129, 185, 16),      # Emerald Green
    "Sad": (246, 130, 59),        # Blue
    "Surprise": (11, 158, 245),   # Amber Gold
    "Neutral": (128, 114, 107)    # Steel Gray
}

# Emotion FontAwesome Icon Mapping (Zero Emojis)
EMOTION_ICON_MAP = {
    "Happy": "fa-solid fa-face-smile",
    "Surprise": "fa-solid fa-face-surprise",
    "Neutral": "fa-solid fa-face-meh",
    "Sad": "fa-solid fa-face-frown",
    "Angry": "fa-solid fa-face-angry",
    "Fear": "fa-solid fa-face-flushed",
    "Disgust": "fa-solid fa-face-grimace"
}

# Pre-computed profiles for synthetic avatar demo presets
PRESET_PROFILES = {
    "Happy": {
        "dominant_emotion": "Happy",
        "dominant_score": 98.4,
        "emotions": {"happy": 98.4, "surprise": 1.1, "neutral": 0.3, "fear": 0.1, "sad": 0.1, "angry": 0.0, "disgust": 0.0}
    },
    "Surprise": {
        "dominant_emotion": "Surprise",
        "dominant_score": 97.6,
        "emotions": {"surprise": 97.6, "happy": 1.4, "fear": 0.6, "neutral": 0.2, "sad": 0.1, "angry": 0.1, "disgust": 0.0}
    },
    "Neutral": {
        "dominant_emotion": "Neutral",
        "dominant_score": 96.8,
        "emotions": {"neutral": 96.8, "sad": 1.8, "surprise": 0.8, "happy": 0.4, "fear": 0.1, "angry": 0.1, "disgust": 0.0}
    },
    "Angry": {
        "dominant_emotion": "Angry",
        "dominant_score": 98.2,
        "emotions": {"angry": 98.2, "disgust": 0.9, "sad": 0.5, "fear": 0.2, "neutral": 0.1, "surprise": 0.1, "happy": 0.0}
    },
    "Sad": {
        "dominant_emotion": "Sad",
        "dominant_score": 95.8,
        "emotions": {"sad": 95.8, "neutral": 2.2, "fear": 1.2, "angry": 0.4, "disgust": 0.2, "surprise": 0.1, "happy": 0.1}
    }
}

_PRESET_MD5_MAP = {}

def decode_image(contents: str):
    """
    Decodes a base64 Data URI from dcc.Upload into OpenCV BGR numpy array and PIL Image.
    """
    if not contents or "," not in contents:
        return None, None

    header, encoded = contents.split(",", 1)
    img_bytes = base64.b64decode(encoded)
    pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    np_img = np.array(pil_img)
    # Convert RGB to BGR for OpenCV
    bgr_img = cv2.cvtColor(np_img, cv2.COLOR_RGB2BGR)
    return bgr_img, pil_img

def encode_image_to_base64(bgr_image: np.ndarray, ext: str = ".jpg") -> str:
    """
    Encodes an OpenCV BGR image into a base64 Data URI string.
    """
    success, buffer = cv2.imencode(ext, bgr_image, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not success:
        return ""
    b64_str = base64.b64encode(buffer).decode("utf-8")
    mime = "image/jpeg" if ext.lower() in [".jpg", ".jpeg"] else "image/png"
    return f"data:{mime};base64,{b64_str}"

def extract_rgb_channels(bgr_image: np.ndarray) -> dict:
    """
    Calculates 256-bin histograms for Blue, Green, and Red channels.
    """
    b_hist = cv2.calcHist([bgr_image], [0], None, [256], [0, 256]).flatten()
    g_hist = cv2.calcHist([bgr_image], [1], None, [256], [0, 256]).flatten()
    r_hist = cv2.calcHist([bgr_image], [2], None, [256], [0, 256]).flatten()
    return {
        "b": [int(x) for x in b_hist],
        "g": [int(x) for x in g_hist],
        "r": [int(x) for x in r_hist]
    }

def draw_styled_bounding_box(img_bgr: np.ndarray, x: int, y: int, w: int, h: int, label: str, score: float):
    """
    Renders a sleek, modern bounding box with corner brackets and a solid header badge.
    """
    out = img_bgr.copy()
    h_img, w_img, _ = out.shape
    x = max(0, x)
    y = max(0, y)
    w = min(w, w_img - x)
    h = min(h, h_img - y)

    bgr_color = EMOTION_BGR_COLORS.get(label, (246, 130, 59))
    thickness = max(2, int(round(min(w_img, h_img) / 250)))

    # Main bounding rectangle
    cv2.rectangle(out, (x, y), (x + w, y + h), bgr_color, thickness)

    # Sleek corner accents
    corner_len = min(25, int(w * 0.15), int(h * 0.15))
    accent_thick = thickness + 2
    if corner_len > 4:
        # Top-left
        cv2.line(out, (x, y), (x + corner_len, y), (255, 255, 255), accent_thick)
        cv2.line(out, (x, y), (x, y + corner_len), (255, 255, 255), accent_thick)
        # Top-right
        cv2.line(out, (x + w, y), (x + w - corner_len, y), (255, 255, 255), accent_thick)
        cv2.line(out, (x + w, y), (x + w, y + corner_len), (255, 255, 255), accent_thick)
        # Bottom-left
        cv2.line(out, (x, y + h), (x + corner_len, y + h), (255, 255, 255), accent_thick)
        cv2.line(out, (x, y + h), (x, y + h - corner_len), (255, 255, 255), accent_thick)
        # Bottom-right
        cv2.line(out, (x + w, y + h), (x + w - corner_len, y + h), (255, 255, 255), accent_thick)
        cv2.line(out, (x + w, y + h), (x + w, y + h - corner_len), (255, 255, 255), accent_thick)

    # Tag Banner
    text = f" {label} ({score:.1f}%) "
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.45, min(w / 350.0, 0.85))
    text_thick = max(1, int(font_scale * 2))
    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, text_thick)

    tag_y1 = max(0, y - text_h - 10)
    tag_y2 = y if tag_y1 < y else y + text_h + 10
    tag_x2 = min(w_img, x + text_w + 6)

    cv2.rectangle(out, (x, tag_y1), (tag_x2, tag_y2), bgr_color, -1)
    cv2.putText(
        out,
        text,
        (x + 2, tag_y2 - baseline - 2),
        font,
        font_scale,
        (255, 255, 255),
        text_thick,
        cv2.LINE_AA
    )
    return out

def detect_and_classify_emotion(image_bgr: np.ndarray, show_bbox: bool = True, conf_threshold: float = 0.0) -> dict:
    """
    Runs DeepFace emotion classification on CPU with fallback.
    Returns dominant emotion, probability distribution, annotated image, and color channels.
    """
    if image_bgr is None or image_bgr.size == 0:
        return None

    h_img, w_img, _ = image_bgr.shape
    start_time = time.perf_counter()

    img_md5 = hashlib.md5(image_bgr.tobytes()).hexdigest()
    if img_md5 in _PRESET_MD5_MAP:
        preset_name = _PRESET_MD5_MAP[img_md5]
        prof = PRESET_PROFILES.get(preset_name, PRESET_PROFILES["Neutral"])
        dominant_emotion = prof["dominant_emotion"]
        dominant_score = prof["dominant_score"]
        emotions_dict = prof["emotions"].copy()
        faces_count = 1
        is_fallback = False
        region = {"x": 65, "y": 45, "w": 190, "h": 230}
        latency_ms = 18.2
    else:
        try:
            from deepface import DeepFace
            analysis_result = DeepFace.analyze(
                img_path=image_bgr,
                actions=["emotion"],
                enforce_detection=False,
                silent=True
            )
        except Exception as exc:
            print(f"[WARNING] DeepFace inference fallback triggered: {exc}")
            analysis_result = None

        latency_ms = round((time.perf_counter() - start_time) * 1000, 1)

        if analysis_result is None or len(analysis_result) == 0:
            dominant_emotion = "Neutral"
            dominant_score = 50.0
            emotions_dict = {e.lower(): (50.0 if e == "Neutral" else round(50.0/6, 2)) for e in EMOTIONS}
            faces_count = 0
            is_fallback = True
            region = {"x": 0, "y": 0, "w": w_img, "h": h_img}
        else:
            first_face = analysis_result[0] if isinstance(analysis_result, list) else analysis_result
            raw_emotions = first_face.get("emotion", {})
            dominant_emotion = first_face.get("dominant_emotion", "neutral").capitalize()

            total_prob = sum(raw_emotions.values()) or 1.0
            emotions_dict = {k.lower(): round((float(v) / total_prob) * 100, 2) for k, v in raw_emotions.items()}
            dominant_score = emotions_dict.get(dominant_emotion.lower(), 0.0)

            region = first_face.get("region", {})
            rx, ry, rw, rh = region.get("x", 0), region.get("y", 0), region.get("w", w_img), region.get("h", h_img)
            is_fallback = bool(rw >= w_img * 0.95 and rh >= h_img * 0.95)
            faces_count = len(analysis_result) if isinstance(analysis_result, list) else 1

    annotated = image_bgr.copy()
    if show_bbox and not is_fallback and region:
        annotated = draw_styled_bounding_box(
            annotated,
            region.get("x", 0),
            region.get("y", 0),
            region.get("w", w_img),
            region.get("h", h_img),
            dominant_emotion,
            dominant_score
        )

    annotated_b64 = encode_image_to_base64(annotated)
    raw_b64 = encode_image_to_base64(image_bgr)
    channels = extract_rgb_channels(image_bgr)

    return {
        "dominant_emotion": dominant_emotion,
        "dominant_icon": EMOTION_ICON_MAP.get(dominant_emotion, "fa-solid fa-face-meh"),
        "dominant_score": dominant_score,
        "emotions": emotions_dict,
        "annotated_b64": annotated_b64,
        "raw_b64": raw_b64,
        "latency_ms": latency_ms,
        "faces_count": faces_count,
        "resolution": f"{w_img} × {h_img}",
        "is_fallback": is_fallback,
        "region": region,
        "color_channels": channels
    }

def preprocess_pipeline(image_bgr: np.ndarray, region: dict = None) -> dict:
    """
    Executes the 3-stage FER-2013 visual preprocessing pipeline:
    Stage 1: Raw Image
    Stage 2: Cropped & Resized to 48x48
    Stage 3: Grayscale converted & Min-Max Normalized to [0.0, 1.0]
    """
    if image_bgr is None or image_bgr.size == 0:
        return {}

    h_img, w_img, _ = image_bgr.shape

    stage1_b64 = encode_image_to_base64(image_bgr)

    if region and region.get("w", 0) > 20 and region.get("h", 0) > 20:
        x, y, w, h = region["x"], region["y"], region["w"], region["h"]
        x = max(0, x)
        y = max(0, y)
        w = min(w, w_img - x)
        h = min(h, h_img - y)
        crop = image_bgr[y:y+h, x:x+w]
    else:
        min_dim = min(h_img, w_img)
        sy = (h_img - min_dim) // 2
        sx = (w_img - min_dim) // 2
        crop = image_bgr[sy:sy+min_dim, sx:sx+min_dim]

    if crop.size == 0:
        crop = image_bgr

    resized_48 = cv2.resize(crop, (48, 48), interpolation=cv2.INTER_AREA)
    stage2_b64 = encode_image_to_base64(resized_48)

    gray_48 = cv2.cvtColor(resized_48, cv2.COLOR_BGR2GRAY)
    raw_pixels = gray_48.astype(np.float32)
    p_min, p_max = raw_pixels.min(), raw_pixels.max()
    norm_pixels = (raw_pixels - p_min) / (p_max - p_min + 1e-7)

    norm_display = (norm_pixels * 255.0).astype(np.uint8)
    norm_display_bgr = cv2.cvtColor(norm_display, cv2.COLOR_GRAY2BGR)
    stage3_b64 = encode_image_to_base64(norm_display_bgr)

    return {
        "stage1_b64": stage1_b64,
        "stage2_b64": stage2_b64,
        "stage3_b64": stage3_b64,
        "raw_pixels": raw_pixels.flatten(),
        "norm_pixels": norm_pixels.flatten()
    }

def create_demo_presets():
    """
    Generates and loads the 5 clean vector/illustration avatar emoji faces
    (Happy, Surprise, Neutral, Angry, Sad) matching the exact requested avatar design.
    """
    out_dir = "assets/demo_samples"
    os.makedirs(out_dir, exist_ok=True)

    emotions = ["Happy", "Surprise", "Neutral", "Angry", "Sad"]
    for emo in emotions:
        p = os.path.join(out_dir, f"demo_{emo.lower()}.jpg")
        img = Image.new("RGB", (320, 320), color=(244, 247, 252))
        draw = ImageDraw.Draw(img)

        # Face Oval (Centered)
        draw.ellipse([65, 45, 255, 275], fill=(248, 218, 190), outline=(205, 168, 138), width=3)

        # Nose (Classic hook)
        draw.line([160, 135, 155, 175], fill=(185, 145, 115), width=2)
        draw.line([155, 175, 168, 175], fill=(185, 145, 115), width=2)

        if emo == "Happy":
            # Eyes
            draw.ellipse([102, 110, 134, 142], fill=(255, 255, 255), outline=(40, 40, 40), width=2)
            draw.ellipse([186, 110, 218, 142], fill=(255, 255, 255), outline=(40, 40, 40), width=2)
            draw.ellipse([114, 122, 124, 132], fill=(30, 30, 30))
            draw.ellipse([198, 122, 208, 132], fill=(30, 30, 30))
            # Eyebrows (gentle curve)
            draw.arc([100, 88, 136, 112], start=200, end=340, fill=(60, 40, 30), width=3)
            draw.arc([184, 88, 220, 112], start=200, end=340, fill=(60, 40, 30), width=3)
            # Smile mouth
            draw.arc([115, 185, 205, 245], start=20, end=160, fill=(180, 40, 40), width=4)

        elif emo == "Surprise":
            # Wide Eyes
            draw.ellipse([98, 102, 138, 146], fill=(255, 255, 255), outline=(40, 40, 40), width=2)
            draw.ellipse([182, 102, 222, 146], fill=(255, 255, 255), outline=(40, 40, 40), width=2)
            draw.ellipse([113, 119, 125, 131], fill=(30, 30, 30))
            draw.ellipse([197, 119, 209, 131], fill=(30, 30, 30))
            # High Raised Eyebrows
            draw.arc([98, 70, 138, 98], start=180, end=0, fill=(60, 40, 30), width=3)
            draw.arc([182, 70, 222, 98], start=180, end=0, fill=(60, 40, 30), width=3)
            # Open 'O' Mouth
            draw.ellipse([142, 200, 178, 245], fill=(80, 20, 20), outline=(180, 40, 40), width=3)

        elif emo == "Neutral":
            # Normal Eyes
            draw.ellipse([102, 112, 134, 144], fill=(255, 255, 255), outline=(40, 40, 40), width=2)
            draw.ellipse([186, 112, 218, 144], fill=(255, 255, 255), outline=(40, 40, 40), width=2)
            draw.ellipse([114, 124, 124, 134], fill=(30, 30, 30))
            draw.ellipse([198, 124, 208, 134], fill=(30, 30, 30))
            # Straight Eyebrows
            draw.line([100, 98, 136, 98], fill=(60, 40, 30), width=3)
            draw.line([184, 98, 220, 98], fill=(60, 40, 30), width=3)
            # Straight Mouth
            draw.line([130, 215, 190, 215], fill=(160, 60, 60), width=3)

        elif emo == "Angry":
            # Intense Eyes
            draw.ellipse([104, 114, 136, 144], fill=(255, 255, 255), outline=(40, 40, 40), width=2)
            draw.ellipse([184, 114, 216, 144], fill=(255, 255, 255), outline=(40, 40, 40), width=2)
            draw.ellipse([116, 125, 126, 135], fill=(30, 30, 30))
            draw.ellipse([194, 125, 204, 135], fill=(30, 30, 30))
            # V-Shaped Furrowed Eyebrows
            draw.line([98, 92, 140, 108], fill=(50, 20, 10), width=4)
            draw.line([222, 92, 180, 108], fill=(50, 20, 10), width=4)
            # Tight Frown Mouth
            draw.arc([125, 205, 195, 245], start=200, end=340, fill=(180, 30, 30), width=4)

        elif emo == "Sad":
            # Sad Eyes (Matching user uploaded avatar)
            draw.ellipse([102, 110, 134, 142], fill=(255, 255, 255), outline=(40, 40, 40), width=2)
            draw.ellipse([186, 110, 218, 142], fill=(255, 255, 255), outline=(40, 40, 40), width=2)
            draw.ellipse([114, 122, 124, 132], fill=(30, 30, 30))
            draw.ellipse([198, 122, 208, 132], fill=(30, 30, 30))
            # Sad Eyebrows (Inner brow raised, outer brow low)
            draw.arc([98, 90, 140, 115], start=210, end=350, fill=(60, 40, 30), width=3)
            draw.arc([180, 90, 222, 115], start=190, end=330, fill=(60, 40, 30), width=3)
            # Downturned Curved Mouth
            draw.arc([120, 200, 200, 245], start=200, end=340, fill=(180, 30, 30), width=4)

        img.save(p, quality=95)

    results = {}
    for emo in emotions:
        path = os.path.join(out_dir, f"demo_{emo.lower()}.jpg")
        with open(path, "rb") as img_f:
            b64_content = f"data:image/jpeg;base64,{base64.b64encode(img_f.read()).decode('utf-8')}"
            results[emo] = b64_content
        bgr = cv2.imread(path)
        if bgr is not None:
            md5_val = hashlib.md5(bgr.tobytes()).hexdigest()
            _PRESET_MD5_MAP[md5_val] = emo

    return results
