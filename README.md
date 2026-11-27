# 🧠 EmoVision AI — Facial Emotion Classification & Visual Analytics Platform

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Plotly](https://img.shields.io/badge/Plotly-Dash%202.16%2B-3F4F75?logo=plotly&logoColor=white)](https://plotly.com/dash/)
[![DeepFace](https://img.shields.io/badge/DeepFace-VGG--Face%20%2F%20FER--2013-orange)](https://github.com/serengil/deepface)
[![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An enterprise-grade, interactive **Facial Emotion Recognition & Visual Analytics Dashboard** engineered with **Python, Plotly (`express` and `graph_objects`), Dash, DeepFace, and OpenCV**.

The platform is designed to run seamlessly on a standard **laptop CPU with zero model training required**, delivering real-time neural inference, computer vision diagnostics, and comprehensive machine learning evaluation across the 7 standard facial emotion classes: `Angry`, `Disgust`, `Fear`, `Happy`, `Sad`, `Surprise`, and `Neutral`.

---

## 📸 Platform Overview

### Key Highlights
- **Real-Time Dual Inference**: Live camera snapshot acquisition and drag-and-drop file upload (`.jpg`, `.jpeg`, `.png`) with sub-100ms inference latency on CPU.
- **Strict Visual Standards**: Built strictly using **Plotly** (interactive polar scatter, heatmaps, boxplots, 3D PCA projections) and **Dash** — zero static plots, zero clutter, and pure dark-mode enterprise theme (`#090D16` Obsidian & `#0F172A` Slate).
- **Crash-Proof & Out-of-the-Box Ready**: Automatic fallback detection with graceful handling, built-in vector emoji presets, and auto-bootstrapping evaluation data (`data/eval_results.json`).

---

## 🏛️ Interactive Architecture (3 Core Tabs)

### Tab 1: Live Emotion Classifier (Real-Time Inference)
- **Image Acquisition Panel**:
  - **Live Webcam Modal**: Real-time camera feed streaming with instant canvas snapshot capture.
  - **Drag-and-Drop Upload**: Fast base64 image decoding for user-provided portraits.
  - **Quick Demo Presets**: Zero-setup vector avatar presets (`Happy`, `Surprise`, `Neutral`, `Angry`, `Sad`) for instant demonstration.
  - **Confidence Threshold Slider**: Dynamic filter (0% to 100%) highlighting emotions exceeding certainty thresholds.
  - **Bounding Box Toggle**: Custom OpenCV corner-bracket annotations and emotion confidence badges.
- **KPI Summary Row**: Real-time display of **Dominant Emotion**, **Top Confidence Score (%)**, **Inference Latency (ms)**, and **Face Resolution**.
- **Visual Analytics Suite**:
  - **Probability Distribution Bar Chart**: Horizontal bar chart sorted by certainty with exact value labels.
  - **Emotional Fingerprint Radar Chart**: Interactive `go.Scatterpolar` mapping overlapping emotional states (e.g., Happy vs. Surprise).
  - **RGB Color Channel Histogram**: 256-bin density distributions for Blue, Green, and Red channels to diagnose lighting and exposure.

---

### Tab 2: Dataset Explorer & Image Preprocessing Pipeline (FER-2013)
- **Dataset Class Imbalance Distribution**: Bar chart illustrating class representation across the 7 FER-2013 categories with a **Linear / Logarithmic Scale** toggle.
- **Interactive 3-Stage Preprocessing Lab**:
  - **Stage 1**: Raw RGB Input Image.
  - **Stage 2**: Face Crop & Resized to 48 × 48 pixels.
  - **Stage 3**: Grayscale Conversion & Min-Max Normalization to `[0.0, 1.0]`.
- **Side-by-Side Pixel Intensity Histogram**: Direct comparison between raw pixel intensities (`0–255`) and normalized tensor values (`0.0–1.0`).
- **Brightness & Contrast Spread Boxplots**: Statistical dispersion (Min, Q1, Median, Q3, Max, Outliers) of luminance across emotion categories.

---

### Tab 3: Model Performance & Evaluation Analytics
- **Global Evaluation Metrics**: High-level KPI cards for **Overall Accuracy (70.5%)**, **Macro F1-Score (0.661)**, **Weighted Precision (0.706)**, and **Weighted Recall (0.705)**.
- **Annotated Confusion Matrix Heatmap**: Interactive heatmap of Actual vs. Predicted labels with cell value overlays (`text_auto=True`) and a toggle between **Raw Counts** and **Normalized Percentages (%)**.
- **Per-Class Performance Grouped Bar Chart**: Precision, Recall, and F1 comparisons with an interactive multi-select emotion filter.
- **Prediction Confidence Dispersion Boxplot**: Uncertainty analysis comparing confidence distributions for Correct vs. Misclassified predictions.
- **Feature Space Embedding (3D PCA Projection)**: Rotatable 3D scatter plot visualizing high-dimensional emotion clustering and separation in reduced embedding space.

---

## 📁 Repository Structure

```text
emovision-ai-analytics/
├── app.py                     # Main Dash application: layouts, tabs, and reactive callbacks
├── model_utils.py             # DeepFace inference, OpenCV bounding boxes, and preprocessing pipeline
├── charts.py                  # Modular Plotly dark-themed figure builders
├── prepare_eval.py            # Evaluation benchmark generator & FER-2013 evaluation script
├── test_app.py                # Automated integration test suite (4/4 test suites)
├── assets/
│   ├── style.css              # Obsidian & Slate analytics theme CSS (glassmorphic cards, custom scrollbars)
│   ├── webcam.js              # Client-side JavaScript for webcam canvas streaming and capture
│   └── demo_samples/          # Vector avatar presets for zero-setup demonstration
├── data/
│   └── eval_results.json      # Pre-computed evaluation metrics, confusion matrix, and 3D PCA vectors
├── requirements.txt           # Pinned production dependencies
├── .gitignore                 # Standard Python/IDE ignore rules
└── README.md                  # Project documentation
```

---

## ⚡ Quick Start & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/KareemElsandarosy/emovision-ai-analytics.git
cd emovision-ai-analytics
```

### 2. Create and Activate Virtual Environment
```bash
# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the Verification Tests
```bash
python test_app.py
```

### 5. Launch the Dashboard
```bash
python app.py
```
Open your browser and navigate to:
```text
http://127.0.0.1:8050/
```

---

## ⚙️ Hardware Constraints & Optimization

| Specification | Implementation Detail |
| :--- | :--- |
| **Execution Environment** | 100% CPU-optimized (No dedicated GPU required) |
| **Inference Engine** | DeepFace pre-trained weights (`tf-keras` backend) |
| **Inference Latency** | ~15 ms to 80 ms per face frame |
| **Face Detection** | OpenCV Haar Cascade with automated ASCII-path fallback |
| **Pre-computed Cache** | `data/eval_results.json` ensures zero CPU freeze on evaluation tab load |

---

## 👨‍💻 Author

**Kareem Elsandarosy**
- GitHub: [@KareemElsandarosy](https://github.com/KareemElsandarosy)
- Email: kareemelsandarosy2@gmail.com

---

## 📄 License
This project is open-source and available under the [MIT License](LICENSE).
