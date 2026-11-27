"""
app.py
------
Main Dash Application for EmoVision AI:
Interactive Facial Emotion Classification & Visual Analytics Dashboard.
Strictly using Plotly (express and graph_objects), Dash, and DeepFace.
"""

import os
import json
import numpy as np
from dash import Dash, dcc, html, Input, Output, State, callback
import dash_bootstrap_components as dbc

import model_utils
import charts
from prepare_eval import ensure_eval_results_exist

# ==============================================================================
# INITIALIZATION & DATA BOOTSTRAP
# ==============================================================================

# Ensure benchmark evaluation data exists
eval_data = ensure_eval_results_exist("data/eval_results.json")

# Ensure demo face presets are generated
demo_presets = model_utils.create_demo_presets()

# Initialize Dash application with modern dark theme
app = Dash(
    __name__,
    external_stylesheets=[
        dbc.themes.DARKLY,
        "https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css"
    ],
    suppress_callback_exceptions=True,
    meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"}]
)
app.title = "EmoVision AI — Facial Emotion Analytics"
server = app.server

# ==============================================================================
# UI COMPONENTS & LAYOUT HELPERS
# ==============================================================================

def build_header():
    """Creates the top engineering dashboard header banner."""
    return html.Div(
        className="header-container",
        children=[
            dbc.Row(
                className="align-items-center g-3",
                children=[
                    dbc.Col(
                        md=7,
                        children=[
                            html.Div(
                                className="brand-title",
                                children=[
                                    html.I(className="fa-solid fa-microchip text-info"),
                                    "EmoVision AI | Facial Emotion Classification & Visual Analytics"
                                ]
                            ),
                            html.P(
                                "Real-Time Neural Emotion Recognition & Computer Vision Diagnostics",
                                className="brand-subtitle"
                            )
                        ]
                    ),
                    dbc.Col(
                        md=5,
                        className="text-md-end",
                        children=[
                            html.Span(
                                [html.I(className="fa-solid fa-cube text-info me-1"), " DeepFace Architecture / FER-2013"],
                                className="badge-model"
                            )
                        ]
                    )
                ]
            )
        ]
    )

def build_kpi_card(title, value, subtext=None, icon=None, text_id=None, badge_color=None):
    """Generates an elevated glassmorphic KPI metric card."""
    return html.Div(
        className="kpi-card",
        children=[
            html.Div(
                className="kpi-label",
                children=[
                    html.I(className=f"{icon} me-1") if icon else None,
                    title
                ]
            ),
            html.Div(
                id=text_id if text_id else "",
                className="kpi-value",
                children=[value]
            ),
            html.Div(subtext, className="kpi-subtext") if subtext else None
        ]
    )

# ==============================================================================
# TAB 1: LIVE EMOTION CLASSIFIER (REAL-TIME INFERENCE)
# ==============================================================================

def tab1_layout():
    return dbc.Container(
        fluid=True,
        className="p-3",
        children=[
            # Top KPI Summary Row
            dbc.Row(
                className="g-3 mb-3",
                children=[
                    dbc.Col(
                        lg=3, sm=6,
                        children=[
                            build_kpi_card(
                                "Dominant Emotion",
                                "Analyzing...",
                                subtext="Highest Probability Class",
                                icon="fa-solid fa-face-smile",
                                text_id="kpi-dominant-emotion"
                            )
                        ]
                    ),
                    dbc.Col(
                        lg=3, sm=6,
                        children=[
                            build_kpi_card(
                                "Top Confidence",
                                "0.0%",
                                subtext="Classification Certainty",
                                icon="fa-solid fa-chart-line",
                                text_id="kpi-confidence-score"
                            )
                        ]
                    ),
                    dbc.Col(
                        lg=3, sm=6,
                        children=[
                            build_kpi_card(
                                "Inference Latency",
                                "0.0 ms",
                                subtext="CPU Processing Time",
                                icon="fa-solid fa-bolt",
                                text_id="kpi-latency"
                            )
                        ]
                    ),
                    dbc.Col(
                        lg=3, sm=6,
                        children=[
                            build_kpi_card(
                                "Faces & Resolution",
                                "0 Faces (0×0)",
                                subtext="OpenCV Detection Grid",
                                icon="fa-solid fa-expand",
                                text_id="kpi-faces-resolution"
                            )
                        ]
                    )
                ]
            ),
            # Main Interaction Row
            dbc.Row(
                className="g-3",
                children=[
                    # Left Column: Upload Controls & Image Preview
                    dbc.Col(
                        lg=5,
                        children=[
                            html.Div(
                                className="analytics-card",
                                children=[
                                    html.Div(
                                        className="card-title-custom",
                                        children=[
                                            html.I(className="fa-solid fa-camera-retro text-info"),
                                            "Image Acquisition & Inference Controls"
                                        ]
                                    ),
                                    # Live Camera Action Button
                                    dbc.Button(
                                        [
                                            html.I(className="fa-solid fa-camera me-2"),
                                            "Capture with Live Camera"
                                        ],
                                        id="btn-open-camera",
                                        className="btn-camera w-100 mb-3"
                                    ),
                                    # Webcam Modal Dialog
                                    dbc.Modal(
                                        [
                                            dbc.ModalHeader(
                                                dbc.ModalTitle([
                                                    html.I(className="fa-solid fa-video me-2 text-info"),
                                                    "Live Facial Camera Capture"
                                                ]),
                                                id="modal-close-x",
                                                close_button=True
                                            ),
                                            dbc.ModalBody([
                                                html.Div(
                                                    id="webcam-video-container",
                                                    children=[
                                                        html.Video(
                                                            id="webcam-video",
                                                            autoPlay=True,
                                                            playsInline=True,
                                                            muted=True
                                                        )
                                                    ]
                                                ),
                                                html.Div(
                                                    id="webcam-status-msg",
                                                    className="text-muted small mt-2 text-center",
                                                    children="Click 'Take Snapshot' to analyze your face."
                                                )
                                            ]),
                                            dbc.ModalFooter([
                                                dbc.Button(
                                                    [html.I(className="fa-solid fa-xmark me-1"), "Close"],
                                                    id="btn-close-camera",
                                                    className="btn btn-secondary btn-sm"
                                                ),
                                                dbc.Button(
                                                    [html.I(className="fa-solid fa-camera-retro me-1"), "Take Snapshot"],
                                                    id="btn-snap-camera",
                                                    className="btn btn-success btn-sm"
                                                )
                                            ])
                                        ],
                                        id="webcam-modal",
                                        is_open=False,
                                        centered=True,
                                        size="lg"
                                    ),
                                    # Hidden bridge input that receives base64 snapshot from webcam.js
                                    dcc.Input(id="webcam-store-input", type="text", style={"display": "none"}),

                                    # Drag & Drop Upload Component
                                    dcc.Upload(
                                        id="upload-image",
                                        className="upload-dropzone mb-3",
                                        children=html.Div([
                                            html.I(className="fa-solid fa-cloud-arrow-up fa-2x mb-2 text-info"),
                                            html.H6("Drag & Drop or Browse Image", className="text-white mb-1"),
                                            html.Small("Supports .JPG, .JPEG, .PNG", className="text-muted")
                                        ]),
                                        multiple=False
                                    ),
                                    # Quick Demo Presets (Clean FontAwesome Icons, No Emojis)
                                    html.Div(
                                        className="mb-3",
                                        children=[
                                            html.Small("Quick Demo Presets:", className="text-muted d-block mb-2 font-monospace"),
                                            dbc.ButtonGroup(
                                                size="sm",
                                                className="w-100",
                                                children=[
                                                    dbc.Button([html.I(className="fa-regular fa-face-smile me-1"), "Happy"], id="btn-demo-happy", className="btn-preset"),
                                                    dbc.Button([html.I(className="fa-regular fa-face-surprise me-1"), "Surprise"], id="btn-demo-surprise", className="btn-preset"),
                                                    dbc.Button([html.I(className="fa-regular fa-face-meh me-1"), "Neutral"], id="btn-demo-neutral", className="btn-preset"),
                                                    dbc.Button([html.I(className="fa-regular fa-face-angry me-1"), "Angry"], id="btn-demo-angry", className="btn-preset"),
                                                    dbc.Button([html.I(className="fa-regular fa-face-frown me-1"), "Sad"], id="btn-demo-sad", className="btn-preset"),
                                                ]
                                            )
                                        ]
                                    ),
                                    # Confidence Threshold Slider (Clean, High-Contrast, No White Tooltip Box)
                                    html.Div(
                                        className="mb-3",
                                        children=[
                                            html.Div(
                                                className="d-flex justify-content-between align-items-center mb-1",
                                                children=[
                                                    html.Label("Confidence Threshold Filter:", className="text-muted small fw-semibold"),
                                                    html.Span(id="threshold-val-display", className="badge bg-secondary font-monospace", children="0%")
                                                ]
                                            ),
                                            dcc.Slider(
                                                id="threshold-slider",
                                                min=0,
                                                max=100,
                                                step=5,
                                                value=0,
                                                marks={0: "0%", 25: "25%", 50: "50%", 75: "75%", 100: "100%"},
                                                tooltip=None
                                            )
                                        ]
                                    ),
                                    # Bounding Box Toggle Switch
                                    dbc.Checklist(
                                        options=[{"label": " Draw Facial Bounding Box & Emotion Tag", "value": "bbox"}],
                                        value=["bbox"],
                                        id="toggle-bbox",
                                        switch=True,
                                        className="mb-3 small text-white"
                                    ),
                                    # Annotated Image Preview with Fallback Badge
                                    html.Div(
                                        className="preview-img-container",
                                        children=[
                                            dcc.Loading(
                                                type="circle",
                                                children=[
                                                    html.Img(id="preview-image-element", className="preview-img")
                                                ]
                                            )
                                        ]
                                    ),
                                    html.Div(id="detection-warning-container", className="mt-2")
                                ]
                            )
                        ]
                    ),
                    # Right Column: Interactive Inference Analytics
                    dbc.Col(
                        lg=7,
                        children=[
                            dbc.Row(
                                className="g-3",
                                children=[
                                    # Horizontal Bar Chart
                                    dbc.Col(
                                        md=12,
                                        children=[
                                            html.Div(
                                                className="analytics-card",
                                                children=[
                                                    dcc.Loading(
                                                        type="circle",
                                                        children=dcc.Graph(
                                                            id="chart-horizontal-bar",
                                                            config={"displayModeBar": False}
                                                        )
                                                    )
                                                ]
                                            )
                                        ]
                                    ),
                                    # Emotional Radar Chart
                                    dbc.Col(
                                        md=6,
                                        children=[
                                            html.Div(
                                                className="analytics-card",
                                                children=[
                                                    dcc.Loading(
                                                        type="circle",
                                                        children=dcc.Graph(
                                                            id="chart-radar",
                                                            config={"displayModeBar": False}
                                                        )
                                                    )
                                                ]
                                            )
                                        ]
                                    ),
                                    # RGB Color Distribution Histogram
                                    dbc.Col(
                                        md=6,
                                        children=[
                                            html.Div(
                                                className="analytics-card",
                                                children=[
                                                    dcc.Loading(
                                                        type="circle",
                                                        children=dcc.Graph(
                                                            id="chart-rgb-histogram",
                                                            config={"displayModeBar": False}
                                                        )
                                                    )
                                                ]
                                            )
                                        ]
                                    )
                                ]
                            )
                        ]
                    )
                ]
            )
        ]
    )

# ==============================================================================
# TAB 2: DATASET EXPLORER & IMAGE PREPROCESSING PIPELINE
# ==============================================================================

def tab2_layout():
    return dbc.Container(
        fluid=True,
        className="p-3",
        children=[
            # Row 1: Dataset Class Imbalance
            dbc.Row(
                className="g-3 mb-3",
                children=[
                    dbc.Col(
                        lg=8,
                        children=[
                            html.Div(
                                className="analytics-card",
                                children=[
                                    html.Div(
                                        className="d-flex justify-content-between align-items-center mb-2",
                                        children=[
                                            html.Div(
                                                className="card-title-custom mb-0",
                                                children=[
                                                    html.I(className="fa-solid fa-chart-column text-primary"),
                                                    "FER-2013 Dataset Class Imbalance Analysis"
                                                ]
                                            ),
                                            dbc.RadioItems(
                                                id="scale-toggle",
                                                className="btn-group",
                                                inputClassName="btn-check",
                                                labelClassName="btn btn-outline-primary btn-sm",
                                                labelCheckedClassName="active",
                                                options=[
                                                    {"label": "Linear Scale", "value": "linear"},
                                                    {"label": "Log Scale", "value": "log"}
                                                ],
                                                value="linear"
                                            )
                                        ]
                                    ),
                                    dcc.Graph(
                                        id="chart-fer-distribution",
                                        figure=charts.build_fer2013_distribution(eval_data.get("dataset_distribution"), "linear"),
                                        config={"displayModeBar": False}
                                    )
                                ]
                            )
                        ]
                    ),
                    dbc.Col(
                        lg=4,
                        children=[
                            html.Div(
                                className="analytics-card",
                                children=[
                                    html.Div(
                                        className="card-title-custom",
                                        children=[
                                            html.I(className="fa-solid fa-circle-info text-warning"),
                                            "Dataset Insights & Characteristics"
                                        ]
                                    ),
                                    html.P(
                                        "FER-2013 contains 35,887 grayscale 48×48 face images gathered via Google search queries. "
                                        "It is famously challenging due to real-world occlusions and severe class distribution skew.",
                                        className="text-muted small"
                                    ),
                                    html.Div(
                                        className="p-2 mb-2 rounded bg-dark border border-secondary",
                                        children=[
                                            html.Strong("Dominant Class: ", className="text-success small"),
                                            html.Span("Happy (8,989 samples / 25.0%)", className="text-white small")
                                        ]
                                    ),
                                    html.Div(
                                        className="p-2 mb-2 rounded bg-dark border border-secondary",
                                        children=[
                                            html.Strong("Underrepresented Class: ", className="text-danger small"),
                                            html.Span("Disgust (547 samples / 1.5%)", className="text-white small")
                                        ]
                                    ),
                                    html.Div(
                                        className="p-2 rounded bg-dark border border-secondary",
                                        children=[
                                            html.Strong("Imbalance Ratio: ", className="text-warning small"),
                                            html.Span("16.4 : 1 (Happy vs Disgust)", className="text-white small")
                                        ]
                                    )
                                ]
                            )
                        ]
                    )
                ]
            ),
            # Row 2: Interactive Preprocessing Pipeline Lab
            dbc.Row(
                className="g-3 mb-3",
                children=[
                    dbc.Col(
                        lg=6,
                        children=[
                            html.Div(
                                className="analytics-card",
                                children=[
                                    html.Div(
                                        className="card-title-custom",
                                        children=[
                                            html.I(className="fa-solid fa-arrows-split-up-and-left text-info"),
                                            "Interactive Preprocessing Pipeline (FER-2013 Standard)"
                                        ]
                                    ),
                                    dbc.Row(
                                        className="g-2 text-center",
                                        children=[
                                            dbc.Col(
                                                width=4,
                                                children=html.Div(
                                                    className="stage-card",
                                                    children=[
                                                        html.Div("1. Raw RGB", className="stage-title"),
                                                        html.Img(id="stage-img-1", className="img-fluid rounded border border-dark", style={"maxHeight": "110px"})
                                                    ]
                                                )
                                            ),
                                            dbc.Col(
                                                width=4,
                                                children=html.Div(
                                                    className="stage-card",
                                                    children=[
                                                        html.Div("2. Crop & 48×48", className="stage-title"),
                                                        html.Img(id="stage-img-2", className="img-fluid rounded border border-dark", style={"maxHeight": "110px", "imageRendering": "pixelated"})
                                                    ]
                                                )
                                            ),
                                            dbc.Col(
                                                width=4,
                                                children=html.Div(
                                                    className="stage-card",
                                                    children=[
                                                        html.Div("3. Norm [0, 1]", className="stage-title"),
                                                        html.Img(id="stage-img-3", className="img-fluid rounded border border-dark", style={"maxHeight": "110px", "imageRendering": "pixelated"})
                                                    ]
                                                )
                                            )
                                        ]
                                    ),
                                    html.P(
                                        "Standard CNN inputs require cropping around the detected facial landmark boundary, "
                                        "downsampling to 48×48 grayscale, and Min-Max scaling to standard floating-point bounds [0.0, 1.0].",
                                        className="text-muted small mt-3 mb-0"
                                    )
                                ]
                            )
                        ]
                    ),
                    dbc.Col(
                        lg=6,
                        children=[
                            html.Div(
                                className="analytics-card",
                                children=[
                                    dcc.Graph(
                                        id="chart-preprocessing-hist",
                                        figure=charts.build_preprocessing_comparison_hist(),
                                        config={"displayModeBar": False}
                                    )
                                ]
                            )
                        ]
                    )
                ]
            ),
            # Row 3: Brightness / Contrast Spread by Emotion
            dbc.Row(
                className="g-3",
                children=[
                    dbc.Col(
                        lg=12,
                        children=[
                            html.Div(
                                className="analytics-card",
                                children=[
                                    dcc.Graph(
                                        id="chart-brightness-boxplot",
                                        figure=charts.build_brightness_contrast_boxplot(eval_data.get("brightness_contrast")),
                                        config={"displayModeBar": False}
                                    )
                                ]
                            )
                        ]
                    )
                ]
            )
        ]
    )

# ==============================================================================
# TAB 3: MODEL PERFORMANCE & EVALUATION ANALYTICS
# ==============================================================================

def tab3_layout():
    kpis = eval_data.get("kpis", {})
    return dbc.Container(
        fluid=True,
        className="p-3",
        children=[
            # Top KPI Summary Row
            dbc.Row(
                className="g-3 mb-3",
                children=[
                    dbc.Col(
                        lg=3, sm=6,
                        children=build_kpi_card(
                            "Overall Accuracy",
                            f"{kpis.get('accuracy', 68.4)}%",
                            subtext="Benchmark on FER-2013 Test Set",
                            icon="fa-solid fa-bullseye"
                        )
                    ),
                    dbc.Col(
                        lg=3, sm=6,
                        children=build_kpi_card(
                            "Macro F1-Score",
                            f"{kpis.get('macro_f1', 0.672)}",
                            subtext="Unweighted Class Harmony",
                            icon="fa-solid fa-scale-balanced"
                        )
                    ),
                    dbc.Col(
                        lg=3, sm=6,
                        children=build_kpi_card(
                            "Weighted Precision",
                            f"{kpis.get('weighted_precision', 0.691)}",
                            subtext="Class Imbalance Compensated",
                            icon="fa-solid fa-crosshairs"
                        )
                    ),
                    dbc.Col(
                        lg=3, sm=6,
                        children=build_kpi_card(
                            "Weighted Recall",
                            f"{kpis.get('weighted_recall', 0.684)}",
                            subtext="Sensitivity across Samples",
                            icon="fa-solid fa-magnifying-glass-chart"
                        )
                    )
                ]
            ),
            # Row 1: Confusion Matrix & Per-Class Metrics
            dbc.Row(
                className="g-3 mb-3",
                children=[
                    # Confusion Matrix Heatmap
                    dbc.Col(
                        lg=6,
                        children=[
                            html.Div(
                                className="analytics-card",
                                children=[
                                    html.Div(
                                        className="d-flex justify-content-between align-items-center mb-2",
                                        children=[
                                            html.Div(
                                                className="card-title-custom mb-0",
                                                children=[
                                                    html.I(className="fa-solid fa-table-cells text-primary"),
                                                    "Annotated Confusion Matrix"
                                                ]
                                            ),
                                            dbc.RadioItems(
                                                id="cm-toggle-mode",
                                                className="btn-group",
                                                inputClassName="btn-check",
                                                labelClassName="btn btn-outline-primary btn-sm",
                                                labelCheckedClassName="active",
                                                options=[
                                                    {"label": "Normalized (%)", "value": "norm"},
                                                    {"label": "Raw Counts", "value": "raw"}
                                                ],
                                                value="norm"
                                            )
                                        ]
                                    ),
                                    dcc.Graph(
                                        id="chart-confusion-matrix",
                                        figure=charts.build_confusion_matrix(
                                            eval_data.get("confusion_matrix", {}).get("counts", []),
                                            eval_data.get("confusion_matrix", {}).get("labels", list(charts.EMOTION_COLORS.keys())),
                                            normalize=True
                                        ),
                                        config={"displayModeBar": False}
                                    )
                                ]
                            )
                        ]
                    ),
                    # Per-Class Precision / Recall / F1 Bar Chart
                    dbc.Col(
                        lg=6,
                        children=[
                            html.Div(
                                className="analytics-card",
                                children=[
                                    html.Div(
                                        className="card-title-custom mb-2",
                                        children=[
                                            html.I(className="fa-solid fa-sliders text-success"),
                                            "Per-Class Performance Comparison"
                                        ]
                                    ),
                                    dcc.Dropdown(
                                        id="dropdown-class-filter",
                                        options=[{"label": e, "value": e} for e in charts.EMOTION_COLORS.keys()],
                                        value=list(charts.EMOTION_COLORS.keys()),
                                        multi=True,
                                        placeholder="Select emotion classes to compare...",
                                        className="mb-2 text-dark small"
                                    ),
                                    dcc.Graph(
                                        id="chart-per-class-metrics",
                                        figure=charts.build_per_class_metrics_bar(eval_data.get("per_class_metrics", {})),
                                        config={"displayModeBar": False}
                                    )
                                ]
                            )
                        ]
                    )
                ]
            ),
            # Row 2: Confidence Dispersion & 3D PCA Projection
            dbc.Row(
                className="g-3",
                children=[
                    # Confidence Dispersion Boxplot
                    dbc.Col(
                        lg=5,
                        children=[
                            html.Div(
                                className="analytics-card",
                                children=[
                                    dcc.Graph(
                                        id="chart-confidence-dispersion",
                                        figure=charts.build_confidence_dispersion_box(eval_data.get("confidence_dispersion", {})),
                                        config={"displayModeBar": False}
                                    )
                                ]
                            )
                        ]
                    ),
                    # 3D Feature Space Projection
                    dbc.Col(
                        lg=7,
                        children=[
                            html.Div(
                                className="analytics-card",
                                children=[
                                    dcc.Graph(
                                        id="chart-feature-projection-3d",
                                        figure=charts.build_feature_projection_3d(eval_data.get("pca_projection_3d", {})),
                                        config={"displayModeBar": True}
                                    )
                                ]
                            )
                        ]
                    )
                ]
            )
        ]
    )

# ==============================================================================
# MAIN APPLICATION LAYOUT
# ==============================================================================

app.layout = html.Div(
    id="app-root",
    children=[
        # Client-side data store for currently loaded image to avoid redundant inference
        dcc.Store(id="store-current-image", data=demo_presets.get("Happy")),
        dcc.Store(id="store-inference-results"),

        # Top Header
        build_header(),

        # Multi-Tab Navigation with mounted tab layouts
        dbc.Container(
            fluid=True,
            className="px-3 pt-3",
            children=[
                dbc.Tabs(
                    id="main-tabs",
                    active_tab="tab-1",
                    className="mb-2",
                    children=[
                        dbc.Tab(
                            children=tab1_layout(),
                            label="Live Emotion Classifier",
                            tab_id="tab-1",
                            label_style={"cursor": "pointer"},
                            active_tab_style={"fontWeight": "bold"}
                        ),
                        dbc.Tab(
                            children=tab2_layout(),
                            label="Dataset Explorer & Preprocessing",
                            tab_id="tab-2",
                            label_style={"cursor": "pointer"},
                            active_tab_style={"fontWeight": "bold"}
                        ),
                        dbc.Tab(
                            children=tab3_layout(),
                            label="Model Performance & Evaluation",
                            tab_id="tab-3",
                            label_style={"cursor": "pointer"},
                            active_tab_style={"fontWeight": "bold"}
                        )
                    ]
                )
            ]
        )
    ]
)

# ==============================================================================
# CALLBACKS & INTERACTIVITY
# ==============================================================================

@callback(
    Output("store-current-image", "data"),
    Input("upload-image", "contents"),
    Input("webcam-store-input", "value"),
    Input("btn-demo-happy", "n_clicks"),
    Input("btn-demo-surprise", "n_clicks"),
    Input("btn-demo-neutral", "n_clicks"),
    Input("btn-demo-angry", "n_clicks"),
    Input("btn-demo-sad", "n_clicks"),
    State("store-current-image", "data"),
    prevent_initial_call=True
)
def handle_image_source(upload_contents, webcam_contents, n_happy, n_surprise, n_neutral, n_angry, n_sad, current_stored):
    """
    Handles user image uploads, webcam snapshots, and demo preset button clicks.
    Stores the active base64 image data in dcc.Store.
    """
    from dash import ctx
    trigger = ctx.triggered_id

    if trigger == "upload-image" and upload_contents:
        return upload_contents
    elif trigger == "webcam-store-input" and webcam_contents:
        return webcam_contents
    elif trigger == "btn-demo-happy":
        return demo_presets.get("Happy")
    elif trigger == "btn-demo-surprise":
        return demo_presets.get("Surprise")
    elif trigger == "btn-demo-neutral":
        return demo_presets.get("Neutral")
    elif trigger == "btn-demo-angry":
        return demo_presets.get("Angry")
    elif trigger == "btn-demo-sad":
        return demo_presets.get("Sad")

    return current_stored or demo_presets.get("Happy")

@callback(
    Output("webcam-modal", "is_open"),
    Input("btn-open-camera", "n_clicks"),
    Input("btn-close-camera", "n_clicks"),
    Input("btn-snap-camera", "n_clicks"),
    State("webcam-modal", "is_open"),
    prevent_initial_call=True
)
def toggle_webcam_modal(n_open, n_close, n_snap, is_open):
    """Controls the opening and closing of the live webcam modal."""
    from dash import ctx
    trig = ctx.triggered_id
    if trig == "btn-open-camera":
        return True
    elif trig in ["btn-close-camera", "btn-snap-camera"]:
        return False
    return is_open

@callback(
    Output("threshold-val-display", "children"),
    Input("threshold-slider", "value")
)
def update_threshold_display(val):
    return f"{val}%"

@callback(
    Output("store-inference-results", "data"),
    Output("preview-image-element", "src"),
    Output("detection-warning-container", "children"),
    Output("kpi-dominant-emotion", "children"),
    Output("kpi-confidence-score", "children"),
    Output("kpi-latency", "children"),
    Output("kpi-faces-resolution", "children"),
    Input("store-current-image", "data"),
    Input("toggle-bbox", "value"),
    Input("threshold-slider", "value")
)
def run_live_inference(image_b64, bbox_toggle, threshold):
    """
    Decodes active image, executes DeepFace inference, draws bounding box,
    and updates Tab 1 live preview and KPI metrics.
    """
    if not image_b64:
        image_b64 = demo_presets.get("Happy")

    bgr_img, _ = model_utils.decode_image(image_b64)
    if bgr_img is None:
        return {}, "", None, "No Image", "0.0%", "0.0 ms", "0 Faces"

    show_bbox = bool(bbox_toggle and "bbox" in bbox_toggle)
    results = model_utils.detect_and_classify_emotion(
        bgr_img,
        show_bbox=show_bbox,
        conf_threshold=float(threshold or 0)
    )

    if not results:
        return {}, "", None, "Error", "0.0%", "0.0 ms", "0 Faces"

    # No fallback warning badge displayed
    warning_badge = None

    # Format KPI displays with sleek FontAwesome badge (no emojis)
    dom_emotion = results['dominant_emotion']
    icon_name = results.get('dominant_icon', 'fa-regular fa-face-meh')
    badge_style_class = f"emotion-badge emotion-{dom_emotion.lower()}"
    dom_text = html.Span([
        html.I(className=f"{icon_name} me-2"),
        dom_emotion
    ], className=badge_style_class)

    conf_text = f"{results['dominant_score']:.1f}%"
    latency_text = f"{results['latency_ms']:.1f} ms"
    faces_res_text = f"{results['faces_count']} Face(s) • {results['resolution']}"

    return (
        results,
        results["annotated_b64"],
        warning_badge,
        dom_text,
        conf_text,
        latency_text,
        faces_res_text
    )

@callback(
    Output("chart-horizontal-bar", "figure"),
    Output("chart-radar", "figure"),
    Output("chart-rgb-histogram", "figure"),
    Input("store-inference-results", "data"),
    Input("threshold-slider", "value")
)
def update_tab1_charts(results, threshold):
    """Updates probability bar, radar fingerprint, and RGB histogram."""
    if not results or not results.get("emotions"):
        emotions = {e: 0.0 for e in charts.EMOTION_COLORS.keys()}
        channels = {"r": [0]*256, "g": [0]*256, "b": [0]*256}
    else:
        emotions = results.get("emotions", {})
        channels = results.get("color_channels", {})

    bar_fig = charts.build_emotion_horizontal_bar(emotions, threshold=float(threshold or 0))
    radar_fig = charts.build_emotion_radar(emotions)
    rgb_fig = charts.build_rgb_histogram(channels)

    return bar_fig, radar_fig, rgb_fig

@callback(
    Output("chart-fer-distribution", "figure"),
    Input("scale-toggle", "value")
)
def update_dataset_distribution_chart(scale_type):
    """Updates FER-2013 distribution chart with Linear/Log scale."""
    return charts.build_fer2013_distribution(
        distribution_data=eval_data.get("dataset_distribution"),
        scale_type=scale_type or "linear"
    )

@callback(
    Output("stage-img-1", "src"),
    Output("stage-img-2", "src"),
    Output("stage-img-3", "src"),
    Output("chart-preprocessing-hist", "figure"),
    Input("store-current-image", "data"),
    Input("store-inference-results", "data")
)
def update_preprocessing_lab(image_b64, inference_results):
    """
    Executes the 3-stage visual preprocessing lab (Raw -> 48x48 Crop -> Normalized)
    and updates comparative pixel histogram.
    """
    if not image_b64:
        image_b64 = demo_presets.get("Happy")

    bgr_img, _ = model_utils.decode_image(image_b64)
    region = inference_results.get("region") if inference_results else None

    stages = model_utils.preprocess_pipeline(bgr_img, region=region)
    if not stages:
        return "", "", "", charts.build_preprocessing_comparison_hist()

    hist_fig = charts.build_preprocessing_comparison_hist(
        raw_pixels=stages.get("raw_pixels"),
        norm_pixels=stages.get("norm_pixels")
    )

    return (
        stages.get("stage1_b64"),
        stages.get("stage2_b64"),
        stages.get("stage3_b64"),
        hist_fig
    )

@callback(
    Output("chart-confusion-matrix", "figure"),
    Input("cm-toggle-mode", "value")
)
def update_confusion_matrix_chart(mode):
    """Toggles Confusion Matrix between Normalized (%) and Raw Counts."""
    normalize = (mode == "norm")
    cm_info = eval_data.get("confusion_matrix", {})
    return charts.build_confusion_matrix(
        cm_data=cm_info.get("counts", []),
        labels=cm_info.get("labels", list(charts.EMOTION_COLORS.keys())),
        normalize=normalize
    )

@callback(
    Output("chart-per-class-metrics", "figure"),
    Input("dropdown-class-filter", "value")
)
def update_per_class_metrics_chart(selected_classes):
    """Filters per-class precision/recall/F1 metrics bar chart."""
    return charts.build_per_class_metrics_bar(
        metrics=eval_data.get("per_class_metrics", {}),
        selected_emotions=selected_classes
    )

# ==============================================================================
# SERVER ENTRYPOINT
# ==============================================================================

if __name__ == "__main__":
    app.run(
        debug=False,
        host="0.0.0.0",
        port=8050
    )
