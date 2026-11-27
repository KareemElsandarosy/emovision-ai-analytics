"""
charts.py
---------
Modular, reusable, dark-themed Plotly figure builders for the
Interactive Facial Emotion Classification & Visual Analytics Dashboard.
Strictly uses plotly.graph_objects and plotly.express.
"""

import plotly.graph_objects as go
import plotly.express as px
import numpy as np

# CVD-friendly and perceptually consistent emotion color palette
EMOTION_COLORS = {
    "Angry": "#EF4444",      # High-contrast Red
    "Disgust": "#8B5CF6",    # Distinct Purple
    "Fear": "#F97316",       # Vibrant Orange
    "Happy": "#10B981",      # Emerald Green
    "Sad": "#3B82F6",        # Slate Blue
    "Surprise": "#F59E0B",   # Warm Amber
    "Neutral": "#6B7280"     # Balanced Steel Gray
}

# Standard FER-2013 Official Sample Counts for fallback
FER2013_RAW_COUNTS = {
    "Angry": 4953,
    "Disgust": 547,
    "Fear": 5121,
    "Happy": 8989,
    "Sad": 6077,
    "Surprise": 4002,
    "Neutral": 6198
}

def _apply_dark_theme(fig, title=None, height=350, show_legend=False):
    """
    Applies unified SaaS dark-mode styling with zero background clutter.
    """
    fig.update_layout(
        title=dict(
            text=f"<b>{title}</b>" if title else "",
            font=dict(size=14, color="#F3F4F6", family="Segoe UI, sans-serif"),
            x=0.02,
            y=0.96
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#9CA3AF", family="Segoe UI, sans-serif", size=12),
        margin=dict(l=40, r=25, t=45 if title else 25, b=35),
        height=height,
        showlegend=show_legend,
        legend=dict(
            bgcolor="rgba(19, 26, 42, 0.8)",
            bordercolor="#1F2937",
            borderwidth=1,
            font=dict(color="#E5E7EB", size=11)
        )
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor="#1F2937",
        gridwidth=1,
        zeroline=False,
        linecolor="#374151"
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="#1F2937",
        gridwidth=1,
        zeroline=False,
        linecolor="#374151"
    )
    return fig

# ==============================================================================
# TAB 1: REAL-TIME INFERENCE VISUALIZATIONS
# ==============================================================================

def build_emotion_horizontal_bar(emotions: dict, threshold: float = 0.0) -> go.Figure:
    """
    Horizontal bar chart of 7 emotion probabilities sorted descending.
    Highlights dominant emotion and marks confidence threshold.
    """
    if not emotions:
        emotions = {e: 0.0 for e in EMOTION_COLORS.keys()}

    # Format keys with title case for standard lookup
    formatted_emotions = {k.capitalize(): float(v) for k, v in emotions.items()}
    # Sort descending by probability
    sorted_items = sorted(formatted_emotions.items(), key=lambda x: x[1], reverse=True)
    labels = [item[0] for item in sorted_items]
    scores = [round(item[1], 1) for item in sorted_items]

    colors = []
    for label, score in zip(labels, scores):
        base_color = EMOTION_COLORS.get(label, "#3B82F6")
        if score < threshold:
            colors.append("rgba(107, 114, 128, 0.4)")  # Dimmed if below threshold
        else:
            colors.append(base_color)

    # Invert for horizontal bar so highest is at the top
    labels = labels[::-1]
    scores = scores[::-1]
    colors = colors[::-1]

    fig = go.Figure(
        go.Bar(
            x=scores,
            y=labels,
            orientation="h",
            marker=dict(
                color=colors,
                line=dict(color="rgba(255, 255, 255, 0.15)", width=1),
                cornerradius=4
            ),
            text=[f"{s:.1f}%" for s in scores],
            textposition="auto",
            textfont=dict(color="#FFFFFF", size=11, family="Segoe UI"),
            hovertemplate="<b>%{y}</b>: %{x:.2f}%<extra></extra>"
        )
    )

    # Add vertical reference line for threshold if > 0
    if threshold > 0:
        fig.add_vline(
            x=threshold,
            line_dash="dash",
            line_color="#F59E0B",
            line_width=1.5,
            annotation_text=f"Threshold ({threshold:.0f}%)",
            annotation_position="top right",
            annotation_font=dict(color="#F59E0B", size=10)
        )

    fig.update_xaxes(range=[0, max(100, max(scores) + 10) if scores else 100], title="Probability (%)")
    fig.update_yaxes(title="")
    _apply_dark_theme(fig, title="Emotion Probability Distribution", height=280)
    return fig

def build_emotion_radar(emotions: dict) -> go.Figure:
    """
    Spider/Radar chart mapping all 7 emotion probabilities to visualize emotional fingerprint.
    """
    if not emotions:
        emotions = {e: 0.0 for e in EMOTION_COLORS.keys()}

    labels = list(EMOTION_COLORS.keys())
    scores = [round(float(emotions.get(k.lower(), emotions.get(k, 0.0))), 2) for k in labels]
    
    # Close the radar loop by appending first element
    r_vals = scores + [scores[0]]
    theta_vals = labels + [labels[0]]

    fig = go.Figure(
        go.Scatterpolar(
            r=r_vals,
            theta=theta_vals,
            fill="toself",
            fillcolor="rgba(59, 130, 246, 0.25)",
            line=dict(color="#60A5FA", width=2),
            marker=dict(size=6, color="#93C5FD"),
            hovertemplate="<b>%{theta}</b>: %{r:.1f}%<extra></extra>"
        )
    )

    max_val = max(100.0, max(scores) + 15) if scores else 100.0
    fig.update_layout(
        margin=dict(l=65, r=65, t=45, b=30),
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(
                visible=True,
                range=[0, max_val],
                gridcolor="#1E293B",
                linecolor="#334155",
                tickfont=dict(size=8, color="#64748B"),
                ticksuffix="%"
            ),
            angularaxis=dict(
                rotation=90,
                direction="clockwise",
                gridcolor="#1E293B",
                linecolor="#334155",
                tickfont=dict(size=9.5, color="#E2E8F0", family="Segoe UI")
            )
        )
    )
    _apply_dark_theme(fig, title="Emotional Fingerprint (Radar)", height=280)
    fig.update_layout(margin=dict(l=65, r=65, t=45, b=30))
    return fig

def build_rgb_histogram(color_channels: dict) -> go.Figure:
    """
    Overlaid semi-transparent distribution of Red, Green, and Blue pixel intensities (0–255).
    Self-explanatory R/G/B color scheme with zero clutter.
    """
    fig = go.Figure()

    bins = list(range(256))
    channels = [
        ("Red Channel", color_channels.get("r", [0]*256), "#EF4444", "rgba(239, 68, 68, 0.25)"),
        ("Green Channel", color_channels.get("g", [0]*256), "#10B981", "rgba(16, 185, 129, 0.25)"),
        ("Blue Channel", color_channels.get("b", [0]*256), "#3B82F6", "rgba(59, 130, 246, 0.25)")
    ]

    for name, counts, line_color, fill_color in channels:
        fig.add_trace(
            go.Scatter(
                x=bins,
                y=counts,
                name=name,
                mode="lines",
                line=dict(color=line_color, width=1.5),
                fill="tozeroy",
                fillcolor=fill_color,
                showlegend=False,
                hovertemplate=f"<b>{name}</b><br>Intensity: %{{x}}<br>Pixel Count: %{{y:,}}<extra></extra>"
            )
        )

    fig.update_xaxes(title="Pixel Intensity (0–255)", range=[0, 255])
    fig.update_yaxes(title="Pixel Density")
    _apply_dark_theme(fig, title="RGB Color Channel Distribution", height=240, show_legend=False)
    fig.update_layout(
        showlegend=False,
        margin=dict(l=45, r=25, t=45, b=40)
    )
    return fig

# ==============================================================================
# TAB 2: DATASET EXPLORER & PREPROCESSING VISUALIZATIONS
# ==============================================================================

def build_fer2013_distribution(distribution_data: dict = None, scale_type: str = "linear") -> go.Figure:
    """
    Class sample distribution in FER-2013 highlighting severe class imbalance.
    Supports dynamic Linear vs Log scale.
    """
    data = distribution_data or FER2013_RAW_COUNTS
    emotions = list(data.keys())
    counts = [data[e] for e in emotions]
    total = sum(counts)
    percentages = [(c / total) * 100 for c in counts]
    colors = [EMOTION_COLORS.get(e, "#3B82F6") for e in emotions]

    fig = go.Figure(
        go.Bar(
            x=emotions,
            y=counts,
            marker=dict(color=colors, cornerradius=4),
            text=[f"{c:,}<br>({p:.1f}%)" for c, p in zip(counts, percentages)],
            textposition="outside",
            textfont=dict(color="#E5E7EB", size=10),
            hovertemplate="<b>%{x}</b><br>Samples: %{y:,}<br>Class Share: %{customdata:.1f}%<extra></extra>",
            customdata=percentages
        )
    )

    y_axis_config = dict(
        title="Sample Count",
        type="log" if scale_type == "log" else "linear"
    )
    fig.update_yaxes(**y_axis_config)
    fig.update_xaxes(title="Emotion Category")
    _apply_dark_theme(fig, title=f"FER-2013 Class Imbalance ({scale_type.capitalize()} Scale)", height=340)
    return fig

def build_preprocessing_comparison_hist(raw_pixels: np.ndarray = None, norm_pixels: np.ndarray = None) -> go.Figure:
    """
    Side-by-side comparative histogram: Raw Pixel Intensity [0, 255] vs. Min-Max Normalized [0.0, 1.0].
    """
    fig = go.Figure()

    if raw_pixels is None or len(raw_pixels) == 0:
        raw_pixels = np.random.normal(128, 45, 2304).clip(0, 255)
    if norm_pixels is None or len(norm_pixels) == 0:
        norm_pixels = (raw_pixels - raw_pixels.min()) / (raw_pixels.max() - raw_pixels.min() + 1e-7)

    # Raw histogram (0-255)
    fig.add_trace(
        go.Histogram(
            x=raw_pixels.flatten(),
            nbinsx=50,
            name="Raw Input (0-255)",
            marker=dict(color="rgba(59, 130, 246, 0.7)"),
            hovertemplate="Intensity: %{x:.0f}<br>Count: %{y}<extra></extra>"
        )
    )

    # Normalized histogram (scaled to secondary x-axis or visual comparison)
    fig.add_trace(
        go.Histogram(
            x=norm_pixels.flatten() * 255.0,  # Scaled for overlay alignment
            nbinsx=50,
            name="Normalized ([0, 1] scaled)",
            marker=dict(color="rgba(16, 185, 129, 0.7)"),
            hovertemplate="Normalized: %{x:.2f}<br>Count: %{y}<extra></extra>"
        )
    )

    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title="Pixel Value Spread (0–255 vs Normalized)")
    fig.update_yaxes(title="Frequency")
    _apply_dark_theme(fig, title="Pixel Intensity Normalization Shift", height=320, show_legend=True)
    fig.update_layout(
        legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.25)
    )
    return fig

def build_brightness_contrast_boxplot(box_data: dict = None) -> go.Figure:
    """
    Boxplot showing pixel brightness/contrast dispersion across the 7 emotion classes.
    """
    fig = go.Figure()

    if not box_data:
        box_data = {
            e: {"min": 60, "q1": 95, "median": 125, "q3": 150, "max": 200, "mean": 123}
            for e in EMOTION_COLORS.keys()
        }

    for emotion, stats in box_data.items():
        color = EMOTION_COLORS.get(emotion, "#3B82F6")
        fig.add_trace(
            go.Box(
                y=[stats["min"], stats["q1"], stats["median"], stats["q3"], stats["max"]],
                name=emotion,
                boxpoints=False,
                marker=dict(color=color),
                line=dict(color=color, width=1.5),
                fillcolor=f"rgba{tuple(list(int(color.lstrip('#')[i:i+2], 16) for i in (0, 2, 4)) + [0.25])}",
                hovertemplate=f"<b>{emotion}</b><br>Median: {stats['median']}<br>Q1: {stats['q1']} | Q3: {stats['q3']}<extra></extra>"
            )
        )

    fig.update_yaxes(title="Pixel Intensity (0–255)", range=[0, 255])
    fig.update_xaxes(title="Emotion Category")
    _apply_dark_theme(fig, title="Pixel Intensity Dispersion by Emotion", height=320)
    return fig

# ==============================================================================
# TAB 3: MODEL EVALUATION & PERFORMANCE ANALYTICS
# ==============================================================================

def build_confusion_matrix(cm_data: list, labels: list, normalize: bool = False) -> go.Figure:
    """
    Interactive annotated confusion matrix with values inside every cell.
    Supports toggle between raw counts and normalized percentages.
    """
    cm_arr = np.array(cm_data)
    
    if normalize:
        row_sums = cm_arr.sum(axis=1, keepdims=True)
        # Avoid division by zero
        row_sums[row_sums == 0] = 1
        z_vals = (cm_arr / row_sums) * 100.0
        text_template = "%{z:.1f}%"
        z_title = "Recall (%)"
    else:
        z_vals = cm_arr
        text_template = "%{z:,}"
        z_title = "Count"

    fig = go.Figure(
        data=go.Heatmap(
            z=z_vals,
            x=labels,
            y=labels,
            colorscale=[
                [0.0, "#0B0F19"],
                [0.2, "#1E293B"],
                [0.5, "#1E40AF"],
                [0.8, "#3B82F6"],
                [1.0, "#60A5FA"]
            ],
            text=np.round(z_vals, 1 if normalize else 0),
            texttemplate=text_template,
            textfont=dict(size=11, color="#FFFFFF", family="Segoe UI"),
            colorbar=dict(
                title=dict(text=z_title, font=dict(color="#E5E7EB", size=11)),
                tickfont=dict(color="#9CA3AF", size=10),
                thickness=12,
                len=0.85
            ),
            hovertemplate="<b>True</b>: %{y}<br><b>Predicted</b>: %{x}<br><b>Value</b>: " + text_template + "<extra></extra>"
        )
    )

    fig.update_xaxes(title="Predicted Emotion Class", side="bottom")
    fig.update_yaxes(title="True Emotion Class", autorange="reversed")
    mode_text = "Normalized (%)" if normalize else "Raw Counts"
    _apply_dark_theme(fig, title=f"FER-2013 Confusion Matrix ({mode_text})", height=360)
    return fig

def build_per_class_metrics_bar(metrics: dict, selected_emotions: list = None) -> go.Figure:
    """
    Grouped bar chart comparing Precision, Recall, and F1-score with multi-select emotion filtering.
    """
    all_emotions = list(metrics.keys())
    emotions = selected_emotions if selected_emotions else all_emotions
    # Filter valid
    emotions = [e for e in emotions if e in metrics]

    precisions = [metrics[e]["precision"] * 100 for e in emotions]
    recalls = [metrics[e]["recall"] * 100 for e in emotions]
    f1_scores = [metrics[e]["f1_score"] * 100 for e in emotions]

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            name="Precision",
            x=emotions,
            y=precisions,
            marker=dict(color="#3B82F6", cornerradius=3),
            hovertemplate="<b>%{x}</b> (Precision): %{y:.1f}%<extra></extra>"
        )
    )
    fig.add_trace(
        go.Bar(
            name="Recall",
            x=emotions,
            y=recalls,
            marker=dict(color="#10B981", cornerradius=3),
            hovertemplate="<b>%{x}</b> (Recall): %{y:.1f}%<extra></extra>"
        )
    )
    fig.add_trace(
        go.Bar(
            name="F1-Score",
            x=emotions,
            y=f1_scores,
            marker=dict(color="#8B5CF6", cornerradius=3),
            hovertemplate="<b>%{x}</b> (F1-Score): %{y:.1f}%<extra></extra>"
        )
    )

    fig.update_layout(barmode="group")
    fig.update_yaxes(title="Score (%)", range=[0, 105])
    fig.update_xaxes(title="Emotion Category")
    _apply_dark_theme(fig, title="Per-Class Performance Metrics (Precision / Recall / F1)", height=360, show_legend=True)
    fig.update_layout(
        legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.25)
    )
    return fig

def build_confidence_dispersion_box(conf_data: dict) -> go.Figure:
    """
    Boxplot comparing confidence distribution for Correct vs. Misclassified predictions.
    Exposes model calibration and overconfident classification errors.
    """
    fig = go.Figure()

    correct_samples = conf_data.get("correct", {}).get("samples", [85.0]*100)
    incorrect_samples = conf_data.get("incorrect", {}).get("samples", [52.0]*100)

    fig.add_trace(
        go.Box(
            y=correct_samples,
            name="Correct Predictions",
            marker=dict(color="#10B981"),
            boxpoints="outliers",
            jitter=0.3,
            fillcolor="rgba(16, 185, 129, 0.2)",
            line=dict(color="#10B981", width=1.5),
            hovertemplate="<b>Correct</b><br>Confidence: %{y:.1f}%<extra></extra>"
        )
    )

    fig.add_trace(
        go.Box(
            y=incorrect_samples,
            name="Misclassified Errors",
            marker=dict(color="#EF4444"),
            boxpoints="outliers",
            jitter=0.3,
            fillcolor="rgba(239, 68, 68, 0.2)",
            line=dict(color="#EF4444", width=1.5),
            hovertemplate="<b>Misclassified</b><br>Confidence: %{y:.1f}%<extra></extra>"
        )
    )

    fig.update_yaxes(title="Prediction Confidence (%)", range=[0, 105])
    _apply_dark_theme(fig, title="Confidence Dispersion: Correct vs. Misclassified", height=350, show_legend=True)
    fig.update_layout(
        legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.2)
    )
    return fig

def build_feature_projection_3d(pca_data: dict) -> go.Figure:
    """
    Interactive rotatable 3D scatter plot of latent feature space (PCA/t-SNE) across the 7 emotions.
    """
    fig = go.Figure()

    emotions = list(EMOTION_COLORS.keys())
    x_all = np.array(pca_data.get("x", []))
    y_all = np.array(pca_data.get("y", []))
    z_all = np.array(pca_data.get("z", []))
    emo_all = np.array(pca_data.get("emotion", []))
    conf_all = np.array(pca_data.get("confidence", []))
    stat_all = np.array(pca_data.get("prediction_status", []))

    for emotion in emotions:
        mask = (emo_all == emotion)
        if not np.any(mask):
            continue

        color = EMOTION_COLORS.get(emotion, "#3B82F6")
        fig.add_trace(
            go.Scatter3d(
                x=x_all[mask],
                y=y_all[mask],
                z=z_all[mask],
                name=emotion,
                mode="markers",
                marker=dict(
                    size=4.5,
                    color=color,
                    opacity=0.8,
                    line=dict(color="rgba(255, 255, 255, 0.2)", width=0.5)
                ),
                customdata=np.stack((conf_all[mask], stat_all[mask]), axis=-1),
                hovertemplate=(
                    f"<b>Class: {emotion}</b><br>"
                    "PCA-1: %{x:.2f}<br>PCA-2: %{y:.2f}<br>PCA-3: %{z:.2f}<br>"
                    "Confidence: %{customdata[0]:.1f}%<br>"
                    "Status: %{customdata[1]}<extra></extra>"
                )
            )
        )

    fig.update_layout(
        scene=dict(
            xaxis=dict(
                title="PCA Axis 1",
                backgroundcolor="rgba(0,0,0,0)",
                gridcolor="#1F2937",
                showbackground=False,
                zerolinecolor="#374151"
            ),
            yaxis=dict(
                title="PCA Axis 2",
                backgroundcolor="rgba(0,0,0,0)",
                gridcolor="#1F2937",
                showbackground=False,
                zerolinecolor="#374151"
            ),
            zaxis=dict(
                title="PCA Axis 3",
                backgroundcolor="rgba(0,0,0,0)",
                gridcolor="#1F2937",
                showbackground=False,
                zerolinecolor="#374151"
            ),
            bgcolor="rgba(0,0,0,0)"
        )
    )
    _apply_dark_theme(fig, title="Latent Feature Space Projection (3D PCA)", height=350, show_legend=True)
    fig.update_layout(
        legend=dict(
            orientation="v",
            x=0.02,
            y=0.98,
            bgcolor="rgba(19, 26, 42, 0.7)"
        )
    )
    return fig
