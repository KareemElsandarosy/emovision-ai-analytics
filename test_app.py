"""
test_app.py
-----------
Comprehensive integration and unit verification test suite for EmoVision AI.
Tests inference utilities, benchmark generators, chart builders, and Dash layout.
"""

import os
import sys
import numpy as np

def run_tests():
    print("=" * 60)
    print("RUNNING EMOVISION AI VERIFICATION TESTS")
    print("=" * 60)

    # Test 1: prepare_eval.py
    print("\n[TEST 1] Testing benchmark evaluation generator...")
    import prepare_eval
    eval_results = prepare_eval.ensure_eval_results_exist("data/eval_results.json")
    assert os.path.exists("data/eval_results.json"), "eval_results.json must exist!"
    assert "kpis" in eval_results, "kpis missing in eval_results"
    assert "confusion_matrix" in eval_results, "confusion_matrix missing in eval_results"
    assert "per_class_metrics" in eval_results, "per_class_metrics missing in eval_results"
    assert "pca_projection_3d" in eval_results, "pca_projection_3d missing in eval_results"
    print("  -> Accuracy:", eval_results["kpis"]["accuracy"], "%")
    print("  -> Macro F1:", eval_results["kpis"]["macro_f1"])
    print("  [PASSED] prepare_eval.py generated valid benchmark data.")

    # Test 2: charts.py
    print("\n[TEST 2] Testing Plotly chart builders in charts.py...")
    import charts
    dummy_emotions = {"Angry": 10.0, "Disgust": 2.0, "Fear": 5.0, "Happy": 75.0, "Sad": 3.0, "Surprise": 4.0, "Neutral": 1.0}

    fig_bar = charts.build_emotion_horizontal_bar(dummy_emotions, threshold=20.0)
    assert fig_bar is not None and len(fig_bar.data) > 0, "Horizontal bar chart failed"

    fig_radar = charts.build_emotion_radar(dummy_emotions)
    assert fig_radar is not None and len(fig_radar.data) > 0, "Radar chart failed"

    fig_rgb = charts.build_rgb_histogram({"r": [10]*256, "g": [20]*256, "b": [30]*256})
    assert fig_rgb is not None and len(fig_rgb.data) == 3, "RGB histogram failed"

    fig_dist = charts.build_fer2013_distribution(scale_type="linear")
    assert fig_dist is not None and len(fig_dist.data) > 0, "FER distribution failed"

    fig_cm = charts.build_confusion_matrix(eval_results["confusion_matrix"]["counts"], eval_results["confusion_matrix"]["labels"], normalize=True)
    assert fig_cm is not None and len(fig_cm.data) > 0, "Confusion matrix failed"

    fig_metrics = charts.build_per_class_metrics_bar(eval_results["per_class_metrics"])
    assert fig_metrics is not None and len(fig_metrics.data) == 3, "Per-class metrics failed"

    fig_conf = charts.build_confidence_dispersion_box(eval_results["confidence_dispersion"])
    assert fig_conf is not None and len(fig_conf.data) == 2, "Confidence dispersion failed"

    fig_3d = charts.build_feature_projection_3d(eval_results["pca_projection_3d"])
    assert fig_3d is not None and len(fig_3d.data) > 0, "3D PCA scatter failed"

    print("  [PASSED] All 8 Plotly figures built successfully without error.")

    # Test 3: model_utils.py & demo presets
    print("\n[TEST 3] Testing model_utils.py & demo presets...")
    import model_utils
    presets = model_utils.create_demo_presets()
    assert "Happy" in presets and "Surprise" in presets and "Neutral" in presets, "Demo presets missing"
    assert os.path.exists("assets/demo_samples/demo_happy.jpg"), "demo_happy.jpg not found"

    happy_b64 = presets["Happy"]
    bgr_img, pil_img = model_utils.decode_image(happy_b64)
    assert bgr_img is not None and bgr_img.shape[0] > 0, "Failed to decode demo image"

    stages = model_utils.preprocess_pipeline(bgr_img)
    assert "stage1_b64" in stages and "stage2_b64" in stages and "stage3_b64" in stages, "Preprocessing stages failed"
    assert len(stages["raw_pixels"]) == 48 * 48, "Stage 2 pixels shape mismatch"
    print("  [PASSED] Image decoding and preprocessing pipeline verified.")

    # Test 4: Dash App Layout
    print("\n[TEST 4] Testing Dash app layout and callbacks definition...")
    import app
    assert app.app.layout is not None, "Dash app layout is None"
    # Call a callback directly to verify logic
    thresh_str = app.update_threshold_display(35)
    assert thresh_str == "35%", f"Threshold callback output wrong: {thresh_str}"
    print("  [PASSED] Dash app layout initialized cleanly.")

    print("\n" + "=" * 60)
    print("ALL TESTS PASSED SUCCESSFULLY! (4/4)")
    print("=" * 60)

if __name__ == "__main__":
    run_tests()
