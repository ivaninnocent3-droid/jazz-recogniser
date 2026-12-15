from pathlib import Path

from jazz_recogniser.audio.nnls_temporal import (
    extract_nnls_temporal_evidence,
)

import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    brier_score_loss,
    log_loss,
)


TRAIN_AUDIO_FILE = Path("data/audio/autumn_leaves_3.wav")
TEST_AUDIO_FILE = Path("data/audio/autumn_leaves_2.wav")

THRESHOLDS = [0.02, 0.05]

HISTORY_FRAMES = 3
PREDICTION_FRAMES = 3

TRAIN_FRACTION = 0.60



def build_dataset(evidence, threshold):
    strengths = evidence.relative_strengths

    frame_count, pitch_count = strengths.shape

    features = []
    labels = []

    for frame in range(
        HISTORY_FRAMES,
        frame_count - PREDICTION_FRAMES,
    ):
        current = strengths[frame]

        active_mask = current >= threshold

        if not np.any(active_mask):
            continue

        # Historical average: previous frames only.
        history = strengths[
            frame - HISTORY_FRAMES:frame
        ]

        history_mean = np.mean(history, axis=0)

        # Trend: previous frames plus current frame.
        trend_window = strengths[
            frame - HISTORY_FRAMES:frame + 1
        ]

        time_axis = np.arange(
            -HISTORY_FRAMES,
            1,
            dtype=float,
        ) * evidence.frame_step_seconds

        trend = np.polyfit(
            time_axis,
            trend_window,
            1,
        )[0]

        # Target: is the pitch still active in the future?
        future = strengths[
            frame + PREDICTION_FRAMES
        ]

        target = future >= threshold

        current_features = np.column_stack([
            current,
            history_mean,
            trend,
        ])

        selected_indices = np.flatnonzero(active_mask)

        features.extend(
            current_features[selected_indices]
        )

        labels.extend(
            target[selected_indices].astype(int)
        )

    return (
        np.asarray(features),
        np.asarray(labels),
    )



def evaluate_model(name, train_x, train_y, test_x, test_y):
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=2000,
            class_weight=None,
        ),
    )

    model.fit(train_x, train_y)

    probabilities = model.predict_proba(test_x)[:, 1]
    predictions = probabilities >= 0.5

    print(f"\n{name}")

    print(
        f"  Accuracy:          "
        f"{accuracy_score(test_y, predictions):.3f}"
    )

    print(
        f"  Balanced accuracy: "
        f"{balanced_accuracy_score(test_y, predictions):.3f}"
    )

    print(
        f"  ROC AUC:           "
        f"{roc_auc_score(test_y, probabilities):.3f}"
    )

    print(
        f"  Brier score:       "
        f"{brier_score_loss(test_y, probabilities):.3f}"
    )

    print(
        f"  Log loss:          "
        f"{log_loss(test_y, probabilities, labels=[0, 1]):.3f}"
    )

    return model



def run_experiment(
    train_evidence,
    test_evidence,
    threshold,
    direction,
):
    train_x, train_y = build_dataset(
        train_evidence,
        threshold,
    )

    test_x, test_y = build_dataset(
        test_evidence,
        threshold,
    )

    print("\n" + "=" * 75)
    print(f"{direction}")
    print(f"ACTIVITY THRESHOLD: {threshold * 100:.0f}%")
    print("=" * 75)

    print(f"Training observations: {len(train_y)}")
    print(f"Testing observations:  {len(test_y)}")

    print(
        f"Training continuation rate: {np.mean(train_y):.2%}"
    )

    print(
        f"Testing continuation rate:  {np.mean(test_y):.2%}"
    )

    print("\nModels:")

    # Model 1: current strength only.
    evaluate_model(
        "1. Current strength",
        train_x[:, [0]],
        train_y,
        test_x[:, [0]],
        test_y,
    )

    # Model 2: current strength + historical average.
    evaluate_model(
        "2. Strength + historical average",
        train_x[:, [0, 1]],
        train_y,
        test_x[:, [0, 1]],
        test_y,
    )

    # Model 3: add recent trend.
    evaluate_model(
        "3. Strength + history + trend",
        train_x[:, [0, 1, 2]],
        train_y,
        test_x[:, [0, 1, 2]],
        test_y,
    )



def main():
    print("Extracting training recording...")
    _, train_evidence = extract_nnls_temporal_evidence(
        TRAIN_AUDIO_FILE
    )

    print("Extracting testing recording...")
    _, test_evidence = extract_nnls_temporal_evidence(
        TEST_AUDIO_FILE
    )

    print("\nRecording information:")
    print(
        f"Training frames: {len(train_evidence.times)}"
    )
    print(
        f"Testing frames:  {len(test_evidence.times)}"
    )
    print(
        f"Training frame interval: "
        f"{train_evidence.frame_step_seconds:.4f}s"
    )
    print(
        f"Testing frame interval: "
        f"{test_evidence.frame_step_seconds:.4f}s"
    )

    print(
        f"\nHistorical window: "
        f"{HISTORY_FRAMES * train_evidence.frame_step_seconds:.3f}s"
    )

    print(
        f"Prediction horizon: "
        f"{PREDICTION_FRAMES * train_evidence.frame_step_seconds:.3f}s"
    )

    # Direction A: train on recording 3, test on recording 2.
    for threshold in THRESHOLDS:
        run_experiment(
            train_evidence,
            test_evidence,
            threshold,
            "TRAIN: autumn_leaves_3.wav | TEST: autumn_leaves_2.wav",
        )

    # Direction B: train on recording 2, test on recording 3.
    for threshold in THRESHOLDS:
        run_experiment(
            test_evidence,
            train_evidence,
            threshold,
            "TRAIN: autumn_leaves_2.wav | TEST: autumn_leaves_3.wav",
        )


if __name__ == "__main__":
    main()

