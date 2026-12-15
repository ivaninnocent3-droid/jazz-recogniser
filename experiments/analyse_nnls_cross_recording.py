
from pathlib import Path

import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    brier_score_loss,
    log_loss,
)

from jazz_recogniser.audio.nnls_temporal import (
    extract_nnls_temporal_evidence,
)


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

TRAIN_FILES = [
    Path("data/audio/autumn_leaves_1.wav"),
    Path("data/audio/autumn_leaves_2.wav"),
    Path("data/audio/autumn_leaves_3.wav"),
    Path("data/audio/april_in_paris_1.wav"),
    Path("data/audio/april_in_paris_2.wav"),
]

TEST_FILES = [
    Path("data/audio/blue_bossa_1.wav"),
    Path("data/audio/blue_bossa_2.wav"),
]

THRESHOLDS = [0.02, 0.05]

HISTORY_FRAMES = 3
PREDICTION_FRAMES = 3


# ---------------------------------------------------------
# Dataset construction
# ---------------------------------------------------------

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

        # Previous three frames.
        history = strengths[
            frame - HISTORY_FRAMES:frame
        ]

        history_mean = np.mean(history, axis=0)

        # Previous three frames plus current frame.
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

        # Predict whether the pitch remains active
        # three frames into the future.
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


# ---------------------------------------------------------
# Model evaluation
# ---------------------------------------------------------

def evaluate_model(
    name,
    train_x,
    train_y,
    test_x,
    test_y,
    train_weights,
    feature_indices,
):
    selected_train_x = train_x[:, feature_indices]
    selected_test_x = test_x[:, feature_indices]

    # Fit scaling on training data only.
    scaler = StandardScaler()

    scaler.fit(
        selected_train_x,
        sample_weight=train_weights,
    )

    scaled_train_x = scaler.transform(selected_train_x)
    scaled_test_x = scaler.transform(selected_test_x)

    model = LogisticRegression(
        max_iter=2000,
    )

    model.fit(
        scaled_train_x,
        train_y,
        sample_weight=train_weights,
    )

    probabilities = model.predict_proba(
        scaled_test_x
    )[:, 1]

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


# ---------------------------------------------------------
# Experiment
# ---------------------------------------------------------

def run_experiment(
    train_datasets,
    test_dataset,
    threshold,
):
    train_features = []
    train_labels = []
    training_counts = []

    for features, labels in train_datasets:
        train_features.append(features)
        train_labels.append(labels)
        training_counts.append(len(labels))

    train_x = np.concatenate(train_features)
    train_y = np.concatenate(train_labels)

    test_x, test_y = test_dataset

    # Give each training recording equal total weight.
    #
    # This prevents the longer recording from dominating
    # simply because it contains more observations.
    total_training_samples = len(train_y)
    train_weights = np.concatenate([
        np.full(
            count,
            total_training_samples / (
                len(training_counts) * count
            ),
        )
        for count in training_counts
    ])

    print("\n" + "=" * 75)
    print(f"ACTIVITY THRESHOLD: {threshold * 100:.0f}%")
    print("=" * 75)

    for i, count in enumerate(training_counts):
        print(
            f"Training recording {i + 1}: "
            f"{count} observations"
        )

    print(f"Total training observations: {len(train_y)}")
    print(f"Testing observations:        {len(test_y)}")

    print(
        f"Training continuation rate: "
        f"{np.average(train_y, weights=train_weights):.2%}"
    )

    print(
        f"Testing continuation rate:  "
        f"{np.mean(test_y):.2%}"
    )

    print("\nModels:")

    evaluate_model(
        "1. Current strength",
        train_x,
        train_y,
        test_x,
        test_y,
        train_weights,
        [0],
    )

    evaluate_model(
        "2. Strength + historical average",
        train_x,
        train_y,
        test_x,
        test_y,
        train_weights,
        [0, 1],
    )

    evaluate_model(
        "3. Strength + history + trend",
        train_x,
        train_y,
        test_x,
        test_y,
        train_weights,
        [0, 1, 2],
    )


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------


def main():
    print("Extracting training recordings...")

    train_evidence = []

    for audio_file in TRAIN_FILES:
        print(f"  Loading {audio_file.name}")

        _, evidence = extract_nnls_temporal_evidence(
            audio_file
        )

        train_evidence.append(evidence)

    print("\nExtracting unseen test recordings...")

    test_evidence = []

    for audio_file in TEST_FILES:
        print(f"  Loading {audio_file.name}")

        _, evidence = extract_nnls_temporal_evidence(
            audio_file
        )

        test_evidence.append(evidence)

    print("\nRecording information:")

    for audio_file, evidence in zip(
        TRAIN_FILES,
        train_evidence,
    ):
        print(
            f"  TRAIN {audio_file.name}: "
            f"{len(evidence.times)} frames"
        )

    for audio_file, evidence in zip(
        TEST_FILES,
        test_evidence,
    ):
        print(
            f"  TEST  {audio_file.name}: "
            f"{len(evidence.times)} frames"
        )

    print(
        f"\nFrame interval: "
        f"{test_evidence[0].frame_step_seconds:.4f}s"
    )

    print(
        f"Historical window: "
        f"{HISTORY_FRAMES * test_evidence[0].frame_step_seconds:.3f}s"
    )

    print(
        f"Prediction horizon: "
        f"{PREDICTION_FRAMES * test_evidence[0].frame_step_seconds:.3f}s"
    )

    for threshold in THRESHOLDS:
        print(
            f"\nBuilding training datasets "
            f"at {threshold * 100:.0f}% threshold..."
        )

        train_datasets = [
            build_dataset(evidence, threshold)
            for evidence in train_evidence
        ]

        for audio_file, evidence in zip(
            TEST_FILES,
            test_evidence,
        ):
            print(
                f"\nBuilding test dataset for "
                f"{audio_file.name}..."
            )

            test_dataset = build_dataset(
                evidence,
                threshold,
            )

            print(
                "\n"
                + "#" * 75
                + f"\nTEST RECORDING: {audio_file.name}"
                + "\n"
                + "#" * 75
            )

            run_experiment(
                train_datasets,
                test_dataset,
                threshold,
            )


if __name__ == "__main__":
    main()
