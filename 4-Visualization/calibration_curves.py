import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss


DEFAULT_COLORS = [
    "#051070",
    "#7DABCF",
    "#3E815E",
    "#A95A62",
]


def parse_dataset(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Dataset must use NAME=FILE_PATH")

    name, file_path = value.split("=", 1)
    name = name.strip()
    path = Path(file_path.strip()).resolve()

    if not name:
        raise argparse.ArgumentTypeError("Dataset name cannot be empty")

    if not path.is_file():
        raise argparse.ArgumentTypeError(f"Dataset does not exist: {path}")

    return name, path


def load_prediction_data(
    file_path: Path,
    label_column: str,
    probability_column: str,
) -> tuple[np.ndarray, np.ndarray]:
    data = pd.read_excel(file_path)
    missing_columns = [
        column
        for column in [label_column, probability_column]
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns in {file_path.name}: {missing_columns}"
        )

    subset = data[[label_column, probability_column]]

    if subset.isnull().any().any():
        raise ValueError(f"Missing values found in {file_path}")

    labels = subset[label_column].to_numpy()
    probabilities = subset[probability_column].to_numpy(dtype=float)

    if set(np.unique(labels)) != {0, 1}:
        raise ValueError(
            f"Labels must contain both 0 and 1: {file_path}"
        )

    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError(
            f"Probabilities must be between 0 and 1: {file_path}"
        )

    return labels, probabilities


def calibration_statistics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    n_bins: int,
) -> tuple[np.ndarray, np.ndarray]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(
        np.digitize(probabilities, edges[1:-1], right=False),
        0,
        n_bins - 1,
    )
    predicted = np.full(n_bins, np.nan)
    observed = np.full(n_bins, np.nan)

    for bin_index in range(n_bins):
        mask = bin_ids == bin_index

        if np.any(mask):
            predicted[bin_index] = probabilities[mask].mean()
            observed[bin_index] = labels[mask].mean()

    return predicted, observed


def bootstrap_calibration(
    labels: np.ndarray,
    probabilities: np.ndarray,
    n_bins: int,
    n_bootstrap: int,
    confidence_level: float,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    predicted, observed = calibration_statistics(
        labels,
        probabilities,
        n_bins,
    )
    rng = np.random.default_rng(random_state)
    bootstrap_observed = np.full((n_bootstrap, n_bins), np.nan)
    sample_count = len(labels)

    for bootstrap_index in range(n_bootstrap):
        indices = rng.integers(0, sample_count, sample_count)
        _, sampled_observed = calibration_statistics(
            labels[indices],
            probabilities[indices],
            n_bins,
        )
        bootstrap_observed[bootstrap_index] = sampled_observed

    alpha = 1 - confidence_level

    with np.errstate(all="ignore"):
        lower = np.nanquantile(
            bootstrap_observed,
            alpha / 2,
            axis=0,
        )
        upper = np.nanquantile(
            bootstrap_observed,
            1 - alpha / 2,
            axis=0,
        )

    return predicted, observed, lower, upper


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        action="append",
        required=True,
        type=parse_dataset,
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--probability-column", default="Probability")
    parser.add_argument("--n-bins", type=int, default=5)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--confidence-level", type=float, default=0.95)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--font-family", default="Arial")
    parser.add_argument("--title", default="Calibration Curves")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    if args.n_bins < 2:
        raise ValueError("n-bins must be at least 2")

    if args.n_bootstrap < 1:
        raise ValueError("n-bootstrap must be at least 1")

    if not 0 < args.confidence_level < 1:
        raise ValueError("Confidence level must be between 0 and 1")

    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams["font.family"] = args.font_family
    plt.figure(figsize=(8, 8))

    metric_records = []
    calibration_records = []

    for index, (dataset_name, dataset_path) in enumerate(args.dataset):
        labels, probabilities = load_prediction_data(
            dataset_path,
            args.label_column,
            args.probability_column,
        )
        predicted, observed, lower, upper = bootstrap_calibration(
            labels,
            probabilities,
            args.n_bins,
            args.n_bootstrap,
            args.confidence_level,
            args.random_state + index,
        )
        valid = ~np.isnan(predicted) & ~np.isnan(observed)
        color = DEFAULT_COLORS[index % len(DEFAULT_COLORS)]
        brier_score = brier_score_loss(labels, probabilities)

        lower_error = observed[valid] - lower[valid]
        upper_error = upper[valid] - observed[valid]
        y_error = np.vstack(
            [
                np.maximum(lower_error, 0),
                np.maximum(upper_error, 0),
            ]
        )

        plt.errorbar(
            predicted[valid],
            observed[valid],
            yerr=y_error,
            fmt="o-",
            color=color,
            linewidth=3,
            capsize=4,
            label=f"{dataset_name} (Brier={brier_score:.3f})",
        )

        metric_records.append(
            {
                "Dataset": dataset_name,
                "Brier Score": brier_score,
            }
        )

        for bin_index in np.where(valid)[0]:
            calibration_records.append(
                {
                    "Dataset": dataset_name,
                    "Bin": int(bin_index + 1),
                    "Mean Predicted Probability": predicted[bin_index],
                    "Observed Frequency": observed[bin_index],
                    "CI Lower": lower[bin_index],
                    "CI Upper": upper[bin_index],
                }
            )

    plt.plot([0, 1], [0, 1], "k--", linewidth=1.5)
    plt.xlim(-0.02, 1.02)
    plt.ylim(-0.02, 1.02)
    plt.xlabel("Predicted Probability", fontsize=18)
    plt.ylabel("Observed Frequency", fontsize=18)
    plt.title(args.title, fontsize=18)
    plt.legend(loc="lower right", prop={"size": 14})
    plt.tick_params(
        axis="both",
        which="both",
        bottom=False,
        left=False,
    )
    plt.xticks(fontsize=16)
    plt.yticks(fontsize=16)
    plt.tight_layout()
    plt.savefig(output_path, dpi=args.dpi, bbox_inches="tight")

    metrics_path = output_path.with_name(
        f"{output_path.stem}_metrics.csv"
    )
    points_path = output_path.with_name(
        f"{output_path.stem}_points.csv"
    )

    pd.DataFrame(metric_records).to_csv(metrics_path, index=False)
    pd.DataFrame(calibration_records).to_csv(points_path, index=False)

    if args.show:
        plt.show()
    else:
        plt.close()

    print(f"Calibration figure: {output_path}")
    print(f"Calibration metrics: {metrics_path}")
    print(f"Calibration points: {points_path}")


if __name__ == "__main__":
    main()
