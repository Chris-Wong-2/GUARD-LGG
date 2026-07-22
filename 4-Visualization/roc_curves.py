import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_curve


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


def compute_midrank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    sorted_values = values[order]
    ranks = np.zeros(len(values), dtype=float)
    index = 0

    while index < len(values):
        next_index = index

        while (
            next_index < len(values)
            and sorted_values[next_index] == sorted_values[index]
        ):
            next_index += 1

        ranks[index:next_index] = 0.5 * (index + next_index - 1) + 1
        index = next_index

    result = np.empty(len(values), dtype=float)
    result[order] = ranks
    return result


def fast_delong(
    predictions_sorted_transposed: np.ndarray,
    positive_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    negative_count = predictions_sorted_transposed.shape[1] - positive_count
    positive_examples = predictions_sorted_transposed[:, :positive_count]
    negative_examples = predictions_sorted_transposed[:, positive_count:]
    classifier_count = predictions_sorted_transposed.shape[0]

    positive_ranks = np.empty((classifier_count, positive_count))
    negative_ranks = np.empty((classifier_count, negative_count))
    all_ranks = np.empty(
        (classifier_count, positive_count + negative_count)
    )

    for index in range(classifier_count):
        positive_ranks[index] = compute_midrank(positive_examples[index])
        negative_ranks[index] = compute_midrank(negative_examples[index])
        all_ranks[index] = compute_midrank(
            predictions_sorted_transposed[index]
        )

    aucs = (
        all_ranks[:, :positive_count].sum(axis=1)
        / positive_count
        / negative_count
        - (positive_count + 1.0) / 2.0 / negative_count
    )

    v01 = (
        all_ranks[:, :positive_count] - positive_ranks
    ) / negative_count
    v10 = 1.0 - (
        all_ranks[:, positive_count:] - negative_ranks
    ) / positive_count

    positive_covariance = np.atleast_2d(np.cov(v01))
    negative_covariance = np.atleast_2d(np.cov(v10))
    covariance = (
        positive_covariance / positive_count
        + negative_covariance / negative_count
    )

    return aucs, covariance


def delong_auc_ci(
    labels: np.ndarray,
    probabilities: np.ndarray,
    confidence_level: float,
) -> tuple[float, float, float]:
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities)

    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("Labels must contain both 0 and 1")

    order = np.argsort(-labels)
    sorted_labels = labels[order]
    sorted_probabilities = probabilities[order]
    positive_count = int(sorted_labels.sum())

    aucs, covariance = fast_delong(
        sorted_probabilities[np.newaxis, :],
        positive_count,
    )

    auc = float(aucs[0])
    variance = max(float(covariance[0, 0]), 0.0)
    standard_error = np.sqrt(variance)
    z_value = stats.norm.ppf(
        1 - (1 - confidence_level) / 2
    )

    lower = max(0.0, auc - z_value * standard_error)
    upper = min(1.0, auc + z_value * standard_error)
    return auc, lower, upper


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

    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError(
            f"Probabilities must be between 0 and 1: {file_path}"
        )

    return labels, probabilities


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
    parser.add_argument("--confidence-level", type=float, default=0.95)
    parser.add_argument("--font-family", default="Arial")
    parser.add_argument("--title", default="ROC Curves")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    if not 0 < args.confidence_level < 1:
        raise ValueError("Confidence level must be between 0 and 1")

    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams["font.family"] = args.font_family
    plt.figure(figsize=(8, 8))

    result_records = []

    for index, (dataset_name, dataset_path) in enumerate(args.dataset):
        labels, probabilities = load_prediction_data(
            dataset_path,
            args.label_column,
            args.probability_column,
        )
        false_positive_rate, true_positive_rate, _ = roc_curve(
            labels,
            probabilities,
        )
        auc, lower, upper = delong_auc_ci(
            labels,
            probabilities,
            args.confidence_level,
        )
        color = DEFAULT_COLORS[index % len(DEFAULT_COLORS)]

        plt.plot(
            false_positive_rate,
            true_positive_rate,
            linewidth=3,
            color=color,
            label=(
                f"{dataset_name} AUC = {auc:.3f} "
                f"(95% CI: {lower:.3f}-{upper:.3f})"
            ),
        )

        result_records.append(
            {
                "Dataset": dataset_name,
                "AUC": auc,
                "CI Lower": lower,
                "CI Upper": upper,
            }
        )

    plt.plot([0, 1], [0, 1], "k--", linewidth=1.5)
    plt.xlim(-0.02, 1.02)
    plt.ylim(-0.02, 1.02)
    plt.xlabel("1-Specificity", fontsize=18)
    plt.ylabel("Sensitivity", fontsize=18)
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

    result_path = output_path.with_name(
        f"{output_path.stem}_metrics.csv"
    )
    pd.DataFrame(result_records).to_csv(result_path, index=False)

    if args.show:
        plt.show()
    else:
        plt.close()

    print(f"ROC figure: {output_path}")
    print(f"ROC metrics: {result_path}")


if __name__ == "__main__":
    main()
