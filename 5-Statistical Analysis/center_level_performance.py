import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score


def wilson_ci(
    successes: int,
    total: int,
    confidence_level: float,
) -> tuple[float, float, float]:
    if total == 0:
        return np.nan, np.nan, np.nan

    estimate = successes / total
    alpha = 1 - confidence_level
    z_value = norm.ppf(1 - alpha / 2)
    denominator = 1 + z_value**2 / total
    center = (
        estimate + z_value**2 / (2 * total)
    ) / denominator
    half_width = (
        z_value
        * np.sqrt(
            estimate * (1 - estimate) / total
            + z_value**2 / (4 * total**2)
        )
        / denominator
    )

    return (
        estimate,
        max(0.0, center - half_width),
        min(1.0, center + half_width),
    )


def bootstrap_f1_ci(
    labels: np.ndarray,
    predictions: np.ndarray,
    n_bootstrap: int,
    confidence_level: float,
    random_state: int,
) -> tuple[float, float, float]:
    labels = np.asarray(labels, dtype=int)
    predictions = np.asarray(predictions, dtype=int)
    estimate = f1_score(labels, predictions, zero_division=0)
    positive_indices = np.where(labels == 1)[0]
    negative_indices = np.where(labels == 0)[0]
    random_generator = np.random.default_rng(random_state)
    bootstrap_values = []

    for _ in range(n_bootstrap):
        sampled_parts = []

        if len(positive_indices):
            sampled_parts.append(
                random_generator.choice(
                    positive_indices,
                    size=len(positive_indices),
                    replace=True,
                )
            )

        if len(negative_indices):
            sampled_parts.append(
                random_generator.choice(
                    negative_indices,
                    size=len(negative_indices),
                    replace=True,
                )
            )

        if not sampled_parts:
            continue

        sampled_indices = np.concatenate(sampled_parts)
        bootstrap_values.append(
            f1_score(
                labels[sampled_indices],
                predictions[sampled_indices],
                zero_division=0,
            )
        )

    if not bootstrap_values:
        return estimate, np.nan, np.nan

    alpha = 1 - confidence_level
    lower = np.percentile(bootstrap_values, 100 * alpha / 2)
    upper = np.percentile(bootstrap_values, 100 * (1 - alpha / 2))

    return estimate, lower, upper


def calculate_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    confidence_level: float,
    n_bootstrap: int,
    random_state: int,
) -> dict[str, object]:
    predictions = (probabilities >= threshold).astype(int)
    true_negative, false_positive, false_negative, true_positive = (
        confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    )

    auc_value = (
        roc_auc_score(labels, probabilities)
        if len(np.unique(labels)) == 2
        else np.nan
    )

    return {
        "N": len(labels),
        "Responder": int(np.sum(labels == 1)),
        "Non-responder": int(np.sum(labels == 0)),
        "TP": int(true_positive),
        "FP": int(false_positive),
        "TN": int(true_negative),
        "FN": int(false_negative),
        "AUC": auc_value,
        "Accuracy": wilson_ci(
            true_positive + true_negative,
            len(labels),
            confidence_level,
        ),
        "Sensitivity": wilson_ci(
            true_positive,
            true_positive + false_negative,
            confidence_level,
        ),
        "Specificity": wilson_ci(
            true_negative,
            true_negative + false_positive,
            confidence_level,
        ),
        "F1-score": bootstrap_f1_ci(
            labels,
            predictions,
            n_bootstrap,
            confidence_level,
            random_state,
        ),
        "PPV": wilson_ci(
            true_positive,
            true_positive + false_positive,
            confidence_level,
        ),
        "NPV": wilson_ci(
            true_negative,
            true_negative + false_negative,
            confidence_level,
        ),
    }


def format_metric(metric: tuple[float, float, float]) -> str:
    estimate, lower, upper = metric

    if any(pd.isna(value) for value in metric):
        return "NA"

    return f"{estimate:.3f} ({lower:.3f}–{upper:.3f})"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--center-column", default="Center")
    parser.add_argument("--label-column", default="True Label")
    parser.add_argument(
        "--probability-column",
        default="Predicted Probability for 1",
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--confidence-level", type=float, default=0.95)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--random-state", type=int, default=2026)
    args = parser.parse_args()

    if not 0 <= args.threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1")

    if not 0 < args.confidence_level < 1:
        raise ValueError("Confidence level must be between 0 and 1")

    if args.n_bootstrap < 1:
        raise ValueError("n-bootstrap must be at least 1")

    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve()

    if not input_path.is_file():
        raise FileNotFoundError(f"Input file does not exist: {input_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    data = pd.read_excel(input_path)
    required_columns = [
        args.center_column,
        args.label_column,
        args.probability_column,
    ]
    missing_columns = [
        column for column in required_columns if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns in {input_path.name}: {missing_columns}"
        )

    data = data.dropna(subset=required_columns).copy()
    data[args.label_column] = data[args.label_column].astype(int)
    data[args.probability_column] = data[
        args.probability_column
    ].astype(float)

    if np.any(
        (data[args.probability_column] < 0)
        | (data[args.probability_column] > 1)
    ):
        raise ValueError("Probabilities must be between 0 and 1")

    formatted_records = []
    detailed_records = []

    for center_index, (center, center_data) in enumerate(
        data.groupby(args.center_column, sort=False)
    ):
        labels = center_data[args.label_column].to_numpy()
        probabilities = center_data[
            args.probability_column
        ].to_numpy()
        metrics = calculate_metrics(
            labels,
            probabilities,
            args.threshold,
            args.confidence_level,
            args.n_bootstrap,
            args.random_state + center_index,
        )

        formatted_records.append(
            {
                "Center": center,
                "N": metrics["N"],
                "Responder": metrics["Responder"],
                "Non-responder": metrics["Non-responder"],
                "AUC": (
                    "NA"
                    if pd.isna(metrics["AUC"])
                    else f"{metrics['AUC']:.3f}"
                ),
                "Accuracy (95% CI)": format_metric(metrics["Accuracy"]),
                "Sensitivity (95% CI)": format_metric(
                    metrics["Sensitivity"]
                ),
                "Specificity (95% CI)": format_metric(
                    metrics["Specificity"]
                ),
                "F1-score (95% CI)": format_metric(metrics["F1-score"]),
                "PPV (95% CI)": format_metric(metrics["PPV"]),
                "NPV (95% CI)": format_metric(metrics["NPV"]),
            }
        )

        detailed_row = {
            "Center": center,
            "N": metrics["N"],
            "Responder": metrics["Responder"],
            "Non-responder": metrics["Non-responder"],
            "TP": metrics["TP"],
            "FP": metrics["FP"],
            "TN": metrics["TN"],
            "FN": metrics["FN"],
            "AUC": metrics["AUC"],
        }

        for metric_name in [
            "Accuracy",
            "Sensitivity",
            "Specificity",
            "F1-score",
            "PPV",
            "NPV",
        ]:
            estimate, lower, upper = metrics[metric_name]
            detailed_row[metric_name] = estimate
            detailed_row[f"{metric_name}_CI_lower"] = lower
            detailed_row[f"{metric_name}_CI_upper"] = upper

        detailed_records.append(detailed_row)

    formatted_dataframe = pd.DataFrame(formatted_records)
    detailed_dataframe = pd.DataFrame(detailed_records)

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        formatted_dataframe.to_excel(
            writer,
            sheet_name="Formatted table",
            index=False,
        )
        detailed_dataframe.to_excel(
            writer,
            sheet_name="Detailed results",
            index=False,
        )

    print(formatted_dataframe.to_string(index=False))
    print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()
