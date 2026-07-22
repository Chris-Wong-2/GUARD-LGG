import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score


SELECTED_FEATURES = [
    "Age",
    "Residualtumor",
    "original_ngtdm_Strength_CE-T1",
    "wavelet-LLH_firstorder_RobustMeanAbsoluteDeviation_T2",
    "wavelet-LLH_glcm_ClusterProminence_T2",
    "original_ngtdm_Busyness_CE-T1",
    "wavelet-LLH_firstorder_Variance_CE",
    "wavelet-LLH_firstorder_RootMeanSquared_CE",
    "wavelet-LLH_glcm_Autocorrelation_T2",
    "original_gldm_SmallDependenceLowGrayLevelEmphasis_CE-T1",
    "log-sigma-5-0-mm-3D_gldm_DependenceEntropy_T1",
    "original_gldm_SmallDependenceHighGrayLevelEmphasis_CE-T1",
    "log-sigma-5-0-mm-3D_glszm_ZoneVariance_T1",
    "wavelet-LLH_firstorder_RootMeanSquared_T2",
    "log-sigma-5-0-mm-3D_glszm_ZoneVariance_CE",
    "log-sigma-5-0-mm-3D_glszm_ZonePercentage_T1",
    "wavelet-LLH_glszm_GrayLevelNonUniformityNormalized_CE",
    "log-sigma-5-0-mm-3D_glszm_ZonePercentage_CE",
    "wavelet-LLH_glrlm_ShortRunLowGrayLevelEmphasis_CE",
    "wavelet-LLH_glrlm_RunVariance_CE",
    "log-sigma-5-0-mm-3D_ngtdm_Contrast_T2",
    "wavelet-LLH_gldm_DependenceNonUniformity_T2",
    "wavelet-LLH_glszm_LargeAreaEmphasis_T2",
]


def parse_dataset_argument(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError(
            "Dataset must use the format NAME=FILE_PATH"
        )

    name, file_path = value.split("=", 1)
    name = name.strip()
    path = Path(file_path.strip()).resolve()

    if not name:
        raise argparse.ArgumentTypeError("Dataset name cannot be empty")

    if not path.is_file():
        raise argparse.ArgumentTypeError(f"Dataset does not exist: {path}")

    return name, path


def load_dataset(
    file_path: Path,
    label_column: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series | None]:
    data = pd.read_excel(file_path)
    missing_columns = [
        column for column in SELECTED_FEATURES if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing columns in {file_path.name}: {missing_columns}")

    features = data[SELECTED_FEATURES].copy()

    if features.isnull().any().any():
        raise ValueError(f"Feature data contain missing values: {file_path}")

    labels = data[label_column].copy() if label_column in data.columns else None

    if labels is not None and labels.isnull().any():
        raise ValueError(f"Labels contain missing values: {file_path}")

    return data, features, labels


def safe_divide(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else float("nan")


def calculate_metrics(
    dataset_name: str,
    labels: pd.Series,
    predictions,
    probabilities,
) -> dict[str, float | str]:
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    true_negative, false_positive, false_negative, true_positive = matrix.ravel()

    return {
        "Dataset": dataset_name,
        "AUC": roc_auc_score(labels, probabilities),
        "Accuracy": accuracy_score(labels, predictions),
        "Sensitivity": safe_divide(true_positive, true_positive + false_negative),
        "Specificity": safe_divide(true_negative, true_negative + false_positive),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--dataset",
        action="append",
        required=True,
        type=parse_dataset_argument,
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--id-column")
    args = parser.parse_args()

    model_path = Path(args.model).resolve()

    if not model_path.is_file():
        raise FileNotFoundError(f"Model does not exist: {model_path}")

    output_directory = Path(args.output_dir).resolve()
    output_directory.mkdir(parents=True, exist_ok=True)

    model = joblib.load(model_path)
    metric_records = []

    for dataset_name, dataset_path in args.dataset:
        data, features, labels = load_dataset(
            dataset_path,
            args.label_column,
        )

        predictions = model.predict(features)
        probabilities = model.predict_proba(features)[:, 1]

        result = pd.DataFrame(
            {
                "Prediction": predictions,
                "Probability": probabilities,
            }
        )

        if args.id_column:
            if args.id_column not in data.columns:
                raise ValueError(
                    f"ID column '{args.id_column}' is missing in {dataset_path.name}"
                )
            result.insert(0, args.id_column, data[args.id_column].values)

        if labels is not None:
            result.insert(
                1 if args.id_column else 0,
                args.label_column,
                labels.values,
            )
            metric_records.append(
                calculate_metrics(
                    dataset_name,
                    labels,
                    predictions,
                    probabilities,
                )
            )

        safe_name = "".join(
            character if character.isalnum() or character in "-_" else "_"
            for character in dataset_name
        )

        result.to_excel(
            output_directory / f"{safe_name}_predictions.xlsx",
            index=False,
        )

        print(f"Processed: {dataset_name}")

    if metric_records:
        metrics = pd.DataFrame(metric_records)
        metrics.to_excel(
            output_directory / "hybrid_xgboost_evaluation.xlsx",
            index=False,
        )
        print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
