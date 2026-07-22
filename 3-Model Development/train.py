import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from scipy.stats import loguniform, randint
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from xgboost import XGBClassifier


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


def load_dataset(file_path: str, label_column: str) -> tuple[pd.DataFrame, pd.Series]:
    path = Path(file_path).resolve()

    if not path.is_file():
        raise FileNotFoundError(f"Dataset does not exist: {path}")

    data = pd.read_excel(path)

    required_columns = [label_column, *SELECTED_FEATURES]
    missing_columns = [column for column in required_columns if column not in data.columns]

    if missing_columns:
        raise ValueError(f"Missing columns in {path.name}: {missing_columns}")

    features = data[SELECTED_FEATURES].copy()
    labels = data[label_column].copy()

    if features.isnull().any().any():
        raise ValueError(f"Feature data contain missing values: {path}")

    if labels.isnull().any():
        raise ValueError(f"Labels contain missing values: {path}")

    return features, labels


def build_search(
    random_state: int,
    cv_splits: int,
    n_iter: int,
    n_jobs: int,
) -> RandomizedSearchCV:
    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=1,
        tree_method="hist",
    )

    pipeline = Pipeline(
        steps=[
            ("smote", SMOTE(random_state=random_state)),
            ("model", model),
        ]
    )

    decimal_range = np.round(np.arange(0.10, 1.001, 0.01), 2).tolist()

    parameter_distributions = {
        "model__n_estimators": randint(50, 601),
        "model__max_depth": randint(2, 21),
        "model__learning_rate": loguniform(0.001, 10.0),
        "model__subsample": decimal_range,
        "model__colsample_bytree": decimal_range,
        "model__min_child_weight": randint(1, 11),
    }

    cross_validation = StratifiedKFold(
        n_splits=cv_splits,
        shuffle=True,
        random_state=random_state,
    )

    return RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=parameter_distributions,
        n_iter=n_iter,
        scoring="roc_auc",
        n_jobs=n_jobs,
        cv=cross_validation,
        refit=True,
        random_state=random_state,
        verbose=2,
        return_train_score=False,
        error_score="raise",
    )


def safe_divide(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else float("nan")


def evaluate_dataset(
    model: Pipeline,
    dataset_name: str,
    features: pd.DataFrame,
    labels: pd.Series,
) -> dict[str, float | str]:
    predictions = model.predict(features)
    probabilities = model.predict_proba(features)[:, 1]
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    true_negative, false_positive, false_negative, true_positive = matrix.ravel()

    return {
        "Dataset": dataset_name,
        "AUC": roc_auc_score(labels, probabilities),
        "Accuracy": accuracy_score(labels, predictions),
        "Sensitivity": safe_divide(true_positive, true_positive + false_negative),
        "Specificity": safe_divide(true_negative, true_negative + false_positive),
    }


def make_json_serializable(value):
    if isinstance(value, dict):
        return {key: make_json_serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [make_json_serializable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--external", required=True)
    parser.add_argument("--prospective", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--n-iter", type=int, default=10000)
    parser.add_argument("--cv-splits", type=int, default=10)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    output_directory = Path(args.output_dir).resolve()
    output_directory.mkdir(parents=True, exist_ok=True)

    training_features, training_labels = load_dataset(args.train, args.label_column)
    test_features, test_labels = load_dataset(args.test, args.label_column)
    external_features, external_labels = load_dataset(args.external, args.label_column)
    prospective_features, prospective_labels = load_dataset(
        args.prospective,
        args.label_column,
    )

    search = build_search(
        random_state=args.random_state,
        cv_splits=args.cv_splits,
        n_iter=args.n_iter,
        n_jobs=args.n_jobs,
    )
    search.fit(training_features, training_labels)

    best_model = search.best_estimator_

    metrics = pd.DataFrame(
        [
            evaluate_dataset(best_model, "Test", test_features, test_labels),
            evaluate_dataset(
                best_model,
                "External",
                external_features,
                external_labels,
            ),
            evaluate_dataset(
                best_model,
                "Prospective",
                prospective_features,
                prospective_labels,
            ),
        ]
    )

    best_parameters = {
        key.removeprefix("model__"): value
        for key, value in search.best_params_.items()
    }

    joblib.dump(best_model, output_directory / "best_hybrid_xgboost_model.pkl")

    with (output_directory / "best_hybrid_xgboost_params.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            make_json_serializable(best_parameters),
            file,
            indent=2,
            ensure_ascii=False,
        )

    metrics.to_excel(
        output_directory / "hybrid_xgboost_evaluation.xlsx",
        index=False,
    )

    cv_results = pd.DataFrame(search.cv_results_).sort_values(
        "rank_test_score"
    )
    cv_results.to_csv(
        output_directory / "hybrid_xgboost_search_results.csv",
        index=False,
    )

    print(f"Best cross-validation AUC: {search.best_score_:.6f}")
    print(json.dumps(make_json_serializable(best_parameters), indent=2))
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
