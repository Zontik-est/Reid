"""Create the shared Forest Cover sample, or load it for subsequent work."""

import argparse
import json
from pathlib import Path
from datetime import date

import mlflow
import mlflow.sklearn
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_covtype
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
SAMPLE_PATH = Path(__file__).resolve().parent / "forest_sample.csv"


def class_counts(frame):
    """Return target counts ordered by class label."""
    return frame["Cover_Type"].value_counts().sort_index().to_dict()


def create_sample():
    """Download the full dataset and persist the reproducible shared sample."""
    df = fetch_covtype(as_frame=True).frame
    print(f"original shape: {df.shape}")
    print(f"original: {class_counts(df)}")
    sample, _ = train_test_split(
        df, train_size=50_000, random_state=RANDOM_STATE,
        stratify=df["Cover_Type"],
    )
    sample.to_csv(SAMPLE_PATH, index=False)
    print(f"sample shape: {sample.shape}")
    print(f"sample: {class_counts(sample)}")
    return sample


def load_sample():
    """Read the committed CSV, preserving its row order."""
    return pd.read_csv(SAMPLE_PATH)


def prepare_data(sample):
    """Perform EDA and create stratified train/test split."""

    numeric_cols = [
        "Elevation",
        "Aspect",
        "Slope",
        "Horizontal_Distance_To_Hydrology",
        "Vertical_Distance_To_Hydrology",
        "Horizontal_Distance_To_Roadways",
        "Hillshade_9am",
        "Hillshade_Noon",
        "Hillshade_3pm",
        "Horizontal_Distance_To_Fire_Points",
    ]

    wilderness_cols = [f"Wilderness_Area_{i}" for i in range(4)]
    soil_cols = [f"Soil_Type_{i}" for i in range(40)]

    feature_cols = numeric_cols + wilderness_cols + soil_cols

    print(
        f"numeric: {len(numeric_cols)}  "
        f"wilderness: {len(wilderness_cols)}  "
        f"soil: {len(soil_cols)}  "
        f"total features: {len(feature_cols)}"
    )

    X = sample[feature_cols]
    y = sample["Cover_Type"]

    print(f"missing values: {X.isna().sum().sum()}")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print(f"train: {X_train.shape}  test: {X_test.shape}")

    proportions = y_train.value_counts(normalize=True).sort_index()
    print(f"train proportions: {proportions.to_numpy().round(3)}")

    return (
        X_train, X_test, y_train, y_test,
        numeric_cols, wilderness_cols, soil_cols,
    )


def compare_models(
    X_train, X_test, y_train, y_test,
    numeric_cols, wilderness_cols, soil_cols,
):
    """Compare three classifiers and log their results in MLflow."""

    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("bin", "passthrough", wilderness_cols + soil_cols),
        ]
    )

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    models = {
        "logreg": LogisticRegression(
            max_iter=2000,
            random_state=RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "hist_gb": HistGradientBoostingClassifier(
            random_state=RANDOM_STATE,
        ),
    }

    mlflow.set_experiment("forest-cover")
    print("AUDIT MARKER: experiment_name=forest-cover")

    results = []

    for name, model in models.items():

        with mlflow.start_run(run_name=name) as run:

            pipe = Pipeline([
                ("pre", pre),
                ("model", model),
            ])

            scores = cross_val_score(
                pipe,
                X_train,
                y_train,
                cv=cv,
                scoring="accuracy",
            )

            pipe.fit(X_train, y_train)
            y_pred = pipe.predict(X_test)

            test_acc = accuracy_score(y_test, y_pred)
            test_f1 = f1_score(
                y_test,
                y_pred,
                average="macro",
            )

            mlflow.log_param("model_type", type(model).__name__)
            mlflow.log_param(
                "preprocess",
                "scale_numeric_passthrough_binary",
            )

            mlflow.log_metric("cv_mean_accuracy", scores.mean())
            mlflow.log_metric("cv_std_accuracy", scores.std())
            mlflow.log_metric("test_accuracy", test_acc)
            mlflow.log_metric("test_macro_f1", test_f1)

            mlflow.sklearn.log_model(
                pipe,
                name="model",
                serialization_format="cloudpickle",
            )

            print(f"AUDIT MARKER: run_id={run.info.run_id}")

            results.append({
                "model": name,
                "run_id": run.info.run_id,
                "cv_mean": scores.mean(),
                "cv_std": scores.std(),
                "test_accuracy": test_acc,
                "test_macro_f1": test_f1,
            })

    results_df = pd.DataFrame(results).set_index("model")

    print("\nModel comparison:")
    print(results_df.round(4).to_string())
    return results


def tune_model(
    X_train, X_test, y_train, y_test,
    numeric_cols, wilderness_cols, soil_cols,
):
    """Tune the random forest winner and log the complete search run."""
    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("bin", "passthrough", wilderness_cols + soil_cols),
        ]
    )
    pipe = Pipeline([
        ("pre", pre),
        ("model", RandomForestClassifier(
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    ])
    param_grid = {
        "model__n_estimators": [50, 100],
        "model__max_depth": [None, 20],
        "model__min_samples_leaf": [1, 2],
    }
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    with mlflow.start_run(run_name="rf-tuned") as run:
        gs = GridSearchCV(pipe, param_grid, cv=cv, scoring="accuracy")
        gs.fit(X_train, y_train)
        test_pred = gs.predict(X_test)
        test_accuracy = accuracy_score(y_test, test_pred)
        test_macro_f1 = f1_score(y_test, test_pred, average="macro")

        for key, value in gs.best_params_.items():
            mlflow.log_param(key, value)
        mlflow.log_metric("cv_mean_accuracy", gs.best_score_)
        mlflow.log_metric("test_accuracy", test_accuracy)
        mlflow.log_metric("test_macro_f1", test_macro_f1)
        mlflow.sklearn.log_model(
            gs.best_estimator_,
            name="model",
            serialization_format="cloudpickle",
        )
        print(f"AUDIT MARKER: tuned_run_id={run.info.run_id}")

        ranked = pd.DataFrame(gs.cv_results_).sort_values("rank_test_score")
        print("\nTop 3 tuning combinations:")
        print(ranked[["params", "mean_test_score", "rank_test_score"]].head(3).to_string(index=False))

    return {
        "run_id": run.info.run_id,
        "search": gs,
        "test_accuracy": test_accuracy,
        "test_macro_f1": test_macro_f1,
    }


def persist_model(tuned, X_test, y_test):
    """Persist the tuned pipeline and verify its reloaded test accuracy."""
    model_path = Path(__file__).resolve().parent / "forest_model.joblib"
    metadata_path = Path(__file__).resolve().parent / "forest_model.metadata.json"
    joblib.dump(tuned["search"].best_estimator_, model_path, compress=3)
    metadata = {
        "model_version": "1.0.0",
        "training_date": date.today().isoformat(),
        "model_type": "RandomForestClassifier",
        "best_params": tuned["search"].best_params_,
        "metrics": {
            "cv_mean_accuracy": tuned["search"].best_score_,
            "test_accuracy": tuned["test_accuracy"],
            "test_macro_f1": tuned["test_macro_f1"],
        },
        "training_rows": len(y_test) * 4,
        "test_rows": len(y_test),
        "feature_count": X_test.shape[1],
        "n_classes": int(y_test.nunique()),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    reloaded = joblib.load(model_path)
    reloaded_accuracy = accuracy_score(y_test, reloaded.predict(X_test))
    if not np.isclose(reloaded_accuracy, metadata["metrics"]["test_accuracy"]):
        raise RuntimeError("Reloaded model accuracy does not match metadata")
    print(f"reloaded test accuracy: {reloaded_accuracy:.4f}")
    return metadata


def write_audit_files(run_ids, tuned):
    """Write the run audit and pull-request summary after training completes."""
    root = Path(__file__).resolve().parent
    names = ["logreg", "random_forest", "hist_gb", "rf-tuned"]
    lines = [
        "# MLflow runs", "",
        "Experiment: `forest-cover`", "",
        "| run name | run ID |",
        "|---|---|",
    ]
    lines.extend(f"| {name} | {run_id} |" for name, run_id in zip(names, run_ids))
    (root / "RUNS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (root / "PULL_REQUEST.md").write_text(
        "# Forest Cover Type pipeline\n\n"
        "Experiment: `forest-cover`\n\n"
        f"Run IDs: {', '.join(run_ids)}\n\n"
        f"Winning test accuracy: {tuned['test_accuracy']:.4f}\n\n"
        "Artifacts: `forest_model.joblib`, `forest_model.metadata.json`.\n\n"
        "Contributors: data and split (team), baseline models (team), "
        "tuning, persistence, and audit (team).\n",
        encoding="utf-8",
    )



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create-sample", action="store_true")
    args = parser.parse_args()

    if args.create_sample:
        sample = create_sample()
    else:
        sample = load_sample()
        print(f"sample shape: {sample.shape}")
        print(f"sample: {class_counts(sample)}")


    data = prepare_data(sample)
    baseline_results = compare_models(*data)
    tuned = tune_model(*data)
    persist_model(tuned, data[1], data[3])
    write_audit_files(
        [result["run_id"] for result in baseline_results] + [tuned["run_id"]],
        tuned,
    )
