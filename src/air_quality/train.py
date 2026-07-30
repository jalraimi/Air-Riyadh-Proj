import mlflow
import mlflow.sklearn
import pandas as pd

df = pd.read_parquet("data/processed/model_table.parquet")

df = df.sort_values("time")

df = df.dropna()

print("Data shape:", df.shape)
print(df.head())
print(df["high_pollution_next_hour"].value_counts())

FEATURE_COLUMNS = [
    "pm2_5",
    "pm10",
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "hour",
    "day_of_week",
    "pm2_5_lag_1",
    "pm2_5_lag_3",
    "pm2_5_rolling_mean_6",
]

TARGET_COLUMN = "high_pollution_next_hour"

X = df[FEATURE_COLUMNS]
y = df[TARGET_COLUMN]

train_end = int(len(df) * 0.70)
val_end = int(len(df) * 0.85)

X_train = X.iloc[:train_end]
y_train = y.iloc[:train_end]

X_val = X.iloc[train_end:val_end]
y_val = y.iloc[train_end:val_end]

X_test = X.iloc[val_end:]
y_test = y.iloc[val_end:]

print("Train size:", X_train.shape)
print("Validation size:", X_val.shape)
print("Test size:", X_test.shape)

mlflow.set_tracking_uri("http://127.0.0.1:5001")
mlflow.set_experiment("riyadh-air-quality")

from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score

baseline = DummyClassifier(strategy="most_frequent")

baseline.fit(X_train, y_train)

baseline_pred = baseline.predict(X_val)

print("Baseline Accuracy:", accuracy_score(y_val, baseline_pred))

with mlflow.start_run(run_name="baseline"):
    mlflow.log_param("model", "DummyClassifier")
    mlflow.log_param("strategy", "most_frequent")
    mlflow.log_metric(
        "validation_accuracy",
        accuracy_score(y_val, baseline_pred),
    )
    mlflow.sklearn.log_model(
        baseline, 
        artifact_path="model",
        serialization_format="cloudpickle",
)


from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logistic_model = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        (
            "model",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
            ),
        ),
    ]
)
logistic_model.fit(X_train, y_train)

y_pred = logistic_model.predict(X_val)

print("Validation Accuracy:", accuracy_score(y_val, y_pred))
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)

y_probability = logistic_model.predict_proba(X_val)[:, 1]

print("Logistic Regression F1:", f1_score(y_val, y_pred))
print("Logistic Regression Recall:", recall_score(y_val, y_pred))
print("Logistic Regression ROC-AUC:", roc_auc_score(y_val, y_probability))
print("Logistic Regression Confusion Matrix:")
print(confusion_matrix(y_val, y_pred))

from sklearn.ensemble import RandomForestClassifier

random_forest = RandomForestClassifier(
    n_estimators=250,
    max_depth=10,
    class_weight="balanced",
    random_state=42,
)

random_forest.fit(X_train, y_train)

rf_pred = random_forest.predict(X_val)
rf_probability = random_forest.predict_proba(X_val)[:, 1]

print("Random Forest Accuracy:", accuracy_score(y_val, rf_pred))
print("Random Forest F1:", f1_score(y_val, rf_pred))
print("Random Forest Recall:", recall_score(y_val, rf_pred))
print("Random Forest ROC-AUC:", roc_auc_score(y_val, rf_probability))
print("Random Forest Confusion Matrix:")
print(confusion_matrix(y_val, rf_pred))

thresholds = [0.40, 0.50, 0.60]

best_logistic_threshold = 0.50
best_logistic_f1 = -1

for threshold in thresholds:
    threshold_pred = (y_probability >= threshold).astype(int)
    threshold_f1 = f1_score(y_val, threshold_pred)
    threshold_recall = recall_score(y_val, threshold_pred)

    print(
        "Logistic Regression Threshold:",
        threshold,
        "F1:",
        threshold_f1,
        "Recall:",
        threshold_recall,
    )

    if threshold_f1 > best_logistic_f1:
        best_logistic_f1 = threshold_f1
        best_logistic_threshold = threshold

best_rf_threshold = 0.50
best_rf_f1 = -1

for threshold in thresholds:
    threshold_pred = (rf_probability >= threshold).astype(int)
    threshold_f1 = f1_score(y_val, threshold_pred)
    threshold_recall = recall_score(y_val, threshold_pred)

    print(
        "Random Forest Threshold:",
        threshold,
        "F1:",
        threshold_f1,
        "Recall:",
        threshold_recall,
    )

    if threshold_f1 > best_rf_f1:
        best_rf_f1 = threshold_f1
        best_rf_threshold = threshold

print("Best Logistic Threshold:", best_logistic_threshold)
print("Best Random Forest Threshold:", best_rf_threshold)

best_logistic_pred = (
    y_probability >= best_logistic_threshold
).astype(int)

best_rf_pred = (
    rf_probability >= best_rf_threshold
).astype(int)

with mlflow.start_run(run_name="logistic_regression"):
    mlflow.log_param("model", "LogisticRegression")
    mlflow.log_param("max_iter", 1000)
    mlflow.log_param("class_weight", "balanced")
    mlflow.log_param("threshold", best_logistic_threshold)

    mlflow.log_metric(
        "validation_f1",
        f1_score(y_val, best_logistic_pred),
    )
    mlflow.log_metric(
        "validation_recall",
        recall_score(y_val, best_logistic_pred),
    )
    mlflow.log_metric(
        "validation_roc_auc",
        roc_auc_score(y_val, y_probability),
    )

    mlflow.sklearn.log_model(
        logistic_model,
        name="model",
        serialization_format="cloudpickle",
    )
with mlflow.start_run(run_name="random_forest"):
    mlflow.log_param("model", "RandomForestClassifier")
    mlflow.log_param("n_estimators", 250)
    mlflow.log_param("max_depth", 10)
    mlflow.log_param("class_weight", "balanced")
    mlflow.log_param("threshold", best_rf_threshold)

    mlflow.log_metric(
        "validation_f1",
        f1_score(y_val, best_rf_pred),
    )
    mlflow.log_metric(
        "validation_recall",
        recall_score(y_val, best_rf_pred),
    )
    mlflow.log_metric(
        "validation_roc_auc",
        roc_auc_score(y_val, rf_probability),
    )

    mlflow.sklearn.log_model(
        random_forest,
        name="model",
        serialization_format="cloudpickle",
    )
print("MLflow runs saved successfully")


from pathlib import Path

import joblib

logistic_f1 = best_logistic_f1
random_forest_f1 = best_rf_f1

if random_forest_f1 > logistic_f1:
    best_model = random_forest
    best_model_name = "Random Forest"
    best_threshold = best_rf_threshold
else:
    best_model = logistic_model
    best_model_name = "Logistic Regression"
    best_threshold = best_logistic_threshold

print("Selected Model:", best_model_name)

test_probability = best_model.predict_proba(X_test)[:, 1]
test_prediction = (
    test_probability >= best_threshold
).astype(int)

print("Test F1:", f1_score(y_test, test_prediction))
print("Test Recall:", recall_score(y_test, test_prediction))
print(
    "Test ROC-AUC:",
    roc_auc_score(y_test, test_probability),
)
print("Test Confusion Matrix:")
print(confusion_matrix(y_test, test_prediction))

Path("models").mkdir(exist_ok=True)

joblib.dump(
    {
        "pipeline": best_model,
        "threshold": best_threshold,
    },
    "models/model.joblib",
)

print("Model saved to models/model.joblib")

reference = X_test.copy()
reference[TARGET_COLUMN] = y_test.values

Path("data/monitoring").mkdir(parents=True, exist_ok=True)

reference.to_csv("data/monitoring/reference.csv", index=False)

print("Reference data saved to data/monitoring/reference.csv")

