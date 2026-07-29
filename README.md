# Riyadh Air Quality Intelligence Platform

## Model Evaluation

## Models Tested
Three models were evaluated:
- Baseline
- Logistic Regression
- Random Forest

## Evaluation Metrics
The models were evaluated using:
- Accuracy
- F1-score
- Recall
- ROC-AUC
- Confusion Matrix

## Model Selection
Random Forest achieved the best validation F1-score and provided better overall performance than the other models. Therefore, it was selected as the final model for this project.

## Outputs
The following files were generated:
- MLflow experiment tracking
- Saved model: `models/model.joblib`
- Reference dataset: `data/monitoring/reference.csv`

## Summary
The selected model was successfully trained, evaluated, logged with MLflow, and saved for deployment and future monitoring.