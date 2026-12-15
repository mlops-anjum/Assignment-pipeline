import os
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

def evaluate_and_log(run_name, model, X_train, X_test, y_train, y_test, params):
    with mlflow.start_run(run_name=run_name):
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds)

        mlflow.log_params(params)
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_score", f1)

        os.makedirs("project/models", exist_ok=True)
        local_model_path = f"project/models/{run_name}.joblib"
        joblib.dump(model, local_model_path)
        mlflow.log_artifact(local_model_path)

        print(f"[{run_name}] Accuracy: {acc:.4f} | F1: {f1:.4f}")

def main():
    mlflow.set_experiment("grid_or_cancer_mlops_exp")

    df = pd.read_csv("project/data/processed/clean_data.csv")
    X = df.drop(columns=["target"])
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    evaluate_and_log(
        "logreg_c_1_0",
        LogisticRegression(C=1.0, max_iter=1000),
        X_train_s, X_test_s, y_train, y_test,
        {"model_type": "LogisticRegression", "C": 1.0}
    )

    evaluate_and_log(
        "rf_est_100",
        RandomForestClassifier(n_estimators=100, random_state=42),
        X_train, X_test, y_train, y_test,
        {"model_type": "RandomForestClassifier", "n_estimators": 100}
    )

if __name__ == "__main__":
    main()
