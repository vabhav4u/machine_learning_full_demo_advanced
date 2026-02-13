import pandas as pd
import os
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score

def train_model():

    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("churn-classification")

    with mlflow.start_run():

        df = pd.read_parquet("feature_store/features.parquet")

        X = df.drop("churn", axis=1)
        y = df["churn"]

        test_size = 0.2
        random_state = 42
        n_estimators = 200

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

        model = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=random_state
        )

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)

        # Log parameters
        mlflow.log_param("test_size", test_size)
        mlflow.log_param("random_state", random_state)
        mlflow.log_param("n_estimators", n_estimators)

        # Log metrics
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)

        # Log model
        mlflow.sklearn.log_model(model, "model")

        print("Training complete")
        print(f"Accuracy: {acc:.4f}")

if __name__ == "__main__":
    train_model()
