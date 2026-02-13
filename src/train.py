import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

def train_model():

    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("churn-classification")

    mlflow.sklearn.autolog()

    with mlflow.start_run() as run:

        df = pd.read_parquet("feature_store/features.parquet")

        X = df.drop("churn", axis=1)
        y = df["churn"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        model = RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )

        model.fit(X_train, y_train)

        # 🔥 Register model
        model_uri = f"runs:/{run.info.run_id}/model"

        mlflow.register_model(
            model_uri=model_uri,
            name="ChurnModel"
        )

        print("Model registered as 'ChurnModel'")

if __name__ == "__main__":
    train_model()
