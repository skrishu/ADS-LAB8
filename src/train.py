# src/train.py
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from model_utils import evaluate


def main():
    df = pd.read_csv("data\IRIS.csv")
    # example iris dataset: features are sepal/petal lengths/widths, target is species
    X = df.drop(columns=["species"])
    y = df["species"]

    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Build pipeline (adjust columns if your dataset differs)
    numeric_features = X.select_dtypes(include=["int64","float64"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object","category"]).columns.tolist()

    numeric_transformer = Pipeline(steps=[
        ("scaler", StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ])

    pipe = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("clf", LogisticRegression(max_iter=200))
    ])

    pipe.fit(X_train, y_train)

    # Evaluate
    evaluate(pipe, X_test, y_test)

    # Save pipeline (preprocessor + model)
    joblib.dump(pipe, "src/model.joblib")
    print("Saved model to src/model.joblib")

if __name__ == "__main__":
    main()
