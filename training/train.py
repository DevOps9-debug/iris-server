import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


def main(C=1.0):
    X, y = load_iris(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    with mlflow.start_run():
        model = LogisticRegression(C=C, max_iter=500).fit(X_tr, y_tr)
        acc = accuracy_score(y_te, model.predict(X_te))
        mlflow.log_param("C", C)
        mlflow.log_metric("accuracy", acc)
        mlflow.sklearn.log_model(model, "model", registered_model_name="iris-classifier")

    print(f"accuracy={acc:.3f}")


if __name__ == "__main__":
    main()
