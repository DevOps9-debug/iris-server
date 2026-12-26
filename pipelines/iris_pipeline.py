from typing import NamedTuple

from kfp import compiler, dsl

MLFLOW_URI = "http://mlflow.kubeflow.svc.cluster.local:5000"


@dsl.component(
    base_image="python:3.11-slim",
    packages_to_install=["mlflow>=2.10,<3", "scikit-learn"],
)
def train(C: float, tracking_uri: str) -> NamedTuple("Outputs", [("run_id", str), ("accuracy", float)]):
    import mlflow
    import mlflow.sklearn
    from sklearn.datasets import load_iris
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import train_test_split

    mlflow.set_tracking_uri(tracking_uri)
    X, y = load_iris(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    with mlflow.start_run() as run:
        model = LogisticRegression(C=C, max_iter=500).fit(X_tr, y_tr)
        acc = float(accuracy_score(y_te, model.predict(X_te)))
        mlflow.log_param("C", C)
        mlflow.log_metric("accuracy", acc)
        mlflow.sklearn.log_model(model, "model")
        return (run.info.run_id, acc)


@dsl.component(
    base_image="python:3.11-slim",
    packages_to_install=["mlflow>=2.10,<3"],
)
def promote(run_id: str, tracking_uri: str, model_name: str):
    import mlflow
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(tracking_uri)
    result = mlflow.register_model(f"runs:/{run_id}/model", model_name)
    MlflowClient().set_registered_model_alias(model_name, "champion", result.version)
    print(f"registered {model_name} version {result.version} as champion")


@dsl.pipeline(name="iris-train-and-promote")
def iris_pipeline(
    C: float = 1.0,
    min_accuracy: float = 0.9,
    model_name: str = "iris-classifier",
):
    trained = train(C=C, tracking_uri=MLFLOW_URI)
    with dsl.If(trained.outputs["accuracy"] >= min_accuracy):
        promote(
            run_id=trained.outputs["run_id"],
            tracking_uri=MLFLOW_URI,
            model_name=model_name,
        )


if __name__ == "__main__":
    compiler.Compiler().compile(iris_pipeline, package_path="iris_pipeline.yaml")
    print("compiled iris_pipeline.yaml")
