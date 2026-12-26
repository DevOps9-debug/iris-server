from pathlib import Path
import os
import joblib
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

X, y = load_iris(return_X_y=True)
C = float(os.getenv("C", "1.0"))
model = LogisticRegression(C=C, max_iter=200).fit(X, y)

out_dir = Path(__file__).resolve().parent / "model"
out_dir.mkdir(exist_ok=True)
joblib.dump(model, out_dir / "model.joblib")
print("saved", out_dir / "model.joblib")
