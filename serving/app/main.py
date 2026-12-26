import os
from contextlib import asynccontextmanager
from pathlib import Path
from prometheus_fastapi_instrumentator import Instrumentator

import joblib
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = os.getenv(
    "MODEL_PATH",
    str(Path(__file__).resolve().parent.parent / "model" / "model.joblib"),
)
CLASSES = ["setosa", "versicolor", "virginica"]
state = {"model": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = joblib.load(MODEL_PATH)
    yield
    state["model"] = None


app = FastAPI(title="iris-server", lifespan=lifespan)
Instrumentator().instrument(app).expose(app)

class Features(BaseModel):
    sepal_length: float = Field(gt=0)
    sepal_width: float = Field(gt=0)
    petal_length: float = Field(gt=0)
    petal_width: float = Field(gt=0)


@app.get("/healthz")
def healthz():
    return {"status": "ok", "model_loaded": state.get("model") is not None}


@app.post("/predict")
def predict(f: Features):
    model = state.get("model")
    if model is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    x = [[f.sepal_length, f.sepal_width, f.petal_length, f.petal_width]]
    idx = int(model.predict(x)[0])
    return {"class_index": idx, "class_name": CLASSES[idx]}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080)
