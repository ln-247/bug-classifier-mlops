import hashlib
import json
import os

from contextlib import asynccontextmanager
from pathlib import Path

import skops.io
from fastapi import FastAPI, Request

from pydantic import BaseModel, Field, field_validator
from uuid import uuid4
from time import perf_counter

from pipeline.validation import validate_text

# Загрузка модели при запуске приложения
@asynccontextmanager
async def lifespan(app):
    app.state.model, app.state.release = load_model()
    yield

app = FastAPI(title="Классификатор баг-репортов",lifespan=lifespan)

# Проверка работоспособности сервиса
@app.get("/health")
def health():
    return {"status": "ok"}

# Информация о текущей версии модели
@app.get("/version")
def version(request: Request):
    return request.app.state.release

class BugReport(BaseModel):
    text: str = Field(max_length=2000)

    @field_validator("text")
    @classmethod
    def clean_text(cls, text):
        return validate_text(text)

class Prediction(BaseModel):
    label: str
    version: str
    request_id: str

def load_model():
    version = str(int(os.environ["MODEL_VERSION"]))
    folder = Path("artifacts/models") / version

    release = json.loads((folder / "release.json").read_text(encoding="utf-8"))
    path = folder / "model.skops"

    if release["name"] != "bug-classifier" or release["version"] != version:
        raise ValueError("Версия модели не совпадает с выбранной")

    if hashlib.sha256(path.read_bytes()).hexdigest() != release["sha256"]:
        raise ValueError("Контрольная сумма модели не совпадает")

    model = skops.io.load(path, trusted=["pipeline.train.preprocess_text"])

    return model, release


@app.post("/predict", response_model=Prediction)
def predict(report: BugReport, request: Request):
    request_id = uuid4().hex
    start = perf_counter()
    label = str(request.app.state.model.predict([report.text])[0])
    inference_ms = (perf_counter()-start)*1000
    print("Время предсказания, мс:", inference_ms)
    return Prediction(label=label, version=request.app.state.release["version"],request_id=request_id)