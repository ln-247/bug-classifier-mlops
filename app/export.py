import argparse
import hashlib
import json
from pathlib import Path

from mlflow import artifacts
from mlflow.tracking import MlflowClient


def export(version):
    client = MlflowClient()
    name = "bug-classifier"

    #Зарегистрированная версия модели
    model = client.get_model_version(name, str(version))
    run = client.get_run(model.run_id)
    tags = run.data.tags

    if model.status != "READY" or tags.get("quality_gate") != "PASSED":
        raise ValueError("Модель не готова или не прошла проверку качества")

    # для хранения конкретной версии модели
    folder = Path("artifacts/models") / str(version)
    folder.mkdir(parents=True, exist_ok=True)

    # Скачаем обученную модель
    uri = f"models:/{name}/{version}/model.skops"
    path = Path(artifacts.download_artifacts(artifact_uri=uri, dst_path=str(folder)))

    release = {
        "name": name,
        "version": str(version),
        "run_id": model.run_id,
        "git_commit": tags["git_commit"],
        "train_version": tags["train_version"],
        "eval_version": tags["eval_version"],
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()
    }

    (folder / "release.json").write_text(json.dumps(release, indent=2), encoding="utf-8")
    print(folder, release)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("version", type=int)
    export(parser.parse_args().version)