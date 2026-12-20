import argparse
import json
import os

import mlflow
from mlflow.tracking import MlflowClient

from pathlib import Path
from shutil import copyfile

import pandas as pd

from pipeline.evaluate import evaluate_models, load_eval_cases
from pipeline.quality_gate import quality_gate
from pipeline.train import DATA_DIR, MIN_MACRO_F1

def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


# Подготовка данных для текущего запуска
def prepare(folder):
    folder.mkdir(parents=True, exist_ok=True)

    for name in ["bug_reports_train.csv", "eval_cases.jsonl"]:
        source = DATA_DIR / name
        target = folder / name

        if not target.exists():
            copyfile(source, target)
        elif source.read_bytes() != target.read_bytes():
            raise ValueError("Данные изменились. Требуется новый запуск DAG.")

    #Проверка train-набора
    train = pd.read_csv(folder / "bug_reports_train.csv")

    required = ["id", "text", "label"]
    if not set(required).issubset(train.columns):
        raise ValueError("Отсутствуют необходимые столбцы")
    if train.empty or train[required].isna().any().any():
        raise ValueError("Ошибка в train-наборе: пустые строки или пропущенные значения")

    # Проверка eval-набора
    cases = load_eval_cases(folder)
    if not cases:
        raise ValueError("Eval-набор пуст")
    print(f"Train: {len(train)}, eval: {len(cases)}")


def evaluate(folder):
    raw = os.getenv("BUG_MAX_FEATURES", "").strip()
    max_features = int(raw) if raw else None

    if max_features is not None and max_features < 1:
        raise ValueError("max_features должен быть положительным")
    path = folder / "report.json"

    # Проверка при повторном выполнении задачи
    if path.exists():
        if read_json(path)["max_features"] != max_features:
            raise ValueError("Для другого max_features нужен новый запуск DAG")
        print("Отчет уже сформирован", path)
        return

    report = evaluate_models(folder, max_features=max_features, run_id=folder.name)

    report["max_features"] = max_features
    report["min_macro_f1"] = MIN_MACRO_F1

    save_json(path, report)


def validate(folder):
    report = read_json(folder / "report.json")
    candidate = report["candidate"]

    if report["min_macro_f1"] != MIN_MACRO_F1:
        raise ValueError("Порог качества изменился после оценки модели")
    passed = bool(quality_gate(candidate["metrics"]))

    save_json(folder / "gate.json", {
        "run_id": candidate["run_id"],
        "passed": passed})

    if not passed:
        raise SystemExit("Quality gate FAILED. Публикация модели запрещена")

    print("Quality gate PASSED")


def publish(folder):
    report = read_json(folder / "report.json")
    gate = read_json(folder / "gate.json")

    run_id = report["candidate"]["run_id"]

    # Проверка разрешения на публикацию
    if not gate["passed"] or gate["run_id"] != run_id:
        raise ValueError("Публикация модели запрещена")
    client = MlflowClient()
    name = "bug-classifier"

    # Проверка наличия модели при повторном запуске задачи
    versions = client.search_model_versions(f"name = '{name}' AND run_id = '{run_id}'")
    if versions:
        version = versions[0]
        print("Модель уже зарегистрирована")
    else:
        version = mlflow.register_model(model_uri=f"runs:/{run_id}/classifier",name=name)

    if version.status != "READY":
        raise RuntimeError("Модель не готова к использованию")

    release = {
        "name": name,
        "version": version.version,
        "run_id": run_id
    }

    save_json(folder / "release.json", release)
    print("Опубликована модель:", release)


if __name__ == "__main__":
    steps = {
        "prepare": prepare,
        "evaluate": evaluate,
        "validate": validate,
        "publish": publish
    }

    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=steps)
    args = parser.parse_args()

    run_id = os.getenv("BUG_RUN_ID", "")
    if not run_id or Path(run_id).name != run_id or run_id == "..":
        raise ValueError("Некорректный идентификатор запуска")

    folder = DATA_DIR.parent / "artifacts" / "runs" / run_id
    steps[args.step](folder)