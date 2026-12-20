import json
import mlflow
import hashlib
import subprocess

import pandas as pd

from sklearn.metrics import f1_score
from sklearn.base import clone

from pipeline.validation import validate_text
from pipeline.quality_gate import quality_gate

from pipeline.train import (DATA_DIR, MIN_MACRO_F1,pipeline_count, pipeline_tfidf_ngram)


# Загрузим проверочный набор сообщений
def load_eval_cases(data_dir=DATA_DIR):
    with open(data_dir / "eval_cases.jsonl", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()] #позволяет пропускать пустые строки в файле

# Проверка модели на eval-наборе
def evaluate_cases(model, cases):
    results = []
    for case in cases:
        predicted_label = None
        try:
            text = validate_text(case["text"])
        except ValueError:
            status = 422
        else:
            predicted_label = model.predict([text])[0]
            status = 200

        results.append({
            "id": case["id"],
            "category": case["category"],
            "expected_label": case["label"], #правильный класс из нашего eval-набора
            "predicted_label": predicted_label, #предсказанный класс
            "expected_status": case["expected_status"], #ожидаемый статус
            "actual_status": status, #фактически полученный статус
            "status_ok": status == case["expected_status"]  # совпали ли статусы
        })
    return pd.DataFrame(results)

def calculate_metrics(results):
    valid = results[results["expected_status"] == 200] #сообщения которые модель должна классифицировать
    invalid = results[results["expected_status"] == 422]#сообщения, которые модель должна отклонить
    macro_f1 = f1_score(valid["expected_label"], valid["predicted_label"], average="macro")

    return {
        "macro_f1": macro_f1,
        "valid_acceptance_rate": valid["status_ok"].mean(),
        "invalid_rejection_rate": invalid["status_ok"].mean()
    }

def make_candidate(variant):
    candidate = clone(pipeline_tfidf_ngram)
    if variant == "weak": #создаем слабую модель, для демонстрации отказа публикации модели
        candidate.set_params(tfidf_vectorizer__max_features=10)#ограничиваем словарь векторизатора десятью признаками
    return candidate

def evaluate_models(data_dir=DATA_DIR, variant="normal", run_id="local"):
    mlflow.set_experiment("bug-classifier")

    train_path = data_dir / "bug_reports_train.csv"
    eval_path = data_dir / "eval_cases.jsonl"

    train = pd.read_csv(train_path)
    cases = load_eval_cases(data_dir)

    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() #текущая версия кода
    eval_version = hashlib.sha256(eval_path.read_bytes()).hexdigest()#текущая версия eval-набора
    train_version = hashlib.sha256(train_path.read_bytes()).hexdigest()#версия тренировочного набора

    report = {}

    models = {
        "baseline": clone(pipeline_count),
        "candidate": make_candidate(variant)
    }

    for name, model in models.items():
        with mlflow.start_run(run_name=name) as run:
            model.fit(train["text"], train["label"])

            results = evaluate_cases(model, cases)
            metrics = calculate_metrics(results)
            passed = quality_gate(metrics)
            gate_status = "PASSED" if passed else "FAILED"

            mlflow.log_params({
                    "vectorizer": str(model[1]),
                    "classifier": str(model[2]),
                    "min_macro_f1": MIN_MACRO_F1})
            mlflow.log_metrics(metrics)

            mlflow.set_tags({
                    "git_commit": git_commit,
                    "train_version": train_version,
                    "eval_version": eval_version,
                    "pipeline_run": run_id,
                    "variant": variant if name == "candidate" else "baseline",
                    "quality_gate": gate_status })
            mlflow.log_artifact(str(eval_path))
            mlflow.log_text(results.to_csv(index=False), "results.csv")

            if name == "candidate":
                mlflow.sklearn.log_model(
                    sk_model=model, #обученный sklearn pipeline
                    name="classifier",
                    code_paths=["pipeline"],
                    pip_requirements="requirements.txt",
                    skops_trusted_types=["pipeline.train.preprocess_text"] #разрешаем использование функции предобработки текста
                )
            report[name] = {
                "run_id": run.info.run_id,
                "metrics": metrics
            }

            print(name, "Run ID:", run.info.run_id)
            print(results.to_string(index=False))
            print(metrics)
            print("Quality gate:", gate_status)

    return report

if __name__ == "__main__":
    report = evaluate_models()
    passed = quality_gate(report["candidate"]["metrics"])

    print("Quality gate:", "PASSED" if passed else "FAILED")

    if not passed:
        raise SystemExit(1)

        

        