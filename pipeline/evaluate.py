import json
import mlflow
import hashlib
import subprocess

import pandas as pd

from sklearn.metrics import f1_score
from sklearn.base import clone

from pipeline.validation import validate_text
from pipeline.quality_gate import quality_gate

from pipeline.train import (DATA_DIR, pipeline_count, pipeline_tfidf_ngram)


# Загрузим проверочный набор сообщений
def load_eval_cases():
    with open(DATA_DIR / "eval_cases.jsonl", encoding="utf-8") as file:
        return [json.loads(line) for line in file]

# Проверка модели на eval-наборе
def evaluate_cases(model, cases):
    results = []
    for case in cases:
        predicted_label = None
        try:
            text = validate_text(case["text"])
        except ValueError:
            predicted_label = None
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

if __name__ == "__main__":
    mlflow.set_experiment("bug-classifier")

    cases = load_eval_cases()
    eval_path = DATA_DIR / "eval_cases.jsonl"
    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() #текущая версия кода
    eval_version = hashlib.sha256(eval_path.read_bytes()).hexdigest()#текущая версия eval-набора

    models = {
        "baseline": pipeline_count,
        "candidate": pipeline_tfidf_ngram
    }

    for name, model in models.items():
        with mlflow.start_run(run_name=name) as run:
            model.fit(X, y)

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
                    "eval_version": eval_version,
                    "quality_gate": gate_status })
            mlflow.log_artifact(str(eval_path))
            mlflow.log_text(results.to_csv(index=False), "results.csv")

            print(name, "Run ID:", run.info.run_id)
            print(results.to_string(index=False))
            print(metrics)
            print("Quality gate:", gate_status)

        if name =="candidate" and not passed:
            raise SystemExit(1)

        

        