import json

import pandas as pd
from sklearn.metrics import f1_score

from pipeline.validation import validate_text
from pipeline.quality_gate import quality_gate

from pipeline.train import (DATA_DIR, X, y, pipeline_count, pipeline_tfidf_ngram)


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
    cases = load_eval_cases()

    models = {
        "baseline": pipeline_count,
        "candidate": pipeline_tfidf_ngram
    }

    for name, model in models.items():
        model.fit(X, y)
        results = evaluate_cases(model, cases)
        metrics = calculate_metrics(results)

        print(name)
        print(results.to_string(index=False))
        print(metrics)

        passed = quality_gate(metrics)
        print("Quality gate:", "PASSED" if passed else "FAILED")

        if name =="candidate" and not passed:
            raise SystemExit(1)

        

        