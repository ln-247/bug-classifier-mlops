import argparse
import json
import os

from pathlib import Path
from shutil import copyfile

import pandas as pd

from pipeline.evaluate import evaluate_models, load_eval_cases
from pipeline.quality_gate import quality_gate
from pipeline.train import DATA_DIR, MIN_MACRO_F1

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