import os
from datetime import datetime, timezone
from pathlib import Path

from airflow.sdk import DAG, Param
from airflow.providers.standard.operators.bash import BashOperator

ROOT = Path(__file__).resolve().parents[1]

def step(name):
    return BashOperator(
        task_id=name,
        cwd=str(ROOT),
        bash_command=f'"$ML_PYTHON" -m pipeline.steps {name}', 
        env={
            "ML_PYTHON": os.getenv("ML_PYTHON", str(ROOT / ".venv/ml/bin/python")), # путь к Python окружения модели
            "MLFLOW_TRACKING_URI": os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"),# адрес сервера MLflow
            "BUG_RUN_ID": "{{ run_id }}", #идентификатор текущего запуска DAG
            "BUG_MAX_FEATURES": "{{ params.max_features if params.max_features is not none else '' }}"
        },
        append_env=True, #сохраняем существующие переменные окружения
        do_xcom_push=False, #результаты в JSON-файлы
        retries=0) #повторный запуск будет вручную

with DAG(
    dag_id="bug_classifier",
    start_date=datetime(2025, 1, 1, tzinfo=timezone.utc),
    schedule=None, #ручной запуск
    catchup=False,
    max_active_runs=1,
    params={"max_features": Param(None, type=["null", "integer"], minimum=1)}
) as dag:
    prepare = step("prepare")
    evaluate = step("evaluate")
    validate = step("validate")
    publish = step("publish")

    prepare >> evaluate >> validate >> publish
