## ML-сервис автоматической классификации сообщений об ошибках программного обеспечения.
Пользователь сервиса - сотрудник технической поддержки, которому необходимо распределять поступающие сообщения по категориям.  


### Четыре класса ошибок  
| Категория |	Пример сообщения |
|-----------|------------------|
| interface |	Кнопка сохранения перекрывает текст |
| performance |	Приложение загружается слишком долго |
| functionality |	После сохранения изменения пропадают |
| compatibility |	Приложение не запускается на Windows 11 |


### Датасеты
| Датасет | Описание |
|-----------|------------------|
| bug_reports_train.csv | 240 синтетических сообщений об ошибках на русском языке, по 60 на каждый класс |
| bug_reports_test.csv | 60 синтетических сообщений об ошибках на русском языке, по 15 на каждый класс |
| eval_cases.jsonl | отдельный проверочный набор, 12 обычных случаев, 4 пограничных и 4 невалидных с ожидаемым кодом ошибки 422 |

Датасеты созданы синтетически с помощью GPT-6.3 Astra Max специально для решения поставленной задачи.

В качестве основной метрики выбран Macro-F1, так как все четыре категории ошибок имеют одинаковую значимость. Минимальный порог качества установлен на уровне 0.60 с учетом результатов кросс-валидации базовой модели (0.610). Порог зафиксирован до проведения финальной оценки качества.


### Архитектура
Airflow запускает обучение и оценку двух моделей. MLflow хранит результаты экспериментов, после успешной проверки в Model Registry появляется новая версия кандидата. Для запуска сервиса выбранная версия экспортируется в локальную папку. FastAPI в Docker загружает еt при старте.


Для дальнейшего улучшения модели можно расширить обучающую выборку сообщениями, содержащими одновременно признаки нескольких категорий, но различающимися по основной причине неисправности.

### Запуск
Команды приведены для Ubuntu, Bash и Conda. Нужны Git, curl, Docker и свободные порты 5000, 8080 и 8000

#### Установка и тесты
```
git clone https://github.com/ln-247/bug-classifier-mlops.git bug-check
cd bug-check

conda create -n bug-mlops python=3.11 pip -y
conda activate bug-mlops
python -m pip install -r requirements-api.txt
python -m pip check
python -m unittest discover -s tests -v -b
python -m pipeline.train
```
#### MLflow и Airflow
Терминал 1. 
```
mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000 --workers 1
```

Терминал 2.  
```
conda activate bug-mlops
export ML_PYTHON="$CONDA_PREFIX/bin/python"
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
export AIRFLOW_HOME="$PWD/.venv/airflow-home"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export AIRFLOW__API__HOST=127.0.0.1
export AIRFLOW__API__WORKERS=1
source .venv/airflow/bin/activate
airflow standalone
```
При стандартной локальной установке пользователь: admin, пароль хранится в .venv/airflow-home/simple_auth_manager_passwords.json.generated   

### Экспорт и запуск сервиса
Терминал 3.
```
conda activate bug-mlops
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
python -m app.export 1
python -m app.export 2
```