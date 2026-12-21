## ML-сервис автоматической классификации сообщений об ошибках программного обеспечения.
Пользователь сервиса - сотрудник технической поддержки, которому необходимо распределять поступающие сообщения по категориям.  

Вариант В. Модель обучается и выполняет предсказания локально на CPU. Для работы не требуются GPU и платные API.

Демонстрация работы сервиса доступна по адресу: https://disk.360.yandex.ru/i/4Eh_RvjaUnVIAg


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
Airflow запускает обучение и оценку двух моделей. MLflow хранит результаты экспериментов, после успешной проверки в Model Registry появляется новая версия кандидата. Для запуска сервиса выбранная версия экспортируется в локальную папку. FastAPI в Docker загружает ее при старте.


### Запуск
Команды приведены для Ubuntu, Bash и Conda. Нужны Git, curl, Docker и свободные порты 5000, 8080 и 8000
Все команды в дополнительных терминалах выполняются из корневой директории проекта bug-check.  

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
MLFLOW_TRACKING_URI=sqlite:///mlflow.db.ci python -m pipeline.evaluate
```


#### MLflow и Airflow
Терминал 1. 
```
python -m venv .venv/airflow
.venv/airflow/bin/python -m pip install "apache-airflow==3.4.1" \
  --constraint https://raw.githubusercontent.com/apache/airflow/constraints-3.4.1/constraints-3.11.txt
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


#### Запуск DAG
Открыть http://127.0.0.1:8080, активировать DAG bug_classifier. Последовательно выполнить три запуска с разными значениями max_features.

| max_features | Macro-F1 | Результат |
|---|---|---|
| 100 | 0,679 | Опубликована v1 |
| 10 | 0,344 | Публикация заблокирована |
| null | 0,937 | Опубликована v2 |

При повторном выполнении задач одного запуска используются ранее сформированный отчет и зарегистрированная версия модели.


### Экспорт и запуск сервиса
Терминал 3.
```
conda activate bug-mlops
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
python -m app.export 1
python -m app.export 2
docker build -t bug-classifier:1.0 .
docker run -d --name bug-api \
  -p 127.0.0.1:8000:8000 \
  -e MODEL_VERSION=2 \
  -v "$PWD/artifacts/models:/app/artifacts/models:ro" \
  bug-classifier:1.0
docker logs bug-api
```


### Проверка API
После Application startup complete выполнить в том же терминале проверку. Ожидаются {"status":"ok"}, версия 2 с данными выпуска и прогноз с полями label ("interface"), version и request_id. Последний запрос с пробелами должен вернуть HTTP 422 без вызова модели.

```
check_bug_api() {
  curl -fsS --retry 10 --retry-connrefused --retry-delay 1 -w '\n' http://127.0.0.1:8000/health &&
  curl -fsS -w '\n' http://127.0.0.1:8000/version &&
  curl -fsS -w '\n' http://127.0.0.1:8000/predict \
    -H 'Content-Type: application/json' \
    -d '{"text":"На кнопке обрезан текст"}'
}

check_bug_api
curl -i http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' -d '{"text":"   "}'
```

Для POST /predict нужен JSON с непустой строкой text до 2000 символов. Схемы доступны в http://127.0.0.1:8000/docs. Модель всегда выбирает один из четырех классов, даже для постороннего текста. В логи текст не попадает, но ответ 422 может его содержать.


### Откат
В терминале 3 запустить v1 из того же образа. Проверить версию и прогноз, затем вернуть v2 и сверить run_id и sha256 с исходными.

```
docker stop bug-api
docker run -d --rm --name bug-api-v1 \
  -p 127.0.0.1:8000:8000 \
  -e MODEL_VERSION=1 \
  -v "$PWD/artifacts/models:/app/artifacts/models:ro" \
  bug-classifier:1.0
check_bug_api

docker stop bug-api-v1
docker start bug-api
check_bug_api
```


### CI
При каждом push GitHub Actions запускает автоматические тесты и оценку качества модели. Если модель не проходит quality gate, проверка завершается с ошибкой.  
[Результаты CI](https://github.com/ln-247/bug-classifier-mlops/actions)


### Мониторинг и реагирование на ухудшение качества
Текущие запросы находятся в docker logs bug-api. Для получения сводной статистики по сохраненным логам выполнить команду python -m app.summary.  

[Пример логов](artifacts/requests.jsonl)  
[Сводная статистика](artifacts/summary.json)

Предлагаемый контроль: связать подтвержденные поддержкой классы с прогнозами по request_id. На 100 размеченных обращениях одной версии со всеми четырьмя классами рассчитать Macro-F1. При результате ниже 0.60 сравнить обе версии на этих обращениях и вернуть предыдущую, если она лучше и проходит порог.


### Если что-то пошло не так
Для записи коммита нужен Git-клон.   
Если DAG отсутствует, проверить путь к dags.   
Если задача не находит Python, проверить ML_PYTHON.   
Если API не стартует, проверить docker logs bug-api, номер версии и файлы экспорта в artifacts/models/<версия>/.