# Импорт библиотек
from pathlib import Path
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.base import clone

from sklearn.preprocessing import FunctionTransformer

from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix, classification_report

from sklearn.model_selection import StratifiedKFold

# Папка с датасетами
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Порог качества до проверки на тестовых данных
MIN_MACRO_F1 = 0.60

# Предобработка текста
def preprocess_text(texts):
    return [text.lower().replace("ё", "е") for text in texts]


# Baseline: CountVectorizer + LogisticRegression
count_vectorizer = CountVectorizer()
model_count = LogisticRegression(max_iter=1000)
pipeline_count = Pipeline(steps=[
    ('preprocessing', FunctionTransformer(preprocess_text)),
    ('count_vectorizer', count_vectorizer),
    ('model', model_count)
])

# TfidfVectorizer + LogisticRegression
tfidf_vectorizer = TfidfVectorizer()
model_tfidf = LogisticRegression(max_iter=1000)
pipeline_tfidf = Pipeline(steps=[
    ('preprocessing', FunctionTransformer(preprocess_text)),
    ('tfidf_vectorizer', tfidf_vectorizer),
    ('model', model_tfidf)
])

# TfidfVectorizer c n-grams + LogisticRegression
tfidf_vectorizer_ngram = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
model_tfidf_ngram = LogisticRegression(max_iter=1000)
pipeline_tfidf_ngram = Pipeline(steps=[
    ('preprocessing', FunctionTransformer(preprocess_text)),
    ('tfidf_vectorizer', tfidf_vectorizer_ngram),
    ('model', model_tfidf_ngram)
])

def run_cv(pipeline, X, y, folds):
    cv_rows, fitted_models = [], []

    for fold, (train_idx, val_idx) in enumerate(folds, start=1):
        model = clone(pipeline)
        model.fit(X.iloc[train_idx],y.iloc[train_idx])
        y_pred = model.predict(X.iloc[val_idx])
        fold_f1 = f1_score(y.iloc[val_idx],y_pred, average='macro')
        cv_rows.append({'fold': fold, 'val_f1': fold_f1})
        fitted_models.append(model)

    return pd.DataFrame(cv_rows), fitted_models

def evaluate_model(pipeline, X, y):
    y_pred = pipeline.predict(X)
    macro_f1 = f1_score(y, y_pred, average="macro")

    return y_pred, macro_f1

if __name__ == "__main__":
    train = pd.read_csv(DATA_DIR / "bug_reports_train.csv")
    test = pd.read_csv(DATA_DIR / "bug_reports_test.csv")

    # Разделение данных на признаки и целевую переменную
    X = train["text"]
    y = train["label"]
    test_X = test["text"]
    test_y = test["label"]

    # Формирование фолдов для кросс-валидации
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(cv.split(X, y))

    cv_results_count, fitted_models_count = run_cv(pipeline_count, X, y, folds)
    cv_results_tfidf, fitted_models_tfidf = run_cv(pipeline_tfidf, X, y, folds)
    cv_results_tfidf_ngram, fitted_models_tfidf_ngram = run_cv(pipeline_tfidf_ngram, X, y, folds)

    print("CountVectorizer")
    print(cv_results_count["val_f1"].agg(["mean", "std"]))

    print("TfidfVectorizer")
    print(cv_results_tfidf["val_f1"].agg(["mean", "std"]))

    print("TfidfVectorizer c n-grams")
    print(cv_results_tfidf_ngram["val_f1"].agg(["mean", "std"]))


    # Обучение моделей на полной тренировочной выборке
    pipeline_count.fit(X, y)
    pipeline_tfidf.fit(X, y)
    pipeline_tfidf_ngram.fit(X, y)


    # Оценка моделей на тестовой выборке
    y_pred_count, f1_count = evaluate_model(pipeline_count, test_X, test_y)
    y_pred_tfidf, f1_tfidf = evaluate_model(pipeline_tfidf, test_X, test_y)
    y_pred_tfidf_ngram, f1_tfidf_ngram = evaluate_model(pipeline_tfidf_ngram, test_X, test_y)

    print("CountVectorizer на тестовой выборке")
    print(f"Macro-F1: {f1_count:.3f}")

    print("TfidfVectorizer на тестовой выборке")
    print(f"Macro-F1: {f1_tfidf:.3f}")

    print("TfidfVectorizer c n-grams на тестовой выборке")
    print(f"Macro-F1: {f1_tfidf_ngram:.3f}")


    # Анализ качества лучшей модели
    print("Отчет классификации:")
    print(classification_report(test_y, y_pred_tfidf_ngram))

    print("Матрица ошибок:")
    print(confusion_matrix(test_y, y_pred_tfidf_ngram))


    # Анализ ошибочных предсказаний
    errors = test.copy()
    errors["predicted_label"] = y_pred_tfidf_ngram
    errors = errors[errors["label"] != errors["predicted_label"]]

    print("Ошибочные предсказания:")
    print(errors.to_string(index=False))



