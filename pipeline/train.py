# Импорт библиотек
from pathlib import Path
import pandas as pd

from sklearn.pipeline import Pipeline

from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import classification_report, confusion_matrix

from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedKFold

# Импорт датасетов
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

train = pd.read_csv(DATA_DIR / "bug_reports_train.csv")
test = pd.read_csv(DATA_DIR / "bug_reports_test.csv")

# Разделение данных на признаки и целевую переменную
X = train.drop(columns=["label"])
y = train["label"]
test_X = test.drop(columns=["label"])
test_y = test["label"]

