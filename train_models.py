
import joblib
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)


def create_models():

    models = {
        "Naive_Bayes": Pipeline([
            ("tfidf", TfidfVectorizer(
                max_features=50000,
                ngram_range=(1, 2),
                stop_words="english"
            )),
            ("classifier", MultinomialNB())
        ]),

        "Logistic_Regression": Pipeline([
            ("tfidf", TfidfVectorizer(
                max_features=50000,
                ngram_range=(1, 2),
                stop_words="english"
            )),
            ("classifier", LogisticRegression(
                max_iter=300,
                class_weight="balanced"
            ))
        ])
    }

    return models


def train_models(models, X_train, y_train):

    trained_models = {}

    for name, model in models.items():

        print("\n------------------------------")
        print("Training:", name)
        print("------------------------------")

        model.fit(X_train, y_train)

        model_path = MODEL_DIR / f"{name}.pkl"

        joblib.dump(model, model_path)

        trained_models[name] = model

        print("Model saved:", model_path)

    return trained_models
