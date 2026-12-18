from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DOSSIER = Path(__file__).parent

NUMERIQUES = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
CATEGORIELLES = ["Sex", "Embarked", "Titre", "Famille"]


def ajouter_features(df):
    df = df.copy()

    titre = df["Name"].str.extract(r", ([^.]+)\.", expand=False)
    titre = titre.replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
    df["Titre"] = titre.where(titre.isin(["Mr", "Mrs", "Miss", "Master"]), "Rare")

    taille = df["SibSp"] + df["Parch"] + 1
    df["Famille"] = pd.cut(taille, [0, 1, 4, 20], labels=["seul", "petite", "grande"])

    return df


def construire_modele():
    numerique = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    categoriel = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore"),
    )
    preparation = ColumnTransformer(
        [("num", numerique, NUMERIQUES), ("cat", categoriel, CATEGORIELLES)]
    )
    return make_pipeline(preparation, LogisticRegression(max_iter=1000))


if __name__ == "__main__":
    train = pd.read_csv(DOSSIER / "data" / "train.csv")
    X = ajouter_features(train)
    y = train["Survived"]
    modele = construire_modele()

    scores = cross_val_score(modele, X, y, cv=5)
    print(f"Validation croisée : {scores.mean():.1%}")

    modele.fit(X, y)
    joblib.dump(modele, DOSSIER / "model.joblib")
    print("Modèle enregistré dans model.joblib")
