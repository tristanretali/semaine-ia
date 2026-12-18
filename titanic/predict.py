import joblib
import pandas as pd

from train import DOSSIER, ajouter_features

modele = joblib.load(DOSSIER / "model.joblib")
test = pd.read_csv(DOSSIER / "data" / "test.csv")

predictions = pd.DataFrame(
    {
        "PassengerId": test["PassengerId"],
        "Survived": modele.predict(ajouter_features(test)),
    }
)
predictions.to_csv(DOSSIER / "predictions.csv", index=False)
print(f"{len(predictions)} prédictions écrites dans predictions.csv")
