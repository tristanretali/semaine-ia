# Challenge Titanic

Prédire si un passager du Titanic a survécu ([compétition Kaggle](https://www.kaggle.com/competitions/titanic)).

## Lancer le projet

Il faut Python 3.11 ou plus. Placer `train.csv` et `test.csv` dans le dossier `data/`, puis :

```bash
# depuis la racine du dépôt
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# puis dans le dossier titanic/
cd titanic
python train.py
python predict.py
```

- `train.py` affiche le score, entraîne le modèle et crée `model.joblib`.
- `predict.py` utilise ce modèle et crée `predictions.csv`.

## Préparation des données

Deux colonnes ont été ajoutées :

- `Titre` : extrait du nom (Mr, Mrs, Miss, Master ou Rare)
- `Famille` : seul, petite (2 à 4 personnes) ou grande (5 et plus).

Colonnes utilisées : `Pclass`, `Sex`, `Age`, `SibSp`, `Parch`, `Fare`, `Embarked`, `Titre` et `Famille`.

Les valeurs manquantes sont remplacées par la médiane (nombres) ou par la valeur la plus fréquente (textes).

## Modèle

Le modèle est une **régression logistique**.

| Essai | Score en validation croisée |
|---|---|
| Les femmes survivent, les hommes non | 78,7 % |
| Régression logistique sans nouvelles colonnes | 79,4 % |
| Modèle final | 82,4 % |