# Boston Housing — Prédiction de prix immobiliers

## Objectif
Ce projet vise à prédire `medv`, la valeur médiane des logements occupés par leurs propriétaires, à partir de données socio-économiques et urbaines du dataset Boston Housing.

## Livrables
- `boston_housing_project.ipynb` : notebook principal
- `bostonhousing.csv` : dataset source
- `best_boston_model.joblib` : modèle sauvegardé après exécution du notebook
- `app.py` : exemple minimal d'API FastAPI

## Méthodologie
1. Inspection du dataset
2. Contrôle des types, doublons et valeurs manquantes
3. Analyse descriptive et visualisation des distributions
4. Détection des outliers
5. Préparation des variables avec pipeline `scikit-learn`
6. Séparation train/test
7. Validation croisée sur :
   - Régression linéaire
   - Random Forest
   - LightGBM
8. Évaluation via RMSE, MAE et R²
9. Interprétation et discussion des limites

## Points d'attention
- Le dataset Boston Housing est ancien et petit.
- La cible `medv` est plafonnée à 50 dans cette version historique.
- La variable `b` doit être discutée d'un point de vue éthique et réglementaire.

## Dépendances
```bash
pip install pandas numpy matplotlib scikit-learn lightgbm joblib fastapi uvicorn jupyter
```

## Lancer le notebook
```bash
jupyter notebook boston_housing_project.ipynb
```

## API
```bash
uvicorn main:app --reload
```
