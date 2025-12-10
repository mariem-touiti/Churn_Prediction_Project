# 📊 Projet de Prédiction de Churn Client

## Description
Système de prédiction de churn utilisant Random Forest et XGBoost.

## Structure
Churn_Prediction_Project/
│
├── data/
│   ├── telco_data.csv              # Original
│   ├── telco_train.csv             # 80%
│   ├── telco_test.csv              # 20%
│   ├── telco_train_engineered.csv  # Avec features
│   └── telco_test_engineered.csv   # Avec features
│
├── models/                         # Après train.py
│   ├── model_randomforest.joblib
│   ├── model_xgboost.joblib
│   ├── scaler.joblib
│   ├── encoder_*.joblib
│   └── full_model_bundle.joblib
│
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_model_training.ipynb
│
├── scripts/
│   ├── split_dataset.py
│   ├── train.py
│   ├── predict.py
│   └── app.py
│
├── results/                        # Après exécution
│   ├── churn_distribution.png
│   ├── tenure_distribution.png
│   ├── monthly_charges_distribution.png
│   ├── correlation_matrix.png
│   ├── confusion_matrix_random_forest.png
│   ├── confusion_matrix_xgboost.png
│   ├── roc_curve_random_forest.png
│   ├── roc_curve_xgboost.png
│   ├── model_comparison.png
│   ├── feature_importance_rf.csv
│   ├── feature_importance_xgb.csv
│   └── model_comparison_metrics.csv
│
└── requirements.txt

## Exécution complète
# 1. Installer dépendances
pip install -r requirements.txt

# 2. Diviser le dataset
python scripts/split_dataset.py

# 3. Entraîner les modèles
python scripts/train.py

# 4. Faire des prédictions
python scripts/predict.py

# 5. Lancer l'application Streamlit
streamlit run scripts/app.py