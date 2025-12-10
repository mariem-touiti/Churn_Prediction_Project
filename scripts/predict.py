import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder
import warnings

warnings.filterwarnings('ignore')


def load_models():
    print("📦 Chargement des modèles...")

    rf_model = joblib.load('models/model_randomforest.joblib')
    xgb_model = joblib.load('models/model_xgboost.joblib')
    scaler = joblib.load('models/scaler.joblib')

    return rf_model, xgb_model, scaler


def preprocess_new_data(df, scaler):
    df = df.copy()

    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(0)

    if 'tenure' in df.columns and 'MonthlyCharges' in df.columns:
        df['AvgMonthlyCharge'] = df.apply(
            lambda x: x['TotalCharges'] / x['tenure'] if x['tenure'] > 0 else x['MonthlyCharges'],
            axis=1
        )

    services = ['PhoneService', 'OnlineSecurity', 'OnlineBackup',
                'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']
    available_services = [s for s in services if s in df.columns]
    if available_services:
        df['ServiceCount'] = df[available_services].apply(lambda x: (x == 'Yes').sum(), axis=1)

    if 'tenure' in df.columns and 'MonthlyCharges' in df.columns:
        df['HighRisk'] = ((df['tenure'] < 12) & (df['MonthlyCharges'] > 70)).astype(int)

    features = [
        'SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges',
        'Contract', 'PaymentMethod', 'PaperlessBilling',
        'InternetService', 'OnlineSecurity', 'TechSupport'
    ]

    if 'ServiceCount' in df.columns:
        features.append('ServiceCount')
    if 'AvgMonthlyCharge' in df.columns:
        features.append('AvgMonthlyCharge')
    if 'HighRisk' in df.columns:
        features.append('HighRisk')

    X = df[features].copy()

    categorical_cols = X.select_dtypes(include=['object']).columns

    for col in categorical_cols:
        try:
            le = joblib.load(f'models/encoder_{col}.joblib')
            X[col] = le.transform(X[col].astype(str))
        except:
            X[col] = X[col].astype('category').cat.codes

    numeric_cols = X.select_dtypes(include=['int64', 'float64']).columns
    X[numeric_cols] = scaler.transform(X[numeric_cols])

    return X


def predict_churn(df, threshold=0.5):
    rf_model, xgb_model, scaler = load_models()

    X_processed = preprocess_new_data(df, scaler)

    rf_proba = rf_model.predict_proba(X_processed)[:, 1]
    xgb_proba = xgb_model.predict_proba(X_processed)[:, 1]

    ensemble_proba = (rf_proba + xgb_proba) / 2

    rf_pred = (rf_proba >= threshold).astype(int)
    xgb_pred = (xgb_proba >= threshold).astype(int)
    ensemble_pred = (ensemble_proba >= threshold).astype(int)

    results = pd.DataFrame({
        'RF_Probability': rf_proba,
        'RF_Prediction': rf_pred,
        'RF_Label': np.where(rf_pred == 1, 'Churn', 'No Churn'),
        'XGB_Probability': xgb_proba,
        'XGB_Prediction': xgb_pred,
        'XGB_Label': np.where(xgb_pred == 1, 'Churn', 'No Churn'),
        'Ensemble_Probability': ensemble_proba,
        'Ensemble_Prediction': ensemble_pred,
        'Ensemble_Label': np.where(ensemble_pred == 1, 'Churn', 'No Churn')
    })

    print("\n📊 STATISTIQUES DE PRÉDICTION:")
    print(f"Nombre de clients: {len(df)}")
    print(f"Seuil de décision: {threshold}")
    print(f"\nPrédictions Random Forest:")
    print(f"  • Churn prédit: {rf_pred.sum()} clients ({rf_pred.mean():.1%})")
    print(f"\nPrédictions XGBoost:")
    print(f"  • Churn prédit: {xgb_pred.sum()} clients ({xgb_pred.mean():.1%})")
    print(f"\nPrédictions Ensemble:")
    print(f"  • Churn prédit: {ensemble_pred.sum()} clients ({ensemble_pred.mean():.1%})")

    return results


def main():
    print("=" * 60)
    print("SYSTÈME DE PRÉDICTION DE CHURN")
    print("=" * 60)

    new_client = pd.DataFrame([{
        'SeniorCitizen': 0,
        'tenure': 5,
        'MonthlyCharges': 89.0,
        'TotalCharges': 445.0,
        'Contract': 'Month-to-month',
        'PaymentMethod': 'Electronic check',
        'PaperlessBilling': 'Yes',
        'InternetService': 'Fiber optic',
        'PhoneService': 'Yes',
        'OnlineSecurity': 'No',
        'OnlineBackup': 'No',
        'DeviceProtection': 'No',
        'TechSupport': 'No',
        'StreamingTV': 'Yes',
        'StreamingMovies': 'Yes'
    }])

    print("\n📋 DONNÉES DU CLIENT:")
    print(new_client.to_string(index=False))

    results = predict_churn(new_client, threshold=0.6)

    print("\n🎯 RÉSULTATS DE PRÉDICTION:")
    print(results.to_string(index=False))

    proba = results['Ensemble_Probability'].iloc[0]
    if proba >= 0.7:
        print(f"\n🚨 ALERTE: Client à haut risque (probabilité: {proba:.1%})")
        print("Recommandation: Contact immédiat + offre de rétention")
    elif proba >= 0.4:
        print(f"\n⚠️  ATTENTION: Risque modéré (probabilité: {proba:.1%})")
        print("Recommandation: Suivi rapproché + communication proactive")
    else:
        print(f"\n✅ FAIBLE RISQUE (probabilité: {proba:.1%})")
        print("Recommandation: Maintenance de la relation")


if __name__ == '__main__':
    main()