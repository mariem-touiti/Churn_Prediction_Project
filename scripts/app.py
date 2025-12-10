import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="Prédiction de Churn Client",
    page_icon="📊",
    layout="wide"
)


@st.cache_resource
def load_models():
    try:
        rf_model = joblib.load('models/model_randomforest.joblib')
        xgb_model = joblib.load('models/model_xgboost.joblib')
        scaler = joblib.load('models/scaler.joblib')
        return rf_model, xgb_model, scaler
    except:
        st.error("⚠️ Modèles non trouvés. Exécutez d'abord train.py")
        return None, None, None


def preprocess_input(df, scaler):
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


def main():
    st.title("📊 Prédiction de Churn Client")
    st.markdown("---")

    rf_model, xgb_model, scaler = load_models()

    if rf_model is None:
        return

    col1, col2 = st.columns([1, 2])

    with col1:
        st.header("🎯 Paramètres")

        threshold = st.slider(
            "Seuil de décision",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.01,
            help="Probabilité minimale pour prédire 'Churn'"
        )

        st.subheader("📁 Upload de données")
        uploaded_file = st.file_uploader(
            "Téléversez un fichier CSV",
            type=['csv'],
            help="Doit contenir les mêmes colonnes que le dataset d'entraînement"
        )

    with col2:
        st.header("📋 Saisie manuelle")

        with st.form("client_form"):
            col_a, col_b = st.columns(2)

            with col_a:
                tenure = st.number_input("Tenure (mois)", min_value=0, max_value=100, value=12)
                monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=70.0)
                total_charges = st.number_input("Total Charges ($)", min_value=0.0, value=monthly_charges * tenure)
                contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
                payment_method = st.selectbox("Payment Method",
                                              ["Electronic check", "Mailed check", "Bank transfer (automatic)",
                                               "Credit card (automatic)"])

            with col_b:
                internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
                online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
                tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
                paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
                senior_citizen = st.selectbox("Senior Citizen", ["0", "1"])

            submitted = st.form_submit_button("📊 Prédire le churn")

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.subheader("📄 Données téléversées")
        st.dataframe(df.head())

        if st.button("Prédire sur le fichier complet"):
            X_processed = preprocess_input(df, scaler)

            rf_proba = rf_model.predict_proba(X_processed)[:, 1]
            xgb_proba = xgb_model.predict_proba(X_processed)[:, 1]
            ensemble_proba = (rf_proba + xgb_proba) / 2

            results = pd.DataFrame({
                'RF_Probability': rf_proba,
                'RF_Prediction': (rf_proba >= threshold).astype(int),
                'XGB_Probability': xgb_proba,
                'XGB_Prediction': (xgb_proba >= threshold).astype(int),
                'Ensemble_Probability': ensemble_proba,
                'Ensemble_Prediction': (ensemble_proba >= threshold).astype(int)
            })

            st.subheader("📊 Résultats des prédictions")
            st.dataframe(results)

            st.download_button(
                label="📥 Télécharger les résultats",
                data=results.to_csv(index=False),
                file_name='predictions.csv',
                mime='text/csv'
            )

    if submitted:
        client_data = {
            'SeniorCitizen': senior_citizen,
            'tenure': tenure,
            'MonthlyCharges': monthly_charges,
            'TotalCharges': total_charges,
            'Contract': contract,
            'PaymentMethod': payment_method,
            'PaperlessBilling': paperless_billing,
            'InternetService': internet_service,
            'OnlineSecurity': online_security,
            'TechSupport': tech_support,
            'PhoneService': 'Yes',
            'OnlineBackup': 'No',
            'DeviceProtection': 'No',
            'StreamingTV': 'No',
            'StreamingMovies': 'No'
        }

        df = pd.DataFrame([client_data])
        X_processed = preprocess_input(df, scaler)

        rf_proba = rf_model.predict_proba(X_processed)[:, 1][0]
        xgb_proba = xgb_model.predict_proba(X_processed)[:, 1][0]
        ensemble_proba = (rf_proba + xgb_proba) / 2

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Random Forest", f"{rf_proba:.2%}",
                      delta="CHURN" if rf_proba >= threshold else "NO CHURN")

        with col2:
            st.metric("XGBoost", f"{xgb_proba:.2%}",
                      delta="CHURN" if xgb_proba >= threshold else "NO CHURN")

        with col3:
            st.metric("Ensemble", f"{ensemble_proba:.2%}",
                      delta="CHURN" if ensemble_proba >= threshold else "NO CHURN")

        fig, ax = plt.subplots(figsize=(8, 4))
        models = ['Random Forest', 'XGBoost', 'Ensemble']
        probas = [rf_proba, xgb_proba, ensemble_proba]

        bars = ax.bar(models, probas, color=['skyblue', 'lightgreen', 'salmon'])
        ax.axhline(y=threshold, color='red', linestyle='--', label=f'Seuil ({threshold})')
        ax.set_ylabel('Probabilité de Churn')
        ax.set_title('Comparaison des Modèles')
        ax.set_ylim(0, 1)

        for bar, proba in zip(bars, probas):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2., height,
                    f'{proba:.2%}', ha='center', va='bottom')

        ax.legend()
        st.pyplot(fig)

        if ensemble_proba >= 0.7:
            st.error(f"🚨 ALERTE: Client à haut risque ({ensemble_proba:.1%})")
            st.info("**Actions recommandées:**\n- Contact immédiat\n- Offre spéciale de rétention\n- Revue du contrat")
        elif ensemble_proba >= 0.4:
            st.warning(f"⚠️  Attention: Risque modéré ({ensemble_proba:.1%})")
            st.info("**Actions recommandées:**\n- Contact dans les 48h\n- Offre promotionnelle\n- Suivi rapproché")
        else:
            st.success(f"✅ Faible risque ({ensemble_proba:.1%})")
            st.info(
                "**Actions recommandées:**\n- Communication régulière\n- Programme fidélité\n- Offres personnalisées")

    st.sidebar.title("📈 À propos")
    st.sidebar.info("""
    **Système de prédiction de churn client**

    Modèles utilisés:
    - Random Forest
    - XGBoost
    - Ensemble (moyenne)

    **Comment utiliser:**
    1. Ajustez le seuil de décision
    2. Saisissez les données client
    3. Cliquez sur 'Prédire le churn'

    **Ou:** Téléversez un fichier CSV
    """)


if __name__ == '__main__':
    main()