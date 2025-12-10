import pandas as pd
import numpy as np
import matplotlib

matplotlib.use('Agg')  # CHANGEMENT ICI: Utiliser backend non-interactif
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report, roc_curve, precision_recall_curve)
import xgboost as xgb
import joblib
import warnings
import os

warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def load_data():
    print("📊 CHARGEMENT DES DONNÉES")
    print("-" * 40)

    train_path = 'data/telco_train_engineered.csv'
    test_path = 'data/telco_test_engineered.csv'

    try:
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)
    except:
        train_df = pd.read_csv('data/telco_train.csv')
        test_df = pd.read_csv('data/telco_test.csv')

    print(f"Training set: {train_df.shape}")
    print(f"Test set:     {test_df.shape}")

    print("\n📋 Aperçu training set:")
    print(train_df.head())

    print(f"\n🎯 Taux de churn training: {(train_df['Churn'] == 1).mean():.2%}")
    print(f"🎯 Taux de churn test:     {(test_df['Churn'] == 1).mean():.2%}")

    return train_df, test_df


def prepare_features(train_df, test_df):
    print("\n🔄 PRÉPARATION DES FEATURES")
    print("-" * 40)

    features = [
        'SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges',
        'Contract', 'PaymentMethod', 'PaperlessBilling',
        'InternetService', 'OnlineSecurity', 'TechSupport'
    ]

    if 'ServiceCount' in train_df.columns:
        features.append('ServiceCount')
    if 'AvgMonthlyCharge' in train_df.columns:
        features.append('AvgMonthlyCharge')
    if 'HighRisk' in train_df.columns:
        features.append('HighRisk')

    X_train = train_df[features].copy()
    X_test = test_df[features].copy()

    y_train = train_df['Churn']
    y_test = test_df['Churn']

    print(f"Features sélectionnées: {len(features)}")
    print(f"Shape X_train: {X_train.shape}")
    print(f"Shape X_test: {X_test.shape}")

    categorical_cols = X_train.select_dtypes(include=['object']).columns

    for col in categorical_cols:
        le = LabelEncoder()
        X_train[col] = le.fit_transform(X_train[col].astype(str))
        X_test[col] = le.transform(X_test[col].astype(str))
        joblib.dump(le, f'models/encoder_{col}.joblib')

    scaler = StandardScaler()
    numeric_cols = X_train.select_dtypes(include=['int64', 'float64']).columns

    X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
    X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])

    joblib.dump(scaler, 'models/scaler.joblib')

    return X_train, X_test, y_train, y_test, features


def train_random_forest(X_train, y_train):
    print("\n🌲 ENTRAÎNEMENT RANDOM FOREST")
    print("-" * 40)

    rf_model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )

    rf_model.fit(X_train, y_train)

    feature_importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': rf_model.feature_importances_
    }).sort_values('importance', ascending=False)

    print("\nTop 10 Features Importance (Random Forest):")
    for i, row in feature_importance.head(10).iterrows():
        print(f"  {row['feature']}: {row['importance']:.4f}")

    joblib.dump(rf_model, 'models/model_randomforest.joblib')
    feature_importance.to_csv('results/feature_importance_rf.csv', index=False)

    return rf_model, feature_importance


def train_xgboost(X_train, y_train):
    print("\n🚀 ENTRAÎNEMENT XGBOOST")
    print("-" * 40)

    xgb_model = xgb.XGBClassifier(
        n_estimators=150,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1,
        scale_pos_weight=len(y_train[y_train == 0]) / len(y_train[y_train == 1]),
        random_state=42,
        n_jobs=-1,
        use_label_encoder=False,
        eval_metric='logloss'
    )

    xgb_model.fit(X_train, y_train)

    joblib.dump(xgb_model, 'models/model_xgboost.joblib')

    return xgb_model


def evaluate_model(model, X_test, y_test, model_name):
    """Évalue un modèle et génère des graphiques (sans affichage)"""
    print(f"\n📊 ÉVALUATION {model_name}")
    print("-" * 40)

    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"ROC AUC:   {roc_auc:.4f}")

    # Matrice de confusion
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['No Churn', 'Churn'],
                yticklabels=['No Churn', 'Churn'],
                ax=ax)
    ax.set_title(f'Matrice de Confusion - {model_name}')
    ax.set_ylabel('Vrai')
    ax.set_xlabel('Prédit')
    plt.tight_layout()
    plt.savefig(f'results/confusion_matrix_{model_name.lower().replace(" ", "_")}.png')
    plt.close(fig)

    # Courbe ROC
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.3f})', linewidth=2)
    ax.plot([0, 1], [0, 1], 'k--', label='Random')
    ax.set_xlabel('Taux Faux Positifs')
    ax.set_ylabel('Taux Vrais Positifs')
    ax.set_title(f'Courbe ROC - {model_name}')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'results/roc_curve_{model_name.lower().replace(" ", "_")}.png')
    plt.close(fig)

    print(f"\n📋 RAPPORT DE CLASSIFICATION ({model_name}):")
    print(classification_report(y_test, y_pred, target_names=['No Churn', 'Churn']))

    return {
        'model': model_name,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc
    }


def compare_models(metrics_rf, metrics_xgb):
    print("\n" + "=" * 60)
    print("COMPARAISON DES MODÈLES")
    print("=" * 60)

    comparison_df = pd.DataFrame([metrics_rf, metrics_xgb])
    comparison_df.set_index('model', inplace=True)

    print("\nTableau comparatif:")
    print(comparison_df.round(4))

    fig, ax = plt.subplots(figsize=(10, 6))
    metrics_to_plot = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']

    x = np.arange(len(metrics_to_plot))
    width = 0.35

    rf_values = [metrics_rf[m] for m in metrics_to_plot]
    xgb_values = [metrics_xgb[m] for m in metrics_to_plot]

    ax.bar(x - width / 2, rf_values, width, label='Random Forest', alpha=0.8)
    ax.bar(x + width / 2, xgb_values, width, label='XGBoost', alpha=0.8)

    ax.set_xlabel('Métriques')
    ax.set_ylabel('Score')
    ax.set_title('Comparaison des Modèles')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_to_plot)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    for i, v in enumerate(rf_values):
        ax.text(i - width / 2, v + 0.01, f'{v:.3f}', ha='center')
    for i, v in enumerate(xgb_values):
        ax.text(i + width / 2, v + 0.01, f'{v:.3f}', ha='center')

    plt.tight_layout()
    plt.savefig('results/model_comparison.png')
    plt.close(fig)

    best_model = 'Random Forest' if metrics_rf['f1'] > metrics_xgb['f1'] else 'XGBoost'
    print(f"\n🏆 MEILLEUR MODÈLE: {best_model} (basé sur F1-Score)")

    return comparison_df


def main():
    print("=" * 60)
    print("PROJET DE PRÉDICTION DE CHURN - ENTRAÎNEMENT")
    print("=" * 60)

    os.makedirs('models', exist_ok=True)
    os.makedirs('results', exist_ok=True)

    train_df, test_df = load_data()

    X_train, X_test, y_train, y_test, features = prepare_features(train_df, test_df)

    rf_model, rf_features = train_random_forest(X_train, y_train)

    xgb_model = train_xgboost(X_train, y_train)

    metrics_rf = evaluate_model(rf_model, X_test, y_test, "Random Forest")

    metrics_xgb = evaluate_model(xgb_model, X_test, y_test, "XGBoost")

    comparison_df = compare_models(metrics_rf, metrics_xgb)

    comparison_df.to_csv('results/model_comparison_metrics.csv')

    model_bundle = {
        'rf_model': rf_model,
        'xgb_model': xgb_model,
        'features': features,
        'metrics_rf': metrics_rf,
        'metrics_xgb': metrics_xgb,
        'comparison': comparison_df
    }

    joblib.dump(model_bundle, 'models/full_model_bundle.joblib')

    print("\n" + "=" * 60)
    print("✅ ENTRAÎNEMENT TERMINÉ AVEC SUCCÈS")
    print("=" * 60)
    print(f"\n📁 RÉSULTATS SAUVEGARDÉS:")
    print("• models/model_randomforest.joblib")
    print("• models/model_xgboost.joblib")
    print("• models/full_model_bundle.joblib")
    print("• results/feature_importance_rf.csv")
    print("• results/model_comparison_metrics.csv")
    print("• results/confusion_matrix_random_forest.png")
    print("• results/confusion_matrix_xgboost.png")
    print("• results/roc_curve_random_forest.png")
    print("• results/roc_curve_xgboost.png")
    print("• results/model_comparison.png")


if __name__ == '__main__':
    main()