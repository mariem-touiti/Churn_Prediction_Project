import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import os
import matplotlib.pyplot as plt
import seaborn as sns

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def load_data(file_path):
    print("📁 Chargement du dataset...")
    df = pd.read_csv(file_path)
    print(f"✅ Dataset chargé: {df.shape[0]} lignes, {df.shape[1]} colonnes")
    print("\n📋 Aperçu des 5 premières lignes:")
    print(df.head())
    print("\n📊 Informations sur les colonnes:")
    print(df.info())
    return df


def preprocess_data(df):
    print("\n🔄 Prétraitement des données...")
    df_clean = df.copy()
    df_clean['TotalCharges'] = pd.to_numeric(df_clean['TotalCharges'], errors='coerce')
    df_clean['TotalCharges'] = df_clean['TotalCharges'].fillna(0)
    df_clean['Churn'] = df_clean['Churn'].map({'Yes': 1, 'No': 0})
    df_clean['SeniorCitizen'] = df_clean['SeniorCitizen'].astype(str)
    print("✅ Prétraitement terminé")
    return df_clean


def analyze_data(df):
    print("\n📈 ANALYSE EXPLORATOIRE")
    print("=" * 50)
    churn_rate = df['Churn'].mean()
    print(f"🎯 Taux de churn: {churn_rate:.2%} ({df['Churn'].sum()} clients)")

    numeric_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    print(f"\n🔢 Variables numériques: {numeric_cols}")

    categorical_cols = ['gender', 'SeniorCitizen', 'Partner', 'Dependents',
                        'PhoneService', 'MultipleLines', 'InternetService',
                        'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
                        'TechSupport', 'StreamingTV', 'StreamingMovies',
                        'Contract', 'PaperlessBilling', 'PaymentMethod']

    print(f"🔤 Variables catégorielles: {len(categorical_cols)}")
    return numeric_cols, categorical_cols


def create_visualizations(df, output_dir='results'):
    print("\n🎨 Création des visualisations...")
    os.makedirs(output_dir, exist_ok=True)

    plt.figure(figsize=(8, 6))
    df['Churn'].value_counts().plot.pie(
        autopct='%1.1f%%',
        colors=['#2E86AB', '#A23B72'],
        labels=['No Churn', 'Churn']
    )
    plt.title('Distribution du Churn')
    plt.ylabel('')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/churn_distribution.png', dpi=300)
    plt.show()

    plt.figure(figsize=(10, 6))
    plt.subplot(1, 2, 1)
    df['tenure'].hist(bins=30, edgecolor='black', alpha=0.7)
    plt.xlabel('Tenure (mois)')
    plt.ylabel('Nombre de clients')
    plt.title('Distribution de Tenure')
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    box_data = [df[df['Churn'] == 0]['tenure'], df[df['Churn'] == 1]['tenure']]
    plt.boxplot(box_data, labels=['No Churn', 'Churn'])
    plt.ylabel('Tenure (mois)')
    plt.title('Tenure vs Churn')
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{output_dir}/tenure_distribution.png', dpi=300)
    plt.show()

    plt.figure(figsize=(10, 6))
    plt.subplot(1, 2, 1)
    df['MonthlyCharges'].hist(bins=30, edgecolor='black', alpha=0.7)
    plt.xlabel('Monthly Charges ($)')
    plt.ylabel('Nombre de clients')
    plt.title('Distribution Monthly Charges')
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    box_data = [df[df['Churn'] == 0]['MonthlyCharges'], df[df['Churn'] == 1]['MonthlyCharges']]
    plt.boxplot(box_data, labels=['No Churn', 'Churn'])
    plt.ylabel('Monthly Charges ($)')
    plt.title('Monthly Charges vs Churn')
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{output_dir}/monthly_charges_distribution.png', dpi=300)
    plt.show()

    numeric_df = df[['tenure', 'MonthlyCharges', 'TotalCharges', 'Churn']]
    corr_matrix = numeric_df.corr()

    plt.figure(figsize=(8, 6))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0,
                square=True, linewidths=1, cbar_kws={"shrink": 0.8})
    plt.title('Matrice de Corrélation')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/correlation_matrix.png', dpi=300)
    plt.show()

    print(f"✅ Visualisations sauvegardées dans: {output_dir}/")


def split_dataset(df, test_size=0.2, random_state=42):
    print(f"\n🔀 Division du dataset (test_size={test_size})...")

    if 'customerID' in df.columns:
        df = df.drop(columns=['customerID'])

    X = df.drop(columns=['Churn'])
    y = df['Churn']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    train_df = pd.concat([X_train, y_train], axis=1)
    test_df = pd.concat([X_test, y_test], axis=1)

    print(f"✅ Division terminée:")
    print(f"   • Training set: {len(train_df)} lignes ({len(train_df) / len(df):.1%})")
    print(f"   • Test set:     {len(test_df)} lignes ({len(test_df) / len(df):.1%})")
    print(f"   • Churn rate training: {y_train.mean():.2%}")
    print(f"   • Churn rate test:     {y_test.mean():.2%}")

    print(f"\n🔍 Vérification stratification:")
    print(f"   Différence churn rate: {abs(y_train.mean() - y_test.mean()):.4f}")
    print(f"   Stratification réussie: {'✅ OUI' if abs(y_train.mean() - y_test.mean()) < 0.01 else '⚠️  Non'}")

    return train_df, test_df, X_train, X_test, y_train, y_test


def save_datasets(train_df, test_df, output_dir='data'):
    print(f"\n💾 Sauvegarde des datasets...")

    os.makedirs(output_dir, exist_ok=True)

    train_path = os.path.join(output_dir, 'telco_train.csv')
    test_path = os.path.join(output_dir, 'telco_test.csv')

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"✅ Datasets sauvegardés:")
    print(f"   • {train_path} ({len(train_df)} lignes)")
    print(f"   • {test_path} ({len(test_df)} lignes)")

    return train_path, test_path


def main():
    print("=" * 60)
    print("DIVISION DU DATASET TELCO CUSTOMER CHURN")
    print("=" * 60)

    input_file = 'data/telco_data.csv'
    output_dir = 'data'
    results_dir = 'results'

    df = load_data(input_file)
    df_clean = preprocess_data(df)
    numeric_cols, categorical_cols = analyze_data(df_clean)
    create_visualizations(df_clean, results_dir)

    train_df, test_df, X_train, X_test, y_train, y_test = split_dataset(
        df_clean, test_size=0.2, random_state=42
    )

    train_path, test_path = save_datasets(train_df, test_df, output_dir)

    print("\n" + "=" * 60)
    print("✅ TRAITEMENT TERMINÉ AVEC SUCCÈS")
    print("=" * 60)

    print(f"\n📊 RÉSUMÉ:")
    print(f"Dataset original: {len(df)} lignes")
    print(f"Training set:     {len(train_df)} lignes ({len(train_df) / len(df):.1%})")
    print(f"Test set:         {len(test_df)} lignes ({len(test_df) / len(df):.1%})")
    print(f"Variables:        {len(df_clean.columns) - 1} features + 1 target")
    print(f"Taux de churn:    {df_clean['Churn'].mean():.2%}")

    print(f"\n📁 FICHIERS GÉNÉRÉS:")
    print(f"1. {train_path} (entraînement)")
    print(f"2. {test_path} (test)")
    print(f"3. {results_dir}/churn_distribution.png")
    print(f"4. {results_dir}/tenure_distribution.png")
    print(f"5. {results_dir}/monthly_charges_distribution.png")
    print(f"6. {results_dir}/correlation_matrix.png")


if __name__ == '__main__':
    main()