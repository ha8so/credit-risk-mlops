# models/logistic_regression.py

import pandas as pd
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, roc_curve
import statsmodels.api as sm
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
from dotenv import load_dotenv

load_dotenv()


def train_logistic_regression_with_stats():
    """
    Entraîne un modèle de régression logistique avec évaluation complète :
    - Métriques ML (AUC, Recall)
    - Matrice de confusion
    - Coût métier
    - Tests statistiques (p-values, erreurs standards, AIC, etc.)
    """
    # 1. Charger les données
    german_credit = fetch_ucirepo(id=144)
    X = german_credit.data.features
    y = german_credit.data.targets['class'].map({1: 0, 2: 1})  # 0=Good, 1=Bad

    # 2. Renommer les colonnes
    column_mapping = {
        'Attribute1': 'checking_account_status',
        'Attribute2': 'duration_months',
        'Attribute3': 'credit_history',
        'Attribute4': 'purpose',
        'Attribute5': 'credit_amount',
        'Attribute6': 'savings_account_bonds',
        'Attribute7': 'present_employment_since',
        'Attribute8': 'installment_rate_pct',
        'Attribute9': 'personal_status_sex',
        'Attribute10': 'other_debtors_guarantors',
        'Attribute11': 'present_residence_since_years',
        'Attribute12': 'property',
        'Attribute13': 'age_years',
        'Attribute14': 'other_installment_plans',
        'Attribute15': 'housing',
        'Attribute16': 'existing_credits_count',
        'Attribute17': 'job_type',
        'Attribute18': 'people_liable_maintenance',
        'Attribute19': 'telephone',
        'Attribute20': 'foreign_worker'
    }
    X = X.rename(columns=column_mapping)

    # 3. Identifier les variables catégorielles
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()

    # 4. Split AVANT encodage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # 5. Target Encoding (sur train uniquement)
    for col in categorical_cols:
        risk_map = y_train.groupby(X_train[col]).mean()
        X_train[f"{col}_risk"] = X_train[col].map(risk_map)
        X_test[f"{col}_risk"] = X_test[col].map(risk_map)
        X_test[f"{col}_risk"].fillna(y_train.mean(), inplace=True)

    X_train = X_train.drop(categorical_cols, axis=1)
    X_test = X_test.drop(categorical_cols, axis=1)

    # 6. Entraîner avec sklearn (pour prédiction + MLflow)
    model_sklearn = LogisticRegression(max_iter=1000, random_state=42)
    model_sklearn.fit(X_train, y_train)

    # 7. Évaluer avec sklearn
    y_pred = model_sklearn.predict(X_test)
    y_proba = model_sklearn.predict_proba(X_test)[:, 1]

    auc_score = roc_auc_score(y_test, y_proba)
    report = classification_report(y_test, y_pred, output_dict=True)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    business_cost = 5 * fn + 1 * fp

    print("📊 === Métriques ML ===")
    print(f"AUC : {auc_score:.3f}")
    print(f"Recall (Bad) : {report['1']['recall']:.3f}")
    print(f"F1-Score (Bad) : {report['1']['f1-score']:.3f}")
    print(f"\n🧮 Matrice de confusion :")
    print(f"  TN={tn}, FP={fp}")
    print(f"  FN={fn}, TP={tp}")
    print(f"\n💰 Coût métier total = {business_cost} (Faux 'Good' : {fn} × 5)")

    # 8. Tracer ET loguer la courbe ROC dans MLflow
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.figure(figsize=(6, 4))
    plt.plot(fpr, tpr, label=f'ROC (AUC = {auc_score:.3f})', color='darkorange')
    plt.plot([0, 1], [0, 1], 'k--', label='Random')
    plt.xlabel('False Positive Rate (FPR)')
    plt.ylabel('True Positive Rate (TPR)')
    plt.title('ROC Curve - Logistic Regression')
    plt.legend()
    plt.grid(True)
    mlflow.log_figure(plt.gcf(), "roc_curve.png")
    plt.close()

    # 9. Entraîner avec statsmodels (pour tests statistiques)
    X_train_sm = sm.add_constant(X_train)
    model_sm = sm.Logit(y_train, X_train_sm)
    result = model_sm.fit(disp=0)

    print("\n📈 === Tests statistiques (statsmodels) ===")
    print(result.summary())

    # 10. Préparer les métriques à retourner
    metrics = {
        "auc": auc_score,
        "recall_bad": report['1']['recall'],
        "f1_bad": report['1']['f1-score'],
        "business_cost": business_cost,
        "fn": fn,
        "fp": fp
    }
    return model_sklearn, metrics, X_test


# 11. Exécution principale
if __name__ == "__main__":
    mlflow.set_tracking_uri("databricks")
    mlflow.set_experiment("/Users/hamzaboukhrys4@gmail.com/credit-risk-comparison")

    with mlflow.start_run(run_name="LogisticRegression_Stats_Credit_Risk") as run:
        model, metrics, X_test = train_logistic_regression_with_stats()

        # Loguer les métriques et paramètres
        mlflow.log_metrics(metrics)
        mlflow.log_params({
            "max_iter": 1000,
            "solver": "lbfgs"
        })

        # 🔧 Créer une signature EXPLICITE (obligatoire pour Unity Catalog)
        # Pour les modèles sklearn tabulaires → utiliser ColSpec
        feature_names = X_test.columns.tolist()
        from mlflow.models.signature import ModelSignature
        from mlflow.types.schema import Schema
        from mlflow.types import ColSpec

        input_schema = Schema([
            ColSpec("double", name) for name in feature_names
        ])
        output_schema = Schema([
            ColSpec("double", "prediction")
        ])
        signature = ModelSignature(inputs=input_schema, outputs=output_schema)

        # ✅ Logguer le modèle AVEC signature, SANS input_example
        mlflow.sklearn.log_model(
            model,
            artifact_path="logistic-regression-model",
            signature=signature
        )

        print(f"\n✅ Modèle Logistic Regression logué dans MLflow ! AUC = {metrics['auc']:.3f}")

    # 🔁 Enregistrer le modèle APRÈS la fin du run
    model_uri = f"runs:/{run.info.run_id}/logistic-regression-model"
    try:
        # ⚠️ Remplace par ton vrai chemin Unity Catalog
        registered_model = mlflow.register_model(
            model_uri,
            "mlops_dev.credit_risk.logistic_credit_risk"
        )
        print(f"✅ Modèle enregistré dans Unity Catalog sous le nom : {registered_model.name}")
    except Exception as e:
        print(f"⚠️ Erreur lors de l'enregistrement (peut être ignorée si tu veux le faire via l'UI) : {e}")