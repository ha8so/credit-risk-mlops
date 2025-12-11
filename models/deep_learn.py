# models/deep_learning_model.py

import pandas as pd
import numpy as np
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, roc_curve
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
import mlflow
import mlflow.keras
from dotenv import load_dotenv

load_dotenv()


def train_mlp():
    """
    Entraîne un modèle MLP (Deep Learning) sur le dataset German Credit.
    Retourne le modèle et les métriques.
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

    # 5. Target Encoding SANS fuite de données
    for col in categorical_cols:
        risk_map = y_train.groupby(X_train[col]).mean()
        X_train[f"{col}_risk"] = X_train[col].map(risk_map)
        X_test[f"{col}_risk"] = X_test[col].map(risk_map)
        X_test[f"{col}_risk"].fillna(y_train.mean(), inplace=True)

    X_train = X_train.drop(categorical_cols, axis=1)
    X_test = X_test.drop(categorical_cols, axis=1)

    # 6. Normaliser les features numériques
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 7. Construire le modèle MLP
    model = Sequential([
        Dense(64, activation='relu', input_shape=(X_train_scaled.shape[1],)),
        Dropout(0.3),
        Dense(32, activation='relu'),
        Dropout(0.3),
        Dense(16, activation='relu'),
        Dense(1, activation='sigmoid')
    ])

    # Compiler le modèle
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    # 8. Entraîner le modèle
    print("🚀 Entraînement du MLP...")
    history = model.fit(
        X_train_scaled, y_train,
        epochs=50,
        batch_size=32,
        validation_split=0.2,
        verbose=0
    )

    # 9. Évaluer
    y_proba = model.predict(X_test_scaled).flatten()
    y_pred = (y_proba > 0.5).astype(int)

    auc_score = roc_auc_score(y_test, y_proba)
    report = classification_report(y_test, y_pred, output_dict=True)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    business_cost = 5 * fn + 1 * fp

    # 10. Afficher les résultats
    print("📊 === Métriques MLP ===")
    print(f"AUC : {auc_score:.3f}")
    print(f"Recall (Bad) : {report['1']['recall']:.3f}")
    print(f"F1-Score (Bad) : {report['1']['f1-score']:.3f}")
    print(f"\n🧮 Matrice de confusion :")
    print(f"  TN={tn}, FP={fp}")
    print(f"  FN={fn}, TP={tp}")
    print(f"\n💰 Coût métier total = {business_cost} (Faux 'Good' : {fn} × 5)")

    # 11. Tracer ET loguer la courbe ROC dans MLflow
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.figure(figsize=(6, 4))
    plt.plot(fpr, tpr, label=f'ROC (AUC = {auc_score:.3f})', color='darkorange')
    plt.plot([0, 1], [0, 1], 'k--', label='Random')
    plt.xlabel('False Positive Rate (FPR)')
    plt.ylabel('True Positive Rate (TPR)')
    plt.title('ROC Curve - MLP')
    plt.legend()
    plt.grid(True)
    mlflow.log_figure(plt.gcf(), "roc_curve.png")
    plt.close()

    # 12. Préparer les métriques à retourner
    metrics = {
        "auc": auc_score,
        "recall_bad": report['1']['recall'],
        "f1_bad": report['1']['f1-score'],
        "business_cost": business_cost,
        "fn": fn,
        "fp": fp
    }
    return model, metrics, X_test_scaled


# 13. Exécution principale
if __name__ == "__main__":
    mlflow.set_tracking_uri("databricks")
    mlflow.set_experiment("/Users/hamzaboukhrys4@gmail.com/credit-risk-comparison")

    with mlflow.start_run(run_name="MLP_Credit_Risk") as run:
        model, metrics, X_test_scaled = train_mlp()

        # Loguer les métriques et paramètres
                # === LOGGING DANS MLFLOW ===
        mlflow.log_metrics(metrics)
        mlflow.log_params({
            "epochs": 50,
            "batch_size": 32,
            "learning_rate": 0.001,
            "dropout": 0.3
        })

        # 🔧 Créer une signature avec TensorSpec (obligatoire pour Keras)
        n_features = X_test_scaled.shape[1]
        feature_names = [f"feature_{i}" for i in range(n_features)]

        from mlflow.models.signature import ModelSignature
        from mlflow.types.schema import Schema
        from mlflow.types import TensorSpec
        import numpy as np

        input_schema = Schema([
            TensorSpec(np.dtype("float32"), (-1, n_features), name="input")
        ])
        output_schema = Schema([
            TensorSpec(np.dtype("float32"), (-1, 1), name="output")
        ])
        signature = ModelSignature(inputs=input_schema, outputs=output_schema)

        # ✅ Logguer le modèle AVEC signature, SANS input_example
        mlflow.keras.log_model(
            model,
            artifact_path="mlp-model",
            signature=signature
        )

        print(f"\n✅ Modèle MLP logué dans MLflow ! AUC = {metrics['auc']:.3f}")
    # 🔁 Enregistrer le modèle APRÈS la fin du run
    model_uri = f"runs:/{run.info.run_id}/mlp-model"
    try:
        registered_model = mlflow.register_model(model_uri, "credit-risk-mlp")
        print(f"✅ Modèle enregistré dans Unity Catalog sous le nom : {registered_model.name}")
    except Exception as e:
        print(f"⚠️ Erreur lors de l'enregistrement (peut être ignorée si tu veux le faire via l'UI) : {e}")