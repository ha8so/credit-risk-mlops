# test_databricks.py

from dotenv import load_dotenv
load_dotenv()

import mlflow

mlflow.set_tracking_uri("cloud")
mlflow.set_experiment("/Users/hamzaboukhrys4@gmail.com/test")

with mlflow.start_run():
    mlflow.log_param("test", "ok")
    print("✅ Connexion réussie à cloud !")