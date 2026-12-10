"""
Entrenamiento reproducible del modelo de abandono de clientes (Churn).
Este script realiza la carga, limpieza, preprocesamiento de datos, entrenamiento
y evaluación de un clasificador de red neuronal (MLPClassifier).
"""
from pathlib import Path
import json, pickle, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Definición de rutas relativas basadas en la estructura del proyecto
ROOT = Path(__file__).resolve().parents[1] if '__file__' in locals() else Path('.').resolve()
RAW = ROOT / "data/raw/telco_churn.csv"
PROCESSED = ROOT / "data/processed"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
URL = "https://huggingface.co/datasets/labatt28/telco-customer-churn-raw/resolve/main/WA_Fn-UseC_-Telco-Customer-Churn.csv"

def load_data():
    """
    Carga los datos crudos desde el archivo local o los descarga si no existen.
    Realiza una limpieza básica convirtiendo tipos de datos y mapeando la variable objetivo.
    """
    if not RAW.exists():
        RAW.parent.mkdir(parents=True, exist_ok=True)
        df = pd.read_csv(URL)
        df.to_csv(RAW, index=False)
    else:
        df = pd.read_csv(RAW)
    
    # Convertir TotalCharges a numérico y manejar valores nulos resultantes
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    # Eliminar identificador único que no aporta al modelado
    df = df.drop(columns=["customerID"])
    # Codificar la variable objetivo (Churn) como binaria (0 o 1)
    df["Churn"] = (df["Churn"].str.strip().str.lower() == "yes").astype(int)
    return df

def build_pipeline(X):
    """
    Construye el flujo de preprocesamiento (Pipeline) y el clasificador.
    Aplica escalado a variables numéricas y codificación OneHot a categóricas.
    """
    numeric = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical = X.select_dtypes(exclude=[np.number]).columns.tolist()
    
    # Pipeline de preprocesamiento para variables numéricas y categóricas
    pre = ColumnTransformer([
                             ("num", Pipeline([
                                                ("imputer", SimpleImputer(strategy="median")),
                                                ("scaler", StandardScaler())
                                             ]), numeric),
                             ("cat", Pipeline([
                                                ("imputer", SimpleImputer(strategy="most_frequent")),
                                                ("onehot", OneHotEncoder(handle_unknown="ignore"))
                                             ]), categorical)
                            ])
    
    # Retorna el pipeline unificado con el clasificador MLP
    return Pipeline([("preprocessor", pre), ("model", MLPClassifier(max_iter=300, early_stopping=True, random_state=42))])

def main():
    """
    Función principal que ejecuta todo el flujo de trabajo:
    1. Crea directorios para almacenar salidas y artefactos.
    2. Carga y limpia el conjunto de datos.
    3. Genera un reporte de calidad de datos.
    4. Divide los datos en entrenamiento y prueba.
    5. Optimiza hiperparámetros usando GridSearchCV.
    6. Evalúa el modelo en el conjunto de prueba.
    7. Guarda el modelo, las métricas y los gráficos resultantes.
    """
    # Asegurar la existencia de las carpetas de salida
    RESULTS.mkdir(exist_ok=True, parents=True)
    MODELS.mkdir(exist_ok=True, parents=True)
    PROCESSED.mkdir(exist_ok=True, parents=True)

    # Carga y limpieza de datos
    df = load_data()
    df_clean = df.copy()
    df_clean["TotalCharges"] = df_clean["TotalCharges"].fillna(df_clean["TotalCharges"].median())
    df_clean = df_clean.drop_duplicates()
    df_clean.to_csv(PROCESSED / "telco_churn_clean.csv", index=False)

    # Registro de calidad de datos en formato JSON
    quality = {
                "rows": int(len(df_clean)),
                "columns": int(len(df_clean.columns)),
                "missing_values": int(df_clean.isna().sum().sum()),
                "duplicate_rows_removed": int(len(df) - len(df_clean)),
                "churn_rate": float(df_clean["Churn"].mean())
              }
    (PROCESSED / "data_quality.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")

    # División del conjunto de datos (80% entrenamiento, 20% prueba)
    X, y = df_clean.drop(columns="Churn"), df_clean["Churn"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.20, stratify=y, random_state=42)

    # Definición de la rejilla de parámetros para GridSearchCV
    grid = {"model__hidden_layer_sizes": [(32,), (64, 32)],
            "model__alpha": [0.0001, 0.001],
            "model__learning_rate_init": [0.001]
           }

    # Búsqueda de hiperparámetros con validación cruzada de 3 pliegues
    start = time.perf_counter()
    search = GridSearchCV(build_pipeline(X), grid, scoring="f1", cv=3, n_jobs=-1)
    search.fit(X_train, y_train)
    training_seconds = time.perf_counter() - start
    
    # Selección del mejor modelo y medición del tiempo de inferencia
    model = search.best_estimator_
    start = time.perf_counter()
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:,1]
    inference_seconds = time.perf_counter() - start

    # Cálculo de métricas de rendimiento
    metrics = {
                "accuracy": accuracy_score(y_test, pred),
                "precision": precision_score(y_test, pred),
                "recall": recall_score(y_test, pred),
                "f1": f1_score(y_test, pred),
                "roc_auc": roc_auc_score(y_test, prob),
                "training_seconds": training_seconds,
                "batch_inference_seconds": inference_seconds,
                "mean_inference_ms": inference_seconds / len(X_test) * 1000,
                "test_samples": len(X_test)
              }

    # Guardado del modelo entrenado
    with open(MODELS / "churn_model.pkl", "wb") as f: 
        pickle.dump(model, f)
        
    # Almacenamiento de metadatos, parámetros y métricas obtenidas
    (MODELS / "metadata.json").write_text(json.dumps({"features": X.columns.tolist(),
                                                      "best_params": search.best_params_,
                                                      "metrics": metrics
                                                     }, indent=2), encoding="utf-8")
                                                     
    # Guardado de reportes numéricos en formato CSV
    pd.DataFrame([metrics]).to_csv(RESULTS / "metrics.csv", index=False)
    pd.DataFrame(classification_report(y_test, pred, output_dict=True)).T.to_csv(RESULTS / "classification_report.csv")
    cm = confusion_matrix(y_test, pred)

    # Generación y guardado del gráfico de la matriz de confusión
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.title("Matriz de confusión")
    plt.xlabel("Predicción")
    plt.ylabel("Real")
    plt.tight_layout()
    plt.savefig(RESULTS / "confusion_matrix.png", dpi=160)
    plt.close()

    # Generación y guardado del gráfico de barras de métricas principales
    plt.figure(figsize=(8,4))
    sns.barplot(x=list(metrics.keys())[:5], y=list(metrics.values())[:5], color="#2f75b5")
    plt.ylim(0,1)
    plt.title("Métricas de evaluación")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(RESULTS / "metrics.png", dpi=160)
    plt.close()
    
    # Salida por consola
    print(json.dumps(metrics, indent=2))
    print(search.best_params_)

if __name__ == "__main__": 
    main()
