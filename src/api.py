"""
API REST para la predicción de abandono de clientes (Churn).
Este script define un servicio web utilizando FastAPI que carga el modelo entrenado
y expone un punto de acceso (endpoint) para realizar predicciones individuales en tiempo real.
"""
from pathlib import Path
import pickle, time
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import pandas as pd

# Resolución robusta de rutas tanto para local (src/api.py) como para Docker (app.py)
CURRENT_DIR = Path(__file__).resolve().parent if '__file__' in locals() else Path('.').resolve()

# Buscar el modelo de forma flexible en el directorio actual o en el padre
MODEL_PATH = CURRENT_DIR / "models/churn_model.pkl"
if not MODEL_PATH.exists():
    MODEL_PATH = CURRENT_DIR.parent / "models/churn_model.pkl"

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# Inicialización de la aplicación FastAPI
app = FastAPI(title="API de predicción de abandono", version="1.0.0")

# Configuración de CORS para permitir peticiones desde cualquier origen y cliente
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class Customer(BaseModel):
    """
    Esquema de datos de entrada utilizando Pydantic para validar los datos del cliente.
    Define los tipos esperados, valores por defecto y restricciones de rangos.
    """
    gender: str = "Male"
    SeniorCitizen: int = Field(0, ge=0, le=1)
    Partner: str = "No"
    Dependents: str = "No"
    tenure: int = Field(12, ge=0, le=100)
    PhoneService: str = "Yes"
    MultipleLines: str = "No"
    InternetService: str = "Fiber optic"
    OnlineSecurity: str = "No"
    OnlineBackup: str = "No"
    DeviceProtection: str = "No"
    TechSupport: str = "No"
    StreamingTV: str = "No"
    StreamingMovies: str = "No"
    Contract: str = "Month-to-month"
    PaperlessBilling: str = "Yes"
    PaymentMethod: str = "Electronic check"
    MonthlyCharges: float = Field(70.0, ge=0)
    TotalCharges: float = Field(840.0, ge=0)

@app.get("/")
def root():
    """
    Punto de acceso raíz para verificar el estado de salud del servicio.
    """
    return {"service": "churn-api", "status": "ok", "docs": "/docs"}

@app.post("/predict")
def predict(customer: Customer):
    """
    Punto de acceso POST que recibe la información del cliente,
    la transforma a DataFrame y devuelve la predicción con su probabilidad.
    """
    start = time.perf_counter()

    # Convertir el objeto Pydantic a diccionario compatible con Pandas
    data = customer.model_dump() if hasattr(customer, "model_dump") else customer.dict()
    frame = pd.DataFrame([data])

    # Realizar predicción y cálculo de probabilidad de abandono
    pred = int(model.predict(frame)[0])
    probability = float(model.predict_proba(frame)[0,1])

    return {
            "prediction": pred,
            "label": "Riesgo alto" if pred else "Riesgo bajo",
            "probability": round(probability, 4),
            "inference_ms": round((time.perf_counter()-start)*1000, 3)
           }