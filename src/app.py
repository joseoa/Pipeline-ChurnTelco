"""
Interfaz de usuario interactiva desarrollada con Streamlit.
Esta aplicación web actúa como cliente para consumir la API de predicción de abandono (FastAPI)
y permite a los usuarios ingresar datos de un cliente y visualizar la predicción en tiempo real.
"""
import os, requests, streamlit as st

# Configuración inicial de la página web de Streamlit
st.set_page_config(page_title="Predicción de abandono", page_icon="📉", layout="centered")

# Obtención de la URL de la API desde las variables de entorno o valor local por defecto
API_URL = os.getenv("API_URL", "http://localhost:8000")

st.title("Predicción de abandono de clientes")
st.caption("Red neuronal MLP consumida mediante una API FastAPI")

# Formulario interactivo para la captura de datos del cliente
with st.form("customer_form"):
    c1, c2 = st.columns(2)
    gender = c1.selectbox("Género", ["Male", "Female"])
    senior = c2.selectbox("Adulto mayor", [0, 1])
    partner = c1.selectbox("Pareja", ["No", "Yes"])
    dependents = c2.selectbox("Dependientes", ["No", "Yes"])
    tenure = c1.slider("Antigüedad (meses)", 0, 72, 12)
    contract = c2.selectbox("Contrato", ["Month-to-month", "One year", "Two year"])
    internet = c1.selectbox("Internet", ["DSL", "Fiber optic", "No"])
    payment = c2.selectbox("Pago", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
    monthly = c1.number_input("Cargo mensual", 0.0, 200.0, 70.0)
    total = c2.number_input("Cargo total", 0.0, 10000.0, 840.0)
    submitted = st.form_submit_button("Calcular riesgo")

# Procesamiento al hacer clic en el botón de envío del formulario
if submitted:
    # Estructuración de los datos de entrada según el esquema esperado por FastAPI (Pydantic)
    payload = {
               "gender": gender,
               "SeniorCitizen": senior,
               "Partner": partner,
               "Dependents": dependents,
               "tenure": tenure,
               "PhoneService": "Yes",
               "MultipleLines": "No",
               "InternetService": internet,
               "OnlineSecurity": "No",
               "OnlineBackup": "No",
               "DeviceProtection": "No",
               "TechSupport": "No",
               "StreamingTV": "No",
               "StreamingMovies": "No",
               "Contract": contract,
               "PaperlessBilling": "Yes",
               "PaymentMethod": payment,
               "MonthlyCharges": monthly,
               "TotalCharges": total
              }
    try:
        # Envío de la petición HTTP POST a la API de FastAPI
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=20)
        response.raise_for_status()
        result = response.json()
        
        # Preparación del texto de resultado con la probabilidad formateada
        text = f"{result['label']} — probabilidad: {result['probability']:.1%}"
        
        # Mostrar el resultado visualmente según la predicción del modelo
        if result["prediction"]:
            st.error(text)
        else:
            st.success(text)
            
        # Mostrar métrica con el tiempo que tardó el modelo en responder
        st.metric("Tiempo de inferencia", f"{result['inference_ms']} ms")
        
    except Exception as exc:
        st.error(f"No se pudo conectar con la API: {exc}")
