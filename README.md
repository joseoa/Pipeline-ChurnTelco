# Sistema de Predicción de Abandono de Clientes (Telco Churn)

Este proyecto es una solución integral y reproducible de extremo a extremo (End-to-End) para predecir el abandono (churn) de clientes en una empresa de telecomunicaciones. 
Incluye el entrenamiento del modelo usando redes neuronales, el empaquetado del modelo, una API REST de alto rendimiento y una interfaz de usuario interactiva y amigable.

## Estructura del Repositorio

Para el correcto funcionamiento del proyecto, mantén la siguiente estructura de directorios:

```text
mi-proyecto-churn/
├── data/                          # Directorio de trabajo para procesar el dataset
│   └── processed                  # Dataset procesados
│       └── data_quality.json      # Resultados de la limpieza del dataset
│       └── telco_churn_clean.csv  # Dataset procesado y limpio
│   └── raw
│       └── telco_churn.csv        # Dataset original
├── models/
│   └── churn_model.pkl            # Modelo entrenado (.pkl)
├── notebooks/
│   └── train_nb.ipynb             # Notebook para entrenar el modelo en colab
├── results/                       # Archivos con las metricas del entrenamiento  
├── src/
│   ├── app.py                     # Frontend: Interfaz gráfica web con Streamlit
│   ├── api.py                     # Backend: API REST desarrollada con FastAPI
│   └── train.py                   # Script de entrenamiento del modelo
├── requirements.txt               # Dependencias de Python necesarias
└── README.md                      # Documentación del proyecto
```

---

## Requisitos Previos

Instala Python 3.9 o superior en tu máquina local antes de comenzar.

El archivo `requirements.txt` debe contener las siguientes dependencias:
```text
fastapi
uvicorn
pydantic
pandas
scikit-learn
streamlit
requests
```

---

##  Opción 1: Ejecución en Entorno Local

Sigue estos pasos para ejecutar tanto el backend (API) como el frontend (Streamlit) en tu computadora local:

### 1. Clonar el repositorio y acceder a él
```bash
git clone <url-de-tu-repositorio>
cd mi-proyecto-churn
```

### 2. Crear y activar un entorno virtual
*   **En macOS y Linux:**
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```
*   **En Windows:**
    ```cmd
    python -m venv venv
    venv\Scripts\activate
    ```

### 3. Instalar dependencias
```bash
pip install -r requirements.txt
```

### 4. Iniciar el Backend (FastAPI)
Inicia el servidor local de la API ejecutando:
```bash
uvicorn app.main:app --reload
```
La API estará disponible en `http://127.0.0.1:8000`. Puedes probar los endpoints de manera interactiva en `http://127.0.0.1:8000/docs`.

### 5. Iniciar la Interfaz de Usuario (Streamlit)
Abre **una nueva pestaña de la terminal**, activa de nuevo el entorno virtual e inicia la interfaz de Streamlit:
```bash
streamlit run app/streamlit_app.py
```
Esto abrirá de forma automática tu navegador web en `http://localhost:8501` con la interfaz lista para recibir datos y realizar predicciones.

---

##  Opción 2: Despliegue en la Nube (GitHub + Render)

Este método te permite tener tu aplicación accesible públicamente en internet de forma gratuita utilizando Render.

### Paso 1: Subir el proyecto a GitHub
Sube toda la estructura de archivos sugerida en este documento a un repositorio público o privado en tu cuenta de GitHub.

### Paso 2: Desplegar la API (FastAPI) en Render
1. Ve a [Render](https://render.com) e inicia sesión con tu cuenta de GitHub.
2. Haz clic en **New +** y elige **Web Service**.
3. Selecciona tu repositorio de GitHub.
4. Configura el servicio con estos parámetros:
   * **Name:** `api-churn`
   * **Environment:** `Python 3`
   * **Build Command:** `pip install -r requirements.txt`
   * **Start Command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
5. Haz clic en **Create Web Service**.
6. Cuando finalice el despliegue, copia la URL pública generada por Render (ej. `https://api-churn.onrender.com`).

### Paso 3: Desplegar la Interfaz (Streamlit) en Render
1. En el panel de Render, crea un nuevo **Web Service** seleccionando el mismo repositorio.
2. Configura el servicio con estos parámetros:
   * **Name:** `cliente-churn`
   * **Environment:** `Python 3`
   * **Build Command:** `pip install -r requirements.txt`
   * **Start Command:** `streamlit run app/streamlit_app.py --server.port $PORT --server.address 0.0.0.0`
3. Dirígete a la sección de **Environment** (Variables de Entorno) y añade una variable obligatoria:
   * **Key:** `API_URL`
   * **Value:** Pega aquí la URL de tu API del Paso 2 (ej. `https://api-churn.onrender.com`).
4. Haz clic en **Create Web Service**.

¡Ambos servicios estarán en línea y sincronizados automáticamente con cualquier cambio que subas a tu rama principal de GitHub!