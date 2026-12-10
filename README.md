# Sistema de Predicción de Abandono de Clientes (Telco Churn)

Este proyecto es una solución integral y reproducible de extremo a extremo (End-to-End) para predecir el abandono (churn) de clientes en una empresa de telecomunicaciones. Incluye el entrenamiento del modelo usando redes neuronales, el empaquetado del modelo, una API REST de alto rendimiento y una interfaz de usuario interactiva y amigable.

## Estructura del Repositorio

Para el correcto funcionamiento del proyecto, mantén la siguiente estructura de directorios en tu repositorio de GitHub:

```text
Pipeline_TelcoChurn/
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
├── results/                       # Archivos con las métricas del entrenamiento  
├── src/
│   ├── app.py                     # Frontend: Interfaz gráfica web con Streamlit
│   ├── api.py                     # Backend: API REST desarrollada con FastAPI
│   └── train.py                   # Script de entrenamiento del modelo
├── app.py                         # Archivo de inicio para la aplicación en Streamlite
├── Dockerfile                     # Archivo de configuración de Docker container
├── requirements.txt               # Dependencias de Python necesarias
└── README.md                      # Documentación del proyecto
```

---

## Requisitos Previos

Instala Python 3.10 o superior en tu máquina local antes de comenzar.

El archivo **`requirements.txt`** debe contener las siguientes dependencias de forma flexible para evitar errores de compilación con Docker:
```text
pandas==2.2.3
numpy
scikit-learn==1.6.1
matplotlib==3.9.3
seaborn==0.13.2
fastapi==0.115.6
uvicorn[standard]==0.34.0
pydantic==2.10.4
streamlit==1.41.1
requests==2.32.3
python-multipart==0.0.20
python-docx==1.1.2
```

---


## ☁️ Opción 1: Despliegue en la Nube (FastAPI en HF Spaces + Streamlit Cloud)

Este método utiliza GitHub como base para desplegar los servicios en plataformas gratuitas especializadas.

### Paso 1: Desplegar FastAPI en Hugging Face Spaces
1. Regístrate o inicia sesión en [Hugging Face](https://huggingface.co/).
2. Crea un nuevo **Space** haciendo clic en **New Space**.
3. Configura el Space de la siguiente manera:
   * **Space Name:** `api-churn` (o el nombre que prefieras).
   * **SDK:** Selecciona **Docker** (Hugging Face Spaces no tiene SDK nativo directo para FastAPI sin Docker, o puedes usar la plantilla preconfigurada de FastAPI).
   * *Alternativa rápida sin Docker:* Puedes seleccionar el SDK **Gradio** o **Streamlit** y correr FastAPI en segundo plano, pero lo ideal es usar la opción de **Docker** eligiendo la plantilla oficial de **FastAPI**.
4. Sube tu archivo `src/api.py`, el modelo `models/churn_model.pkl` y tu `requirements.txt` siguiendo las instrucciones de Hugging Face.
    Estructura de archivos para el Space
    Para este despliegue, tu proyecto o la rama que subas al Space debe tener la siguiente estructura mínima en la raíz del repositorio:

    ```text
    .
    ├── app.py                 # Archivo de FastAPI (originalmente src/api.py)
    ├── models/
    │   └── churn_model.pkl    # El modelo entrenado
    ├── requirements.txt       # Las dependencias de Python
    └── Dockerfile             # El archivo de configuración de Docker
    ```
    Puedes subir los archivos directamente desde la interfaz web de Hugging Face usando el botón **Files** -> **Add file** -> **Upload files**, o mediante Git:

    ```bash
    # Clonar tu nuevo Space localmente (reemplaza con tu usuario y nombre de space)
    git clone https://huggingface.co/spaces/TU_USUARIO/telco-churn-api

    # Copiar tus archivos (app.py, requirements.txt, Dockerfile, y la carpeta models/) dentro de esa carpeta
    # ...

    # Subir los cambios
    git add .
    git commit -m "Despliegue inicial con Docker compatible"
    git push
    ```

5. Copia la URL pública de la aplicación de tu Space (ej. `https://<tu-usuario>-api-churn.hf.space`).

### Paso 2: Desplegar la Interfaz en Streamlit Community Cloud
1. Regístrate en [Streamlit Community Cloud](https://streamlit.io/cloud) e inicia sesión con tu cuenta de GitHub.
2. Haz clic en **New app**.
3. Configura los parámetros de despliegue vinculando tu repositorio de GitHub:
   * **Repository:** Selecciona tu repositorio de GitHub `mi-proyecto-churn`.
   * **Branch:** Selecciona tu rama principal (generalmente `main` o `master`).
   * **Main file path:** Escribe `src/app.py`.
4. Configura la variable de entorno para conectar el cliente con la API de Hugging Face Spaces:
   * Antes de desplegar, haz clic en **Advanced settings...**.
   * En el cuadro de **Secrets**, añade la variable de entorno necesaria:
     ```toml
     API_URL = "https://<tu-usuario>-api-churn.hf.space"
     ```
5. Haz clic en **Deploy**.

¡Ambos servicios estarán completamente operativos y en línea de forma gratuita!


-------------------------------------




## 🚀 Opción 2: Ejecución en Entorno Local

Sigue estos pasos para ejecutar tanto el backend (API) como el frontend (Streamlit) en tu computadora local:

### 1. Clonar el repositorio y acceder a él
```bash
git clone <url-de-tu-repositorio-github>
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
```bash
uvicorn src.api:app --reload
```
La API estará disponible en `http://127.0.0.1:8000`. Puedes probar los endpoints en `http://127.0.0.1:8000/docs`.

### 5. Iniciar la Interfaz de Usuario (Streamlit)
Abre **una nueva pestaña de la terminal**, activa de nuevo el entorno virtual e inicia la interfaz de Streamlit:
```bash
streamlit run src/app.py
```
Esto abrirá tu navegador en `http://localhost:8501` listo para realizar predicciones.

---
