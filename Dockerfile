# Usar una imagen oficial de Python ligera
FROM python:3.10-slim

# Establecer el directorio de trabajo dentro del contenedor
WORKDIR /code

# Copiar el archivo de requerimientos primero para aprovechar la caché de Docker
COPY ./requirements.txt /code/requirements.txt

# Instalar las dependencias de Python
RUN pip install --no-cache-dir --upgrade -r /code/requirements.txt

# Copiar el resto del código de la aplicación y el modelo
COPY ./app.py /code/app.py
COPY ./models /code/models

# Crear un directorio para que Hugging Face tenga permisos de escritura si es necesario
RUN mkdir -p /.cache && chmod -R 777 /.cache

# Comando para arrancar la API con Uvicorn en el puerto 7860 (requerido por HF Spaces)
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]