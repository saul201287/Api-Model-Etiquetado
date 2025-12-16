#!/bin/bash

# Script para iniciar Label Studio ML Backend con PM2
# Archivo: start_ml_backend.sh

# Configurar variables de entorno
export LABEL_STUDIO_HOST="http://3.218.184.27"
export LABEL_STUDIO_ACCESS_TOKEN="4f5135a4ac068989f553330d74273dec33e78d18"
export LABEL_STUDIO_URL="http://3.218.184.27"
export LABEL_STUDIO_API_KEY="4f5135a4ac068989f553330d74273dec33e78d18"

# Activar el entorno virtual
source /home/ubuntu/label-studio-ml-backend/venv/bin/activate

# Cambiar al directorio correcto
cd /home/ubuntu/label-studio-ml-backend/label_studio_ml/examples

# Ejecutar el comando
exec label-studio-ml start yolo
