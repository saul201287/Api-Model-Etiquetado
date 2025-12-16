import os
import logging
from typing import List, Dict, Optional
import requests
from urllib.parse import urlparse

from label_studio_ml.model import LabelStudioMLBase
from label_studio_ml.response import ModelResponse

from control_models.base import ControlModel
from control_models.rectangle_labels_obb import RectangleLabelsObbModel

# Configuración de Label Studio
LABEL_STUDIO_HOST = os.getenv('LABEL_STUDIO_HOST', 'https://jacot.nativox.lat')
LABEL_STUDIO_ACCESS_TOKEN = os.getenv('LABEL_STUDIO_ACCESS_TOKEN', '4f5135a4ac068989f553330d74273dec33e78d18')
LABEL_STUDIO_URL = os.getenv('LABEL_STUDIO_URL', 'https://jacot.nativox.lat')
LABEL_STUDIO_API_KEY = os.getenv('LABEL_STUDIO_API_KEY', '4f5135a4ac068989f553330d74273dec33e78d18')

# Credenciales HTTP básicas para Nginx
HTTP_BASIC_USER = os.getenv('HTTP_BASIC_USER', 'admin')
HTTP_BASIC_PASS = os.getenv('HTTP_BASIC_PASS', '$apr1$masrandom$hashdeladminpass')

logger = logging.getLogger(__name__)
if not os.getenv("LOG_LEVEL"):
    logger.setLevel(logging.INFO)


class YOLO(LabelStudioMLBase):
    """Label Studio ML Backend based on Ultralytics YOLO"""

    def setup(self):
        """Configure any parameters of your model here"""
        self.set("model_version", "yolo")
        # Configurar el host de Label Studio
        self.label_studio_host = LABEL_STUDIO_HOST
        self.label_studio_token = LABEL_STUDIO_ACCESS_TOKEN
        
        # Configurar variables de entorno para el SDK
        os.environ['LABEL_STUDIO_HOST'] = LABEL_STUDIO_HOST
        os.environ['LABEL_STUDIO_ACCESS_TOKEN'] = LABEL_STUDIO_ACCESS_TOKEN
        os.environ['LABEL_STUDIO_URL'] = LABEL_STUDIO_URL
        os.environ['LABEL_STUDIO_API_KEY'] = LABEL_STUDIO_API_KEY
        
        # Variables adicionales para autenticación
        os.environ['LABEL_STUDIO_ML_BACKEND_V2_API_KEY'] = LABEL_STUDIO_ACCESS_TOKEN
        os.environ['LABEL_STUDIO_API_TOKEN'] = LABEL_STUDIO_ACCESS_TOKEN  # Alternativa
        
        # Configurar headers por defecto
        import requests
        session = requests.Session()
        session.headers.update({
            'Authorization': f'Token {LABEL_STUDIO_ACCESS_TOKEN}'
        })
        requests.sessions.Session = lambda: session
        
        # Configurar headers para autenticación en descargas
        os.environ['LABEL_STUDIO_ML_BACKEND_V2_API_KEY'] = LABEL_STUDIO_ACCESS_TOKEN
        
        # Configurar credenciales HTTP básicas
        if HTTP_BASIC_USER and HTTP_BASIC_PASS:
            import base64
            credentials = base64.b64encode(f"{HTTP_BASIC_USER}:{HTTP_BASIC_PASS}".encode()).decode()
            os.environ['LABEL_STUDIO_BASIC_AUTH'] = f"Basic {credentials}"
            logger.info("Credenciales HTTP básicas configuradas")
        
        logger.info(f"Label Studio host configurado: {self.label_studio_host}")
        logger.info(f"Token configurado: {self.label_studio_token[:10]}...")

    def detect_control_models(self) -> List[ControlModel]:
        """
        Detect control models based on the labeling config.
        This version accepts any <RectangleLabels> control connected to an image.
        """
        control_models = []

        for control in self.label_interface.controls:
            # Skip if no toName
            if not control.to_name:
                logger.warning(
                    f'{control.tag} "{control.name}" has no "toName" attribute, skipping it'
                )
                continue

            # Accept any RectangleLabels tag (even without rotation)
            if control.tag.lower() == "rectanglelabels":
                logger.info(f"Detected RectangleLabels control: {control.name}")
                instance = RectangleLabelsObbModel.create(self, control)

                if not instance:
                    logger.debug(
                        f"No instance created for control '{control.tag}' ({control.name})"
                    )
                    continue

                if not instance.label_map:
                    logger.error(
                        f"No label map built for the '{control.tag}' control tag '{instance.from_name}'.\n"
                        f"This usually means your Label Studio config labels do not match the model's labels.\n"
                        f"Check that the <Label value='...'> names match the YOLO model class names.\n"
                        f"Labels in your labeling config:\n"
                        f"  {str(control.labels_attrs)}\n"
                        f"YOLO model labels:\n"
                        f"  {list(instance.model.names.values())}"
                    )
                    continue

                control_models.append(instance)

        if not control_models:
            raise ValueError(
                f"No suitable RectangleLabels controls detected in the label config:\n{self.label_config}"
            )

        return control_models

    def predict(
        self, tasks: List[Dict], context: Optional[Dict] = None, **kwargs
    ) -> ModelResponse:
        """Run YOLO predictions on the tasks"""
        logger.info(f"Run prediction on {len(tasks)} tasks, project ID = {self.project_id}")
        control_models = self.detect_control_models()

        predictions = []
        for task in tasks:
            # Asegurar que la URL de la imagen sea absoluta
            task_copy = task.copy()
            if 'data' in task_copy and 'image' in task_copy['data']:
                image_path = task_copy['data']['image']
                if image_path.startswith('/'):
                    task_copy['data']['image'] = f"{self.label_studio_host}{image_path}"
                    logger.debug(f"URL convertida: {image_path} -> {task_copy['data']['image']}")
            
            regions = []
            for model in control_models:
                path = model.get_path(task_copy)
                regions += model.predict_regions(path)

            # Calculate average score
            all_scores = [region["score"] for region in regions if "score" in region]
            avg_score = sum(all_scores) / max(len(all_scores), 1)

            prediction = {
                "result": regions,
                "score": avg_score,
                "model_version": self.model_version,
            }
            predictions.append(prediction)

        return ModelResponse(predictions=predictions)

    def fit(self, event, data, **kwargs):
        """
        Called when an annotation is created/updated or when "Start training" is clicked.
        """
        results = {}
        control_models = self.detect_control_models()
        for model in control_models:
            training_result = model.fit(event, data, **kwargs)
            results[model.from_name] = training_result

        return results
