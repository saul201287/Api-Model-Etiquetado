import os
import logging
import json

from tqdm import tqdm
from argparse import ArgumentParser
from model import YOLO
from label_studio_sdk.client import LabelStudio
from label_studio_ml.response import ModelResponse

LABEL_STUDIO_URL = os.getenv("LABEL_STUDIO_URL", "https://jacot.nativox.lat")
LABEL_STUDIO_API_KEY = os.getenv("LABEL_STUDIO_API_KEY", "cb68b834dd788664d6dc59d85d328e9bb673d900")
PROJECT_ID = os.getenv("LABEL_STUDIO_PROJECT_ID", "5")

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def arg_parser():
    parser = ArgumentParser(description="YOLO client for Label Studio ML Backend")

    parser.add_argument(
        "--ls-url", type=str, default=LABEL_STUDIO_URL, help="Label Studio URL"
    )
    parser.add_argument(
        "--ls-api-key",
        type=str,
        default=LABEL_STUDIO_API_KEY,
        help="Label Studio API key",
    )
    parser.add_argument(
        "--project", type=str, default=PROJECT_ID, help="Label Studio Project ID"
    )
    parser.add_argument(
        "--tasks",
        type=str,
        default="tasks.json",
        help="Path to tasks JSON file with list of ids or task datas. Example: tasks.json\n"
             "String with ids separated by comma: if you provide task ids, "
             "task data will be downloaded automatically from the Label Studio instance. Example: 1,2,3",
    )
    return parser.parse_args()


class LabelStudioMLPredictor:
    def __init__(self, ls_url, ls_api_key):
        self.ls_url = ls_url.rstrip("/")  # quita el / final si lo hay
        self.ls = LabelStudio(base_url=ls_url, api_key=ls_api_key)
        logger.info(f"✅ Conectado a Label Studio: {ls_url}")

    def run(self, project, tasks):
        # inicializa proyecto
        ls = self.ls
        project = ls.projects.get(id=project)
        logger.info(f"📂 Proyecto cargado: {project.id}")

        tasks = self.prepare_tasks(ls, tasks)

        # carga modelo YOLO
        model = YOLO(project_id=str(project.id), label_config=project.label_config)
        logger.info(f"🤖 Modelo YOLO cargado")

        # predicción
        for task in tqdm(tasks, desc="🔮 Prediciendo tareas"):
            # Normalizar la URL de la imagen antes de pasársela al modelo
            if "image" in task["data"]:
                image_path = task["data"]["image"]
                if image_path.startswith("/"):  
                    # convertir ruta local en URL completa
                    task["data"]["image"] = f"{self.ls_url}{image_path}"

            response = model.predict([task])
            predictions = self.postprocess_response(model, response, task)

            # enviar predicciones a Label Studio
            if predictions:
                for prediction in predictions:
                    ls.predictions.create(
                        task=task["id"],
                        score=prediction.get("score", 0),
                        model_version=prediction.get("model_version", "none"),
                        result=prediction["result"],
                    )

        logger.info("✅ Predicciones completadas!")

    @staticmethod
    def postprocess_response(model, response, task):
        if response is None:
            logger.warning(f"⚠️ Sin predicciones para la tarea: {task}")
            return None

        # ModelResponse
        if isinstance(response, ModelResponse):
            if not response.has_model_version():
                if model.model_version:
                    response.set_version(str(model.model_version))
            else:
                response.update_predictions_version()
            response = response.model_dump()
            predictions = response.get("predictions")
        elif isinstance(response, list):
            predictions = response
        else:
            logger.error("❌ El modelo no generó predicciones válidas")
            return None

        return predictions

    @staticmethod
    def prepare_tasks(ls, tasks):
        if os.path.exists(tasks):
            with open(tasks) as f:
                tasks = json.load(f)
        else:
            tasks = tasks.split(",")
            tasks = [int(task) for task in tasks]

        assert isinstance(tasks, list), "❌ Tasks debe ser una lista"
        assert len(tasks) > 0, "❌ La lista de tareas no puede estar vacía"
        logger.info(f"📌 {len(tasks)} tareas detectadas")

        if isinstance(tasks[0], dict):
            if "data" not in tasks[0] or "id" not in tasks[0]:
                raise ValueError("❌ 'data' y 'id' deben estar en todas las tareas")
        elif isinstance(tasks[0], int):
            logger.info("⬇️ Descargando tareas desde Label Studio ...")
            tasks = [
                {"id": task_id, "data": ls.tasks.get(task_id).data}
                for task_id in tqdm(tasks)
            ]
            logger.info("📥 Descarga de tareas completada")
        else:
            raise ValueError("❌ Formato de tarea desconocido")

        return tasks


if __name__ == "__main__":
    args = arg_parser()
    predictor = LabelStudioMLPredictor(args.ls_url, args.ls_api_key)
    predictor.run(args.project, args.tasks)
