import os
import logging

from pydantic import BaseModel
from typing import Optional, List, Dict, ClassVar
from ultralytics import YOLO

from label_studio_ml.model import LabelStudioMLBase
from label_studio_ml.utils import DATA_UNDEFINED_NAME
from label_studio_sdk._extensions.label_studio_tools.core.utils.io import get_local_path
from label_studio_sdk.label_interface.control_tags import ControlTag
from label_studio_sdk.label_interface import LabelInterface

# use matplotlib plots for debug
DEBUG_PLOT = os.getenv("DEBUG_PLOT", "false").lower() in ["1", "true"]
MODEL_SCORE_THRESHOLD = float(os.getenv("MODEL_SCORE_THRESHOLD", 0.5))
DEFAULT_MODEL_ROOT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
MODEL_ROOT = os.getenv("MODEL_ROOT", DEFAULT_MODEL_ROOT)
os.makedirs(MODEL_ROOT, exist_ok=True)
ALLOW_CUSTOM_MODEL_PATH = os.getenv("ALLOW_CUSTOM_MODEL_PATH", "true").lower() in ["1", "true"]

# Global cache for YOLO models
_model_cache = {}
logger = logging.getLogger(__name__)


def get_bool(attr, attr_name, default="false"):
    return attr.get(attr_name, default).lower() in ["1", "true", "yes"]


class ControlModel(BaseModel):
    type: ClassVar[str]
    control: ControlTag
    from_name: str
    to_name: str
    value: str
    model: YOLO
    model_path: ClassVar[str]
    model_score_threshold: float = 0.5
    label_map: Optional[Dict[str, str]] = {}
    label_studio_ml_backend: LabelStudioMLBase
    project_id: Optional[str] = None

    def __init__(self, **data):
        super().__init__(**data)

    @classmethod
    def is_control_matched(cls, control) -> bool:
        raise NotImplementedError("This method should be overridden in derived classes")

    @staticmethod
    def get_from_name_for_label_map(label_interface: LabelInterface, target_name: str) -> str:
        return target_name

    @classmethod
    def create(cls, mlbackend: LabelStudioMLBase, control: ControlTag):
        from_name = control.name
        to_name = control.to_name[0]
        value = control.objects[0].value_name

        if get_bool(control.attr, "model_skip", "false"):
            logger.info(
                f"Skipping control tag '{control.tag}' with name '{from_name}', model_skip=true found"
            )
            return None

        model_score_threshold = float(
            control.attr.get("model_score_threshold")
            or control.attr.get("score_threshold")
            or MODEL_SCORE_THRESHOLD
        )

        model_path = (
            ALLOW_CUSTOM_MODEL_PATH and control.attr.get("model_path")
        ) or cls.model_path

        model = cls.get_cached_model(model_path)
        model_names = model.names.values()
        label_map_from_name = cls.get_from_name_for_label_map(mlbackend.label_interface, from_name)
        label_map = mlbackend.build_label_map(label_map_from_name, model_names)

        return cls(
            control=control,
            from_name=from_name,
            to_name=to_name,
            value=value,
            model=model,
            model_score_threshold=model_score_threshold,
            label_map=label_map,
            label_studio_ml_backend=mlbackend,
            project_id=mlbackend.project_id,
        )

    @classmethod
    def load_yolo_model(cls, filename) -> YOLO:
        path = os.path.join(MODEL_ROOT, filename)
        logger.info(f"Loading yolo model: {path}")
        model = YOLO(path)
        logger.info(f"Model {path} names:\n{model.names}")
        return model

    @classmethod
    def get_cached_model(cls, path: str) -> YOLO:
        if path not in _model_cache:
            _model_cache[path] = cls.load_yolo_model(path)
        return _model_cache[path]

    def debug_plot(self, image):
        if not DEBUG_PLOT:
            return

        import matplotlib.pyplot as plt

        plt.figure(figsize=(10, 10))
        plt.imshow(image[..., ::-1])
        plt.axis("off")
        plt.title(self.type)
        plt.show()

    def predict_regions(self, path) -> List[Dict]:
        raise NotImplementedError("This method should be overridden in derived classes")

    def fit(self, event, data, **kwargs):
        logger.warning("The fit method is not implemented for this control model")
        return False

    def get_path(self, task):
        task_path = task["data"].get(self.value) or task["data"].get(DATA_UNDEFINED_NAME)
        if task_path is None:
            raise ValueError(f"Can't load path using key '{self.value}' from task {task}")
        if not isinstance(task_path, str):
            raise ValueError(f"Path should be a string, but got {task_path}")

        # MAPEAR LA RUTA A LA UBICACIÓN REAL EN EL CONTENEDOR
        if task_path.startswith("/data/upload"):
            task_path = task_path.replace("/data/upload", "/label-studio/data/media/upload")

        # try path as local file or try to load it from Label Studio instance/download via http
        path = task_path if os.path.exists(task_path) else get_local_path(task_path, task_id=task.get("id"))

        logger.debug(f"load_image: {task_path} => {path}")
        return path
    def get_path(self, task):
        task_path = task["data"].get(self.value) or task["data"].get(DATA_UNDEFINED_NAME)
        if task_path is None:
            raise ValueError(f"Can't load path using key '{self.value}' from task {task}")
        if not isinstance(task_path, str):
            raise ValueError(f"Path should be a string, but got {task_path}")

        if task_path.startswith("/data/upload"):
            task_path = task_path.replace("/data/upload", "/label-studio/data/media/upload")

        if os.path.exists(task_path):
            path = task_path
        else:
            path = get_local_path(task_path, task_id=task.get("id"))

        logger.debug(f"load_image: {task_path} => {path}")
        return path

    def __str__(self):
        return (
            f"{self.type} from_name={self.from_name}, "
            f"label_map={self.label_map}, model_score_threshold={self.model_score_threshold}"
        )

    class Config:
        arbitrary_types_allowed = True
        protected_namespaces = ("__.*__", "_.*")
