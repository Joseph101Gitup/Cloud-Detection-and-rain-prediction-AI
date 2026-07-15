import os
import logging
from django.apps import AppConfig

logger = logging.getLogger(__name__)

class PredictorConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'predictor'
    model = None
    model_error = None

    def ready(self):
        # Load the model in shell and server contexts, avoiding duplicate loads in Django's autoreloader.
        if os.environ.get('RUN_MAIN') not in (None, 'true'):
            return

        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        model_path = os.path.join(base_dir, 'xception_rainfall_model.keras')

        # Support legacy .h5 filename as a fallback
        if not os.path.exists(model_path):
            legacy_path = os.path.join(base_dir, 'xception_rainfall_model.h5')
            if os.path.exists(legacy_path):
                model_path = legacy_path
            else:
                self.model_error = f"Model file not found at '{model_path}'. Operating in fallback heuristic mode."
                logger.info(self.model_error)
                return

        try:
            import tensorflow as _tf
            from tensorflow.keras.models import load_model

            logger.info("TensorFlow available; loading Keras model from %s", model_path)
            PredictorConfig.model = load_model(model_path)
            PredictorConfig.model_error = None
            logger.info("Keras model loaded successfully.")
        except ImportError:
            PredictorConfig.model = None
            PredictorConfig.model_error = (
                "TensorFlow is not installed in this environment; running in fallback heuristic mode."
            )
            logger.warning(PredictorConfig.model_error)
        except Exception as e:
            PredictorConfig.model = None
            PredictorConfig.model_error = f"Failed to load Keras model: {e}"
            logger.error(PredictorConfig.model_error)
