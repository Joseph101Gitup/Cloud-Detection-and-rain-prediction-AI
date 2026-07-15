import builtins
import importlib
import os
import sys
import tempfile
from unittest.mock import patch

from PIL import Image
from django.test import SimpleTestCase

from predictor.model_pipeline import (
    create_dataset_from_directory,
    get_rainfall_advisory,
    map_cloud_genera_to_rainfall_category,
)


class ModelPipelineTests(SimpleTestCase):
    def test_create_dataset_from_directory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            for class_name in ["No Rain", "Light Rain", "Heavy Rain"]:
                class_dir = os.path.join(tmpdir, class_name)
                os.makedirs(class_dir, exist_ok=True)
                for i in range(2):
                    image_path = os.path.join(class_dir, f"{class_name}_{i}.jpg")
                    Image.new("RGB", (32, 32), color=(255, 255, 255)).save(image_path)

            dataset, class_names = create_dataset_from_directory(
                tmpdir,
                img_size=(32, 32),
                batch_size=1,
                validation_split=0.0,
            )

            images, labels = next(iter(dataset))
            self.assertEqual(tuple(images.shape), (1, 32, 32, 3))
            self.assertEqual(class_names, ["No Rain", "Light Rain", "Heavy Rain"])
            self.assertEqual(tuple(labels.shape), (1,))

    def test_import_without_tensorflow(self):
        sys.modules.pop("predictor.model_pipeline", None)
        real_import = builtins.__import__

        def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "tensorflow" or name.startswith("tensorflow."):
                raise ModuleNotFoundError("No module named 'tensorflow'")
            return real_import(name, globals, locals, fromlist, level)

        with patch("builtins.__import__", side_effect=fake_import):
            module = importlib.import_module("predictor.model_pipeline")

        self.assertEqual(module.CLASS_NAMES, ["No Rain", "Light Rain", "Heavy Rain"])

    def test_scientific_mapping_and_advisory(self):
        self.assertEqual(map_cloud_genera_to_rainfall_category("Cb"), "Medium to Heavy Rain")
        self.assertEqual(map_cloud_genera_to_rainfall_category("Ci"), "No to Low Rain")
        self.assertIn("heavy", get_rainfall_advisory("Medium to Heavy Rain").lower())
