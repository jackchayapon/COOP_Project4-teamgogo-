import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from app.layout_analysis_service import LayoutAnalysisUnavailableError, analyze_layout, detect_text_boxes
from app.model_runtime_client import ModelRuntimeUnavailableError


class LayoutAnalysisRemoteRoutingTest(unittest.TestCase):
    def test_analyze_layout_uses_remote_without_local_text_detection(self) -> None:
        image = np.zeros((20, 20, 3), dtype=np.uint8)
        remote_payload = {
            "engine": "remote",
            "model": "runtime",
            "image_width": 20,
            "image_height": 20,
            "regions": [],
        }

        with patch.dict("os.environ", {"MODEL_GATEWAY_URL": "https://gateway.example"}, clear=False), patch(
            "app.layout_analysis_service.remote_analyze_layout",
            return_value=remote_payload,
        ) as remote:
            result = analyze_layout(image)

        self.assertEqual(result, remote_payload)
        remote.assert_called_once()

    def test_detect_text_boxes_uses_remote_without_local_text_detection(self) -> None:
        image = np.zeros((20, 20, 3), dtype=np.uint8)
        remote_payload = {
            "engine": "remote",
            "model": "runtime-text-det",
            "image_width": 20,
            "image_height": 20,
            "regions": [],
        }

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as temp_file:
            image_path = temp_file.name
        try:
            cv2.imwrite(image_path, image)
            with patch.dict("os.environ", {"MODEL_GATEWAY_URL": "https://gateway.example"}, clear=False), patch(
                "app.layout_analysis_service.remote_detect_text_boxes",
                return_value=remote_payload,
            ) as remote:
                result = detect_text_boxes(image_path)
        finally:
            Path(image_path).unlink(missing_ok=True)

        self.assertEqual(result, remote_payload)
        remote.assert_called_once_with(image_path)

    def test_remote_text_detection_error_is_raised_without_local_fallback(self) -> None:
        image = np.zeros((20, 20, 3), dtype=np.uint8)

        with patch.dict("os.environ", {"MODEL_GATEWAY_URL": "https://gateway.example"}, clear=False), patch(
            "app.layout_analysis_service.remote_analyze_layout",
            side_effect=ModelRuntimeUnavailableError("remote text detection failed"),
        ):
            with self.assertRaisesRegex(LayoutAnalysisUnavailableError, "remote text detection failed"):
                analyze_layout(image)

    def test_remote_text_detection_none_is_clear_error(self) -> None:
        image = np.zeros((20, 20, 3), dtype=np.uint8)

        with patch.dict("os.environ", {"MODEL_GATEWAY_URL": "https://gateway.example"}, clear=False), patch(
            "app.layout_analysis_service.remote_analyze_layout",
            return_value=None,
        ):
            with self.assertRaisesRegex(LayoutAnalysisUnavailableError, "Remote TextDetection runtime returned no result."):
                analyze_layout(image)

    def test_missing_model_gateway_url_raises_without_local_fallback(self) -> None:
        image = np.zeros((20, 20, 3), dtype=np.uint8)

        with patch.dict("os.environ", {"MODEL_GATEWAY_URL": ""}, clear=False):
            with self.assertRaisesRegex(LayoutAnalysisUnavailableError, "MODEL_GATEWAY_URL is not configured"):
                analyze_layout(image)

    def test_remote_regions_are_still_backend_filtered_for_nested_text(self) -> None:
        image = np.zeros((160, 240, 3), dtype=np.uint8)
        remote_payload = {
            "engine": "remote",
            "model": "runtime",
            "image_width": 240,
            "image_height": 160,
            "regions": [
                {"type": "text", "bbox": {"x": 20, "y": 20, "width": 180, "height": 50}},
                {"type": "text", "bbox": {"x": 50, "y": 32, "width": 40, "height": 16}},
                {"type": "text", "bbox": {"x": 20, "y": 90, "width": 180, "height": 40}},
            ],
        }

        with patch.dict("os.environ", {"MODEL_GATEWAY_URL": "https://gateway.example"}, clear=False), patch(
            "app.layout_analysis_service.remote_analyze_layout",
            return_value=remote_payload,
        ):
            result = analyze_layout(image, expand_text_rois=True, auto_roi_mode="text_line")

        self.assertEqual(len(result["regions"]), 2)
        self.assertTrue(all(region["type"] == "text" for region in result["regions"]))


if __name__ == "__main__":
    unittest.main()
