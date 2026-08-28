import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from app.model_runtime_client import (
    ModelRuntimeUnavailableError,
    is_model_runtime_configured,
    remote_analyze_layout,
    remote_detect_text_boxes,
    remote_recognize_image,
    remote_recognize_images,
    remote_recognize_table,
    remote_verify_image_category,
)


class _FakeResponse:
    def __init__(self, payload):
        self.payload = payload
        self.status = 200

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


def _image() -> np.ndarray:
    return np.full((40, 60, 3), 255, dtype=np.uint8)


def _hut_env(**extra):
    env = {
        "MODEL_API_MODE": "hut",
        "MODEL_SERVICE_URL": "",
        "HUT_LAYOUT_URL": "https://layout.example",
        "HUT_TEXT_DET_V5_URL": "https://det-v5.example",
        "HUT_TEXT_DET_V6_URL": "https://det-v6.example",
        "HUT_TEXT_REC_URL": "https://rec.example",
        "HUT_TABLE_WIRED_URL": "https://table-wired.example",
        "HUT_TABLE_WIRELESS_URL": "https://table-wireless.example",
        "HUT_SIGLIP_URL": "https://siglip.example",
    }
    env.update(extra)
    return env


class HutModelRuntimeClientTest(unittest.TestCase):
    def test_hut_mode_configuration_is_detected_without_legacy_url(self) -> None:
        with patch.dict("os.environ", _hut_env(), clear=False):
            self.assertTrue(is_model_runtime_configured())

    def test_layout_uses_multipart_predict_and_normalizes_regions(self) -> None:
        calls = []

        def fake_urlopen(request, timeout):
            calls.append(request)
            return _FakeResponse(
                {
                    "model": "PP-DocLayoutV3",
                    "predictions": [
                        {
                            "res": {
                                "dt_polys": [[[10, 5], [30, 5], [30, 15], [10, 15]]],
                                "dt_scores": [0.8],
                                "labels": ["text"],
                            }
                        }
                    ],
                }
            )

        with patch.dict("os.environ", _hut_env(), clear=False), patch("urllib.request.urlopen", side_effect=fake_urlopen):
            result = remote_analyze_layout(_image())

        self.assertEqual(calls[0].full_url, "https://layout.example/predict")
        self.assertIn(b'name="image"', calls[0].data)
        self.assertEqual(result["image_width"], 60)
        self.assertEqual(result["image_height"], 40)
        self.assertEqual(result["regions"][0]["bbox"]["x"], 10)
        self.assertEqual(result["regions"][0]["roi"]["width_ratio"], 20 / 60)

    def test_text_detection_v6_selection(self) -> None:
        calls = []
        image = _image()
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as temp_file:
            image_path = temp_file.name
        try:
            cv2.imwrite(image_path, image)

            def fake_urlopen(request, timeout):
                calls.append(request)
                return _FakeResponse({"model": "det-v6", "predictions": [{"dt_polys": [[[1, 2], [8, 2], [8, 9], [1, 9]]], "dt_scores": [0.7]}]})

            with patch.dict("os.environ", _hut_env(HUT_TEXT_DET_VERSION="v6"), clear=False), patch("urllib.request.urlopen", side_effect=fake_urlopen):
                result = remote_detect_text_boxes(image_path)
        finally:
            Path(image_path).unlink(missing_ok=True)

        self.assertEqual(calls[0].full_url, "https://det-v6.example/predict")
        self.assertEqual(result["regions"][0]["confidence"], 0.7)

    def test_recognition_normalizer(self) -> None:
        with patch.dict("os.environ", _hut_env(), clear=False), patch(
            "urllib.request.urlopen",
            return_value=_FakeResponse({"model": "th-rec", "predictions": [{"res": {"rec_texts": ["abc"], "rec_scores": [0.91]}}]}),
        ):
            result = remote_recognize_image(_image())

        self.assertEqual(result["text"], "abc")
        self.assertAlmostEqual(result["confidence"], 0.91)
        self.assertEqual(result["engine"], "paddle_thai_ocr")

    def test_batch_recognition_calls_single_endpoint_in_order(self) -> None:
        responses = [
            _FakeResponse({"model": "th-rec", "predictions": [{"rec_text": "one", "rec_score": 0.8}]}),
            _FakeResponse({"model": "th-rec", "predictions": [{"rec_text": "two", "rec_score": 0.9}]}),
        ]

        with patch.dict("os.environ", _hut_env(), clear=False), patch("urllib.request.urlopen", side_effect=responses) as urlopen:
            result = remote_recognize_images([_image(), _image()])

        self.assertEqual(urlopen.call_count, 2)
        self.assertEqual([item["text"] for item in result["results"]], ["one", "two"])

    def test_siglip_sends_labels_and_normalizes_scores(self) -> None:
        calls = []
        categories = [
            {"value": "qr_code", "label": "QR Code", "prompt": "QR code", "match_threshold": 0.6, "margin_threshold": 0.1},
            {"value": "barcode", "label": "Barcode", "prompt": "barcode", "match_threshold": 0.6, "margin_threshold": 0.1},
        ]
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as temp_file:
            image_path = temp_file.name
        try:
            cv2.imwrite(image_path, _image())

            def fake_urlopen(request, timeout):
                calls.append(request)
                return _FakeResponse({"model": "siglip", "predictions": [{"label": "QR code", "score": 0.8}, {"label": "barcode", "score": 0.2}]})

            with patch.dict("os.environ", _hut_env(), clear=False), patch("urllib.request.urlopen", side_effect=fake_urlopen):
                result = remote_verify_image_category(image_path, "qr_code", categories)
        finally:
            Path(image_path).unlink(missing_ok=True)

        self.assertEqual(calls[0].full_url, "https://siglip.example/predict")
        self.assertIn(b'name="labels"', calls[0].data)
        self.assertTrue(result["passed"])
        self.assertEqual(result["target_rank"], 1)
        self.assertAlmostEqual(result["score_margin"], 0.6)

    def test_table_normalizer_preserves_backend_table_contract(self) -> None:
        with patch.dict("os.environ", _hut_env(), clear=False), patch(
            "urllib.request.urlopen",
            return_value=_FakeResponse(
                {
                    "model": "SLANeXt_wired",
                    "predictions": [{"res": {"html": "<table><tr><td>A</td></tr></table>", "confidence": 0.77}}],
                }
            ),
        ):
            result = remote_recognize_table(_image())

        self.assertEqual(result["engine"], "table_recognition_v2")
        self.assertEqual(result["table_html"], "<table><tr><td>A</td></tr></table>")
        self.assertTrue(result["table_debug"]["remote_runtime_called"])

    def test_hut_malformed_response_is_controlled_error(self) -> None:
        with patch.dict("os.environ", _hut_env(), clear=False), patch("urllib.request.urlopen", return_value=_FakeResponse({"model": "bad"})):
            with self.assertRaisesRegex(ModelRuntimeUnavailableError, "missing predictions"):
                remote_recognize_image(_image())


if __name__ == "__main__":
    unittest.main()
