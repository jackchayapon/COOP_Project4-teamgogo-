import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from app.model_runtime_client import (
    ModelRuntimeUnavailableError,
    is_model_runtime_configured,
    remote_analyze_layout,
    remote_detect_text_boxes,
    remote_recognize_document,
    remote_recognize_image,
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


def _gateway_env(**extra):
    env = {
        "MODEL_GATEWAY_URL": "https://gateway.example",
    }
    env.update(extra)
    return env


def _write_image() -> str:
    handle = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    handle.close()
    cv2.imwrite(handle.name, _image())
    return handle.name


class GatewayModelRuntimeClientTest(unittest.TestCase):
    def test_gateway_url_configures_runtime_without_legacy_urls(self) -> None:
        with patch.dict("os.environ", _gateway_env(), clear=False):
            self.assertTrue(is_model_runtime_configured())

    def test_layout_posts_to_gateway_and_converts_bbox_ratio_to_mint_roi(self) -> None:
        calls = []

        def fake_urlopen(request, timeout):
            calls.append((request, timeout))
            return _FakeResponse(
                {
                    "data": {
                        "image": {"width": 60, "height": 40},
                        "regions": [
                            {
                                "label": "text",
                                "bbox": [6, 4, 30, 20],
                                "bbox_ratio": [0.1, 0.1, 0.5, 0.5],
                                "score": 0.88,
                                "source": "text-detection",
                            }
                        ],
                    },
                    "meta": {"request_id": "req_gateway"},
                }
            )

        with patch.dict("os.environ", _gateway_env(), clear=False), patch("urllib.request.urlopen", side_effect=fake_urlopen):
            result = remote_analyze_layout(_image(), expand_text_rois=True, auto_roi_mode="text_line")

        request, timeout = calls[0]
        self.assertEqual(request.full_url, "https://gateway.example/api/v1/document-layouts")
        self.assertEqual(timeout, 240.0)
        self.assertIn(b'name="image"', request.data)
        self.assertIn(b'name="expand_text_rois"', request.data)
        self.assertEqual(request.headers["X-request-id"][:5], "mint_")
        self.assertEqual(result["image_width"], 60)
        self.assertEqual(result["image_height"], 40)
        self.assertEqual(result["regions"][0]["bbox"], {"x": 6.0, "y": 4.0, "width": 24.0, "height": 16.0})
        self.assertEqual(result["regions"][0]["roi"]["width_ratio"], 24 / 60)

    def test_text_detection_uses_document_layout_gateway_not_det_v5_or_v6_url(self) -> None:
        calls = []
        image_path = _write_image()
        try:
            def fake_urlopen(request, timeout):
                calls.append(request)
                return _FakeResponse(
                    {
                        "data": {
                            "image": {"width": 60, "height": 40},
                            "regions": [{"label": "text", "bbox": [1, 2, 8, 9], "score": 0.7}],
                        },
                        "meta": {"request_id": "req_gateway"},
                    }
                )

            with patch.dict("os.environ", _gateway_env(), clear=False), patch("urllib.request.urlopen", side_effect=fake_urlopen):
                result = remote_detect_text_boxes(image_path)
        finally:
            Path(image_path).unlink(missing_ok=True)

        self.assertEqual(calls[0].full_url, "https://gateway.example/api/v1/document-layouts")
        self.assertEqual(result["engine"], "gateway_text_detection")
        self.assertEqual(result["regions"][0]["confidence"], 0.7)

    def test_ocr_posts_to_gateway_engine_custom_and_preserves_text_contract(self) -> None:
        calls = []

        def fake_urlopen(request, timeout):
            calls.append(request)
            return _FakeResponse(
                {
                    "data": {
                        "engine": "remote-det-rec-v1",
                        "lines": [
                            {"polygon": [[1, 2], [10, 2], [10, 8], [1, 8]], "text": "hello", "rec_score": 0.91},
                            {"polygon": [[1, 12], [10, 12], [10, 18], [1, 18]], "text": "world", "rec_score": 0.81},
                        ],
                    },
                    "meta": {"request_id": "req_gateway"},
                }
            )

        with patch.dict("os.environ", _gateway_env(), clear=False), patch("urllib.request.urlopen", side_effect=fake_urlopen):
            result = remote_recognize_image(_image())

        self.assertEqual(calls[0].full_url, "https://gateway.example/api/v1/ocr-results?engine=custom")
        self.assertEqual(result["text"], "hello\nworld")
        self.assertAlmostEqual(result["confidence"], 0.86)
        self.assertEqual(result["engine"], "remote-det-rec-v1")
        self.assertEqual(result["segments"][0]["bbox"]["width"], 9.0)

    def test_document_ocr_converts_gateway_lines_to_regions_for_ai_process(self) -> None:
        image_path = _write_image()
        try:
            with patch.dict("os.environ", _gateway_env(), clear=False), patch(
                "urllib.request.urlopen",
                return_value=_FakeResponse(
                    {
                        "data": {
                            "engine": "remote-det-rec-v1",
                            "lines": [{"polygon": [[2, 3], [12, 3], [12, 13], [2, 13]], "text": "invoice", "rec_score": 0.9}],
                        },
                        "meta": {"request_id": "req_gateway"},
                    }
                ),
            ):
                result = remote_recognize_document(image_path)
        finally:
            Path(image_path).unlink(missing_ok=True)

        self.assertEqual(result["regions"][0]["text"], "invoice")
        self.assertEqual(result["regions"][0]["bbox"], {"x": 2.0, "y": 3.0, "width": 10.0, "height": 10.0})

    def test_table_posts_to_gateway_and_preserves_table_contract(self) -> None:
        calls = []

        def fake_urlopen(request, timeout):
            calls.append(request)
            return _FakeResponse(
                {
                    "data": {
                        "table_mode": "auto",
                        "selected_method": "wired",
                        "quality_score": 0.77,
                        "table_html": "<table><tr><td>A</td></tr></table>",
                        "table_rows": [["A"]],
                        "ocr": {"text": "A", "confidence": 0.8, "segments": [{"text": "A"}]},
                    },
                    "meta": {"request_id": "req_gateway"},
                }
            )

        with patch.dict("os.environ", _gateway_env(), clear=False), patch("urllib.request.urlopen", side_effect=fake_urlopen):
            result = remote_recognize_table(_image())

        self.assertEqual(calls[0].full_url, "https://gateway.example/api/v1/table-results")
        self.assertEqual(result["engine"], "table_recognition_v2")
        self.assertEqual(result["table_html"], "<table><tr><td>A</td></tr></table>")
        self.assertEqual(result["table_rows"], [["A"]])
        self.assertTrue(result["table_debug"]["remote_runtime_called"])

    def test_table_unwraps_real_gateway_prediction_structure(self) -> None:
        payload = {
            "data": {
                "table_mode": "auto",
                "selected_method": "wired",
                "quality_score": 1.0,
                "structure": {
                    "predictions": [
                        {
                            "structure": {
                                "pred_html": "<table><tr><td>Product</td><td>Qty</td></tr></table>",
                                "rows": [["Product", "Qty"], ["Apple", "2"]],
                                "cells": [{"row": 0, "col": 0, "text": "Product"}],
                            },
                            "structure_score": 0.92,
                        }
                    ]
                },
                "ocr": {"engine": "remote-det-rec-v1", "lines": [{"text": "Product"}]},
            },
            "meta": {"request_id": "req_gateway"},
        }

        with patch.dict("os.environ", _gateway_env(), clear=False), patch("urllib.request.urlopen", return_value=_FakeResponse(payload)):
            result = remote_recognize_table(_image())

        self.assertEqual(result["table_html"], "<table><tr><td>Product</td><td>Qty</td></tr></table>")
        self.assertEqual(result["table_rows"], [["Product", "Qty"], ["Apple", "2"]])
        self.assertEqual(result["table_structured"]["cells"][0]["text"], "Product")
        self.assertEqual(result["table_debug"]["gateway_raw"]["selected_method"], "wired")

    def test_table_unwraps_html_token_structure_without_fabricating_rows(self) -> None:
        payload = {
            "data": {
                "table_mode": "auto",
                "selected_method": "wired",
                "quality_score": 1.0,
                "structure": {
                    "predictions": [
                        {
                            "structure": ["<table>", "<tr>", "<td>A</td>", "</tr>", "</table>"],
                            "structure_score": 0.9,
                        }
                    ]
                },
            },
            "meta": {"request_id": "req_gateway"},
        }

        with patch.dict("os.environ", _gateway_env(), clear=False), patch("urllib.request.urlopen", return_value=_FakeResponse(payload)):
            result = remote_recognize_table(_image())

        self.assertEqual(result["table_html"], "<table><tr><td>A</td></tr></table>")
        self.assertEqual(result["table_rows"], [])
        self.assertIsNone(result["table_structured"])

    def test_table_empty_predictions_keeps_debug_without_inventing_table_data(self) -> None:
        payload = {
            "data": {
                "table_mode": "auto",
                "selected_method": "wired",
                "quality_score": 0.0,
                "structure": {"predictions": []},
            },
            "meta": {"request_id": "req_gateway"},
        }

        with patch.dict("os.environ", _gateway_env(), clear=False), patch("urllib.request.urlopen", return_value=_FakeResponse(payload)):
            result = remote_recognize_table(_image())

        self.assertEqual(result["table_html"], "")
        self.assertEqual(result["table_rows"], [])
        self.assertIsNone(result["table_structured"])
        self.assertTrue(result["table_debug"]["remote_runtime_called"])

    def test_table_malformed_structure_keeps_controlled_empty_contract(self) -> None:
        payload = {
            "data": {
                "table_mode": "auto",
                "selected_method": "wired",
                "quality_score": 0.1,
                "structure": {"predictions": {"bad": "shape"}},
            },
            "meta": {"request_id": "req_gateway"},
        }

        with patch.dict("os.environ", _gateway_env(), clear=False), patch("urllib.request.urlopen", return_value=_FakeResponse(payload)):
            result = remote_recognize_table(_image())

        self.assertEqual(result["table_html"], "")
        self.assertEqual(result["table_rows"], [])
        self.assertIsNone(result["table_structured"])
        self.assertIn("gateway_raw", result["table_debug"])

    def test_siglip_posts_to_image_verification_and_preserves_verification_contract(self) -> None:
        calls = []
        categories = [
            {"value": "qr_code", "label": "QR Code", "prompt": "QR code", "match_threshold": 0.6, "margin_threshold": 0.1},
            {"value": "barcode", "label": "Barcode", "prompt": "barcode", "match_threshold": 0.6, "margin_threshold": 0.1},
        ]
        image_path = _write_image()
        try:
            def fake_urlopen(request, timeout):
                calls.append(request)
                return _FakeResponse(
                    {
                        "data": {
                            "passed": True,
                            "status": "matched",
                            "failure_reason": None,
                            "image_category": "qr_code",
                            "image_category_label": "QR Code",
                            "predicted_category": "qr_code",
                            "predicted_label": "QR Code",
                            "score": 0.8,
                            "target_rank": 1,
                            "score_margin": 0.6,
                            "verification_threshold": 0.6,
                            "margin_threshold": 0.1,
                            "rankings": [
                                {"value": "qr_code", "label": "QR Code", "prompt": "QR code", "score": 0.8},
                                {"value": "barcode", "label": "Barcode", "prompt": "barcode", "score": 0.2},
                            ],
                        },
                        "meta": {"request_id": "req_gateway"},
                    }
                )

            with patch.dict("os.environ", _gateway_env(), clear=False), patch("urllib.request.urlopen", side_effect=fake_urlopen):
                result = remote_verify_image_category(image_path, "qr_code", categories)
        finally:
            Path(image_path).unlink(missing_ok=True)

        self.assertEqual(calls[0].full_url, "https://gateway.example/api/v1/image-verifications")
        self.assertIn(b'name="categories"', calls[0].data)
        self.assertTrue(result["passed"])
        self.assertEqual(result["target_rank"], 1)
        self.assertEqual(result["labels"][0]["image_category"], "qr_code")

    def test_gateway_error_envelope_becomes_controlled_runtime_error(self) -> None:
        error = urllib.error.HTTPError(
            "https://gateway.example/api/v1/ocr-results",
            503,
            "Service Unavailable",
            {},
            io.BytesIO(json.dumps({"error": {"code": "UPSTREAM_UNAVAILABLE", "message": "pipeline down", "request_id": "req_1"}}).encode("utf-8")),
        )

        with patch.dict("os.environ", _gateway_env(), clear=False), patch("urllib.request.urlopen", side_effect=error):
            with self.assertRaisesRegex(ModelRuntimeUnavailableError, "UPSTREAM_UNAVAILABLE.*pipeline down.*req_1"):
                remote_recognize_image(_image())

    def test_gateway_malformed_success_response_is_controlled_error(self) -> None:
        with patch.dict("os.environ", _gateway_env(), clear=False), patch("urllib.request.urlopen", return_value=_FakeResponse({"meta": {}})):
            with self.assertRaisesRegex(ModelRuntimeUnavailableError, "response missing data"):
                remote_recognize_image(_image())

    def test_gateway_timeout_and_unavailable_are_controlled_errors(self) -> None:
        with patch.dict("os.environ", _gateway_env(), clear=False), patch("urllib.request.urlopen", side_effect=TimeoutError("slow")):
            with self.assertRaisesRegex(ModelRuntimeUnavailableError, "timed out"):
                remote_recognize_image(_image())

        with patch.dict("os.environ", _gateway_env(), clear=False), patch("urllib.request.urlopen", side_effect=OSError("refused")):
            with self.assertRaisesRegex(ModelRuntimeUnavailableError, "unavailable"):
                remote_recognize_image(_image())


if __name__ == "__main__":
    unittest.main()
