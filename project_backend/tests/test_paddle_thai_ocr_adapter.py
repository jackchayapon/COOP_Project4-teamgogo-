import unittest
from unittest.mock import patch

import numpy as np

from app.paddle_thai_ocr_adapter import (
    PaddleThaiOcrUnavailableError,
    run_paddle_thai_ocr,
    run_paddle_thai_ocr_batch,
)


class PaddleThaiOcrAdapterRuntimeRoutingTest(unittest.TestCase):
    def test_remote_runtime_does_not_fallback_to_local_single_image(self) -> None:
        image = np.zeros((10, 10, 3), dtype=np.uint8)

        with patch.dict("os.environ", {"MODEL_GATEWAY_URL": "https://gateway.example"}, clear=False), patch(
            "app.paddle_thai_ocr_adapter.remote_recognize_image",
            return_value={"text": "remote", "confidence": 0.9, "engine": "paddle_thai_ocr"},
        ) as remote:
            result = run_paddle_thai_ocr(image)

        self.assertEqual(result["text"], "remote")
        remote.assert_called_once()

    def test_remote_runtime_error_raises_without_local_fallback(self) -> None:
        image = np.zeros((10, 10, 3), dtype=np.uint8)

        with patch.dict("os.environ", {"MODEL_GATEWAY_URL": "https://gateway.example"}, clear=False), patch(
            "app.paddle_thai_ocr_adapter.remote_recognize_image",
            side_effect=RuntimeError("remote boom"),
        ):
            with self.assertRaisesRegex(PaddleThaiOcrUnavailableError, "remote boom"):
                run_paddle_thai_ocr(image)

    def test_remote_runtime_none_batch_raises_without_local_fallback(self) -> None:
        images = [np.zeros((10, 10, 3), dtype=np.uint8)]

        with patch.dict("os.environ", {"MODEL_GATEWAY_URL": "https://gateway.example"}, clear=False), patch(
            "app.paddle_thai_ocr_adapter.remote_recognize_images",
            return_value=None,
        ):
            with self.assertRaisesRegex(PaddleThaiOcrUnavailableError, "Remote OCR runtime returned no result."):
                run_paddle_thai_ocr_batch(images)

    def test_missing_model_gateway_url_raises_without_local_fallback(self) -> None:
        image = np.zeros((10, 10, 3), dtype=np.uint8)

        with patch.dict("os.environ", {"MODEL_GATEWAY_URL": ""}, clear=False):
            with self.assertRaisesRegex(PaddleThaiOcrUnavailableError, "MODEL_GATEWAY_URL is not configured"):
                run_paddle_thai_ocr(image)


if __name__ == "__main__":
    unittest.main()
