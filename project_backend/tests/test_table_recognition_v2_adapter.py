import unittest
from unittest.mock import patch

import numpy as np

from app.model_runtime_client import ModelRuntimeUnavailableError
from app.table_recognition_v2_adapter import (
    TableRecognitionV2UnavailableError,
    _postprocess_table_result,
    recognize_table_v2,
)


class TableRecognitionV2AdapterRuntimeRoutingTest(unittest.TestCase):
    def test_remote_runtime_is_used(self) -> None:
        image = np.zeros((10, 10, 3), dtype=np.uint8)

        with patch.dict("os.environ", {"MODEL_GATEWAY_URL": "https://gateway.example"}, clear=False), patch(
            "app.table_recognition_v2_adapter.remote_recognize_table",
            return_value={"text": "| A |", "confidence": 1.0, "engine": "table_recognition_v2"},
        ) as remote:
            result = recognize_table_v2(image)

        self.assertEqual(result["text"], "| A |")
        self.assertEqual(result["engine"], "table_recognition_v2")
        self.assertTrue(result["table_debug"]["remote_runtime_called"])
        remote.assert_called_once()

    def test_missing_model_gateway_url_raises_without_local_fallback(self) -> None:
        image = np.zeros((10, 10, 3), dtype=np.uint8)

        with patch.dict("os.environ", {"MODEL_GATEWAY_URL": ""}, clear=False):
            with self.assertRaisesRegex(TableRecognitionV2UnavailableError, "MODEL_GATEWAY_URL is not configured"):
                recognize_table_v2(image)

    def test_remote_runtime_error_raises_without_local_fallback(self) -> None:
        image = np.zeros((10, 10, 3), dtype=np.uint8)

        with patch.dict("os.environ", {"MODEL_GATEWAY_URL": "https://gateway.example"}, clear=False), patch(
            "app.table_recognition_v2_adapter.remote_recognize_table",
            side_effect=ModelRuntimeUnavailableError("remote table boom"),
        ):
            with self.assertRaisesRegex(TableRecognitionV2UnavailableError, "remote table boom"):
                recognize_table_v2(image)

    def test_remote_runtime_none_raises_clear_error(self) -> None:
        image = np.zeros((10, 10, 3), dtype=np.uint8)

        with patch.dict("os.environ", {"MODEL_GATEWAY_URL": "https://gateway.example"}, clear=False), patch(
            "app.table_recognition_v2_adapter.remote_recognize_table",
            return_value=None,
        ):
            with self.assertRaisesRegex(TableRecognitionV2UnavailableError, "Remote Table Recognition runtime returned no result."):
                recognize_table_v2(image)

    def test_postprocess_preserves_structured_empty_cells(self) -> None:
        result = {
            "text": "",
            "table_structured": {
                "cells": [
                    {"row": 0, "col": 0, "text": "Header", "rowSpan": 1, "colSpan": 3},
                    {"row": 0, "col": 1, "text": "", "rowSpan": 1, "colSpan": 1, "hidden": True},
                    {"row": 0, "col": 2, "text": "", "rowSpan": 1, "colSpan": 1, "hidden": True},
                    {"row": 1, "col": 0, "text": "A", "rowSpan": 1, "colSpan": 1},
                    {"row": 1, "col": 1, "text": "", "rowSpan": 1, "colSpan": 1},
                    {"row": 1, "col": 2, "text": "C", "rowSpan": 1, "colSpan": 1},
                ],
                "headerRowCount": 1,
            },
        }

        processed = _postprocess_table_result(result)

        self.assertEqual(processed["table_rows"], [["Header", "", ""], ["A", "", "C"]])
        self.assertEqual(len(processed["table_structured"]["cells"]), 6)
        self.assertEqual(processed["table_structured"]["cells"][0]["colSpan"], 3)


if __name__ == "__main__":
    unittest.main()
