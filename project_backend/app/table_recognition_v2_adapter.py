import logging
from typing import Any, Dict, List, Optional

import numpy as np

from .model_runtime_client import (
    ModelRuntimeUnavailableError,
    is_model_runtime_configured,
    model_runtime_configuration_error,
    remote_recognize_table,
)
from .ocr_postprocess import normalize_ocr_text, normalize_table_rows, parse_table_html_with_bs4


class TableRecognitionV2UnavailableError(RuntimeError):
    pass


logger = logging.getLogger(__name__)

_TABLE_MODEL_NAME = "SLANeXt_wired/SLANeXt_wireless"


def _markdown_table(rows: List[List[str]]) -> str:
    if not rows:
        return ""
    max_columns = max(len(row) for row in rows)
    normalized = [row + [""] * (max_columns - len(row)) for row in rows]
    header = normalized[0]
    separator = ["---"] * max_columns

    def fmt(row: List[str]) -> str:
        return "| " + " | ".join(str(cell).strip() for cell in row) + " |"

    return "\n".join([fmt(header), fmt(separator), *[fmt(row) for row in normalized[1:]]])


def _cells_from_rows(rows: List[List[str]]) -> List[Dict[str, Any]]:
    cells: List[Dict[str, Any]] = []
    for row_index, row in enumerate(rows):
        for col_index, text in enumerate(row):
            normalized_text = normalize_ocr_text(text)
            cells.append(
                {
                    "row": row_index,
                    "col": col_index,
                    "text": normalized_text,
                    "rowSpan": 1,
                    "colSpan": 1,
                    "ocrText": normalized_text,
                    "groundTruth": normalized_text,
                }
            )
    return cells


def _rows_from_cells(cells: Any) -> List[List[str]]:
    if not isinstance(cells, list):
        return []
    normalized_cells = [cell for cell in cells if isinstance(cell, dict)]
    if not normalized_cells:
        return []
    max_row = 0
    max_col = 0
    for cell in normalized_cells:
        try:
            row = int(cell.get("row") or 0)
            col = int(cell.get("col") or 0)
            row_span = max(1, int(cell.get("rowSpan") or cell.get("rowspan") or cell.get("row_span") or 1))
            col_span = max(1, int(cell.get("colSpan") or cell.get("colspan") or cell.get("col_span") or 1))
        except (TypeError, ValueError):
            continue
        max_row = max(max_row, row + row_span - 1)
        max_col = max(max_col, col + col_span - 1)

    rows = [["" for _ in range(max_col + 1)] for _ in range(max_row + 1)]
    for cell in normalized_cells:
        if cell.get("hidden"):
            continue
        try:
            row = int(cell.get("row") or 0)
            col = int(cell.get("col") or 0)
        except (TypeError, ValueError):
            continue
        if 0 <= row < len(rows) and 0 <= col < len(rows[row]):
            rows[row][col] = normalize_ocr_text(cell.get("groundTruth") or cell.get("text") or cell.get("ocrText") or "")
    return normalize_table_rows(rows)


def _structured_from_rows(rows: List[List[str]]) -> Optional[Dict[str, Any]]:
    if not rows:
        return None
    normalized_rows = normalize_table_rows(rows)
    return {
        "rows": normalized_rows,
        "cells": _cells_from_rows(normalized_rows),
        "headerRowCount": 1,
    }


def _postprocess_table_result(result: Dict[str, Any]) -> Dict[str, Any]:
    table_html = result.get("table_html") if isinstance(result.get("table_html"), str) else ""
    structured = result.get("table_structured") if isinstance(result.get("table_structured"), dict) else None
    rows = normalize_table_rows(result.get("table_rows") or [])

    if structured:
        structured_rows = normalize_table_rows(structured.get("rows") or [])
        cell_rows = _rows_from_cells(structured.get("cells"))
        if cell_rows and (len(cell_rows), max((len(row) for row in cell_rows), default=0)) >= (
            len(structured_rows),
            max((len(row) for row in structured_rows), default=0),
        ):
            structured_rows = cell_rows
        if structured_rows and (len(structured_rows), max((len(row) for row in structured_rows), default=0)) >= (
            len(rows),
            max((len(row) for row in rows), default=0),
        ):
            rows = structured_rows
        structured = {
            **structured,
            "rows": rows,
            "cells": structured.get("cells") or _cells_from_rows(rows),
            "headerRowCount": int(structured.get("headerRowCount") or 1),
        }

    if not rows and table_html:
        parsed = parse_table_html_with_bs4(table_html)
        if parsed:
            rows = normalize_table_rows(parsed.get("rows") or [])
            structured = {
                "rows": rows,
                "cells": parsed.get("cells") or _cells_from_rows(rows),
                "headerRowCount": int(parsed.get("headerRowCount") or 1),
                "postProcessing": parsed.get("parser"),
            }

    if rows and not structured:
        structured = _structured_from_rows(rows)

    text = normalize_ocr_text(result.get("text"), cleanup_noise=False)
    if not text and rows:
        text = _markdown_table(rows)

    return {
        **result,
        "text": text,
        "confidence": float(result.get("confidence") or 0.0),
        "segments": result.get("segments") or [],
        "attempts": result.get("attempts") or [],
        "preprocessing": result.get("preprocessing") or "remote_table_recognition_v2",
        "engine": result.get("engine") or "table_recognition_v2",
        "model": result.get("model") or _TABLE_MODEL_NAME,
        "table_html": table_html,
        "table_rows": rows,
        "table_structured": structured,
        "table_debug": result.get("table_debug") if isinstance(result.get("table_debug"), dict) else {},
    }


def recognize_table_v2(image: np.ndarray) -> Dict[str, Any]:
    logger.info("Using remote Table Recognition runtime")
    if not is_model_runtime_configured():
        raise TableRecognitionV2UnavailableError(model_runtime_configuration_error())
    try:
        remote_result = remote_recognize_table(image)
    except ModelRuntimeUnavailableError as error:
        raise TableRecognitionV2UnavailableError(str(error)) from error
    except Exception as error:
        raise TableRecognitionV2UnavailableError(str(error)) from error

    if remote_result is None:
        raise TableRecognitionV2UnavailableError("Remote Table Recognition runtime returned no result.")
    if not isinstance(remote_result, dict):
        raise TableRecognitionV2UnavailableError("Remote Table Recognition runtime returned an invalid response.")

    processed = _postprocess_table_result(remote_result)
    table_debug = processed.get("table_debug")
    if isinstance(table_debug, dict):
        table_debug.setdefault("remote_runtime_called", True)
    return processed
