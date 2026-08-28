import pytest

from pipeline.image_verification_pipeline import normalize_categories, verify_classification


def test_verification_requires_rank_score_and_margin():
    categories = normalize_categories(
        [
            {"value": "qr", "label": "QR", "prompt": "qr prompt", "match_threshold": 0.5, "margin_threshold": 0.1},
            {"value": "bar", "label": "Barcode", "prompt": "bar prompt", "match_threshold": 0.5, "margin_threshold": 0.1},
        ]
    )
    result = verify_classification(
        target_value="qr",
        categories=categories,
        classification={
            "predictions": [
                {"label": "qr prompt", "score": 0.9},
                {"label": "bar prompt", "score": 0.4},
            ]
        },
    )

    assert result["passed"] is True
    assert result["target_rank"] == 1
    assert result["score_margin"] == pytest.approx(0.5)


def test_verification_fails_when_margin_is_too_small():
    categories = normalize_categories(
        [
            {"value": "qr", "prompt": "qr prompt", "match_threshold": 0.5, "margin_threshold": 0.1},
            {"value": "bar", "prompt": "bar prompt", "match_threshold": 0.5, "margin_threshold": 0.1},
        ]
    )
    result = verify_classification(
        target_value="qr",
        categories=categories,
        classification={
            "predictions": [
                {"label": "qr prompt", "score": 0.55},
                {"label": "bar prompt", "score": 0.51},
            ]
        },
    )

    assert result["passed"] is False
