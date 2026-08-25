import unittest

from app.siglip_image_verification_adapter import (
    SIGLIP_SCORING_VERSION,
    verify_image_category_from_logits,
)


def _category(value: str, prompt: str, enabled: bool = True):
    return {
        "value": value,
        "label": value.replace("_", " ").title(),
        "prompt": prompt,
        "match_threshold": 0.60,
        "margin_threshold": 0.10,
        "evidence_temperature": 1.0,
        "enabled": enabled,
    }


class SiglipImageVerificationModelRuntimeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.categories = [
            _category("qr_code", "QR code"),
            _category("barcode", "barcode"),
            _category("portrait", "portrait photograph"),
        ]

    def test_expected_top1_returns_binary_one(self) -> None:
        result = verify_image_category_from_logits([2.0, 0.0, -1.0], "qr_code", self.categories)

        self.assertTrue(result.passed)
        self.assertEqual(result.status, "matched")
        self.assertEqual(result.failure_reason, "passed")
        self.assertEqual(result.score, 1.0)
        self.assertEqual(result.evidence_score, 1.0)
        self.assertEqual(result.predicted_category, "qr_code")
        self.assertEqual(result.target_rank, 1)
        self.assertEqual(result.scoring_version, SIGLIP_SCORING_VERSION)

    def test_expected_not_top1_returns_binary_zero(self) -> None:
        result = verify_image_category_from_logits([0.2, 2.0, -1.0], "qr_code", self.categories)

        self.assertFalse(result.passed)
        self.assertEqual(result.status, "mismatched")
        self.assertEqual(result.failure_reason, "predicted_category_mismatch")
        self.assertEqual(result.score, 0.0)
        self.assertEqual(result.evidence_score, 0.0)
        self.assertEqual(result.predicted_category, "barcode")
        self.assertEqual(result.target_rank, 2)

    def test_no_other_category_is_displayed_or_used(self) -> None:
        result = verify_image_category_from_logits([2.0, 0.0, -1.0], "qr_code", self.categories)

        self.assertNotIn("other", [item["image_category"] for item in result.labels])
        self.assertNotIn("other", [item["image_category"] for item in result.ui_percentages])


if __name__ == "__main__":
    unittest.main()
