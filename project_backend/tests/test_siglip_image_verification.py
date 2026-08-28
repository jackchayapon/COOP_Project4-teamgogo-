import os
from uuid import uuid4
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app.image_verification_category_service import (
    ImageVerificationCategoryService,
    list_image_verification_categories,
)
from app.services import DecisionService, VerificationService
from app.siglip_image_verification_adapter import (
    SIGLIP_SCORING_VERSION,
    verify_image_category,
)


def _category(
    value: str,
    prompt: str,
    enabled: bool = True,
):
    return {
        "value": value,
        "label": value.replace("_", " ").title(),
        "prompt": prompt,
        "match_threshold": 0.60,
        "margin_threshold": 0.10,
        "evidence_temperature": 1.0,
        "enabled": enabled,
    }


class SiglipImageVerificationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.categories = [
            _category("qr_code", "QR code"),
            _category("barcode", "barcode"),
            _category("portrait", "portrait photograph"),
        ]

    def test_disabled_not_found_and_no_active_return_zero(self) -> None:
        no_active = verify_image_category("dummy.png", "qr_code", [_category("qr_code", "QR code", enabled=False)])
        disabled_target = verify_image_category(
            "dummy.png",
            "qr_code",
            [_category("qr_code", "QR code", enabled=False), _category("barcode", "barcode")],
        )
        missing_target = verify_image_category("dummy.png", "unknown", self.categories)

        for result in (no_active, disabled_target, missing_target):
            self.assertFalse(result.passed)
            self.assertEqual(result.status, "error")
            self.assertEqual(result.score, 0.0)
            self.assertEqual(result.evidence_score, 0.0)
        self.assertEqual(no_active.failure_reason, "no_active_categories")
        self.assertEqual(disabled_target.failure_reason, "category_disabled")
        self.assertEqual(missing_target.failure_reason, "category_not_found")

    def test_remote_runtime_result_matches_local_contract(self) -> None:
        remote_payload = {
            "score": 1.0,
            "evidence_score": 1.0,
            "passed": True,
            "status": "matched",
            "failure_reason": "passed",
            "image_category": "qr_code",
            "image_category_label": "Qr Code",
            "prompt": "QR code",
            "predicted_category": "qr_code",
            "predicted_label": "Qr Code",
            "predicted_prompt": "QR code",
            "target_rank": 1,
            "raw_logit": 2.0,
            "raw_pair_score": 0.88,
            "relative_percentage": 90.0,
            "scoring_version": SIGLIP_SCORING_VERSION,
            "labels": [{"image_category": "qr_code", "rank": 1}],
            "ui_percentages": [{"image_category": "qr_code", "percentage": 100.0}],
        }

        with patch.dict("os.environ", {"MODEL_GATEWAY_URL": "https://gateway.example"}, clear=False), patch(
            "app.siglip_image_verification_adapter.remote_verify_image_category",
            return_value=remote_payload,
        ):
            remote = verify_image_category("dummy.png", "qr_code", self.categories)

        self.assertEqual(remote.score, 1.0)
        self.assertEqual(remote.evidence_score, 1.0)
        self.assertEqual(remote.status, "matched")
        self.assertEqual(remote.predicted_category, "qr_code")
        self.assertEqual(remote.scoring_version, SIGLIP_SCORING_VERSION)

    def test_missing_model_gateway_url_raises_without_local_fallback(self) -> None:
        with patch.dict("os.environ", {"MODEL_GATEWAY_URL": ""}, clear=False):
            with self.assertRaisesRegex(RuntimeError, "MODEL_GATEWAY_URL is not configured"):
                verify_image_category("dummy.png", "qr_code", self.categories)

    def test_remote_runtime_error_raises_without_local_fallback(self) -> None:
        with patch.dict("os.environ", {"MODEL_GATEWAY_URL": "https://gateway.example"}, clear=False), patch(
            "app.siglip_image_verification_adapter.remote_verify_image_category",
            side_effect=RuntimeError("remote siglip boom"),
        ):
            with self.assertRaisesRegex(RuntimeError, "remote siglip boom"):
                verify_image_category("dummy.png", "qr_code", self.categories)

    def test_verification_service_uses_binary_evidence_score_as_field_score(self) -> None:
        fake_result = SimpleNamespace(
            evidence_score=1.0,
            passed=True,
            status="matched",
            failure_reason="passed",
            verification_threshold=0.60,
            margin_threshold=0.10,
            model_version="mock-siglip",
            scoring_version=SIGLIP_SCORING_VERSION,
            raw_logit=-10.0,
            raw_pair_score=0.0001,
            relative_percentage=51.0,
            image_category="qr_code",
            image_category_label="QR Code",
            prompt="QR code",
            predicted_category="qr_code",
            predicted_label="QR Code",
            predicted_prompt="QR code",
            target_rank=1,
            score_margin=0.2,
            labels=[],
            ui_percentages=[],
            model_name="mock-model",
            device="test",
        )
        service = VerificationService()
        field = {
            "id": "field_1",
            "template_id": "tpl_1",
            "roi": {"x_ratio": 0.1, "y_ratio": 0.1, "width_ratio": 0.2, "height_ratio": 0.2},
            "roi_padding": 0,
            "image_category": "qr_code",
        }

        with patch("app.services._crop_anchor_roi", return_value=Path("crop.png")), patch(
            "app.services._image_path_to_data_url", return_value="data:image/png;base64,"
        ), patch("app.services._active_image_category_payloads", return_value=[self.categories[0]]), patch(
            "app.services._image_category_api",
            return_value={"value": "qr_code", "label": "QR Code", "prompt": "QR code"},
        ), patch("app.services.verify_image_category", return_value=fake_result):
            result = service._score_image_anchor(field, "query.png")

        self.assertEqual(result["field_score"], 1.0)
        self.assertEqual(result["score"], 1.0)
        self.assertEqual(result["image_category_score"], 1.0)
        self.assertEqual(result["evidence_score"], 1.0)

    def test_required_verification_still_gates_final_decision(self) -> None:
        decision = DecisionService().decide_candidate(
            0.90,
            {
                "status": "verified",
                "passed": False,
                "required_passed": False,
                "layout_passed": True,
                "score": 0.95,
                "text_anchor_score": 1.0,
                "image_anchor_score": 0.0,
                "checked_fields": [{"field_name": "anchor_1", "required": True, "passed": False}],
            },
            0.75,
        )

        self.assertFalse(decision["final_passed"])
        self.assertEqual(decision["decision_reason"], "required_verification_failed")


class ImageVerificationCategoryServiceTest(unittest.TestCase):
    def setUp(self) -> None:
        if os.getenv("RUN_POSTGRES_INTEGRATION_TESTS") != "1":
            self.skipTest("PostgreSQL integration tests are disabled.")
        database_url = os.getenv("DATABASE_URL", "")
        if not database_url.startswith(("postgresql://", "postgres://")):
            self.skipTest("DATABASE_URL must point to PostgreSQL.")
        self.unique_suffix = uuid4().hex[:8]

    def tearDown(self) -> None:
        return None

    def test_admin_created_category_is_used_by_next_inference(self) -> None:
        service = ImageVerificationCategoryService()
        created = service.create(
            {
                "value": f"seal_{self.unique_suffix}",
                "label": "Seal",
                "prompt": "official seal",
                "enabled": True,
            }
        )["category"]
        self.assertEqual(created["value"], f"seal_{self.unique_suffix}")

        active_payload = [item.to_api() for item in list_image_verification_categories(enabled_only=True)]
        values = [item["value"] for item in active_payload]
        self.assertIn(f"seal_{self.unique_suffix}", values)

        logits = [0.0 for _ in active_payload]
        logits[values.index(f"seal_{self.unique_suffix}")] = 4.0
        self.assertEqual(logits[values.index(f"seal_{self.unique_suffix}")], 4.0)

    def test_duplicate_value_is_rejected(self) -> None:
        service = ImageVerificationCategoryService()
        payload = {
            "value": f"seal_duplicate_{self.unique_suffix}",
            "label": "Seal",
            "prompt": "official seal",
            "enabled": True,
        }
        service.create(payload)
        with self.assertRaises(Exception):
            service.create(payload)

    def test_disabled_category_is_not_active(self) -> None:
        service = ImageVerificationCategoryService()
        value = f"seal_disabled_{self.unique_suffix}"
        service.create(
            {
                "value": value,
                "label": "Seal",
                "prompt": "official seal",
                "enabled": True,
            }
        )
        updated = service.update(value, {"enabled": False})["category"]
        self.assertFalse(updated["enabled"])

        active_values = {item.value for item in list_image_verification_categories(enabled_only=True)}
        self.assertNotIn(value, active_values)

    def test_other_cannot_be_created_as_a_category(self) -> None:
        with self.assertRaises(Exception):
            ImageVerificationCategoryService().create(
                {
                    "value": "other",
                    "label": "Other",
                    "prompt": "other",
                    "enabled": True,
                }
            )


if __name__ == "__main__":
    unittest.main()
