import os
from dataclasses import asdict, dataclass
from typing import Any, Dict


@dataclass(frozen=True)
class PipelineCoreConfig:
    version: str = "layout-signature-v1"
    layout_analyzer: str = "gateway_layout_pipeline"
    text_detector: str = "gateway_layout_pipeline"
    ocr_engine: str = "gateway_custom_ocr"
    ocr_model: str = "gateway_ocr_pipeline"
    image_verification: str = "gateway_image_verification"
    template_matcher: str = "layout_signature_sql"
    alignment_engine: str = "layout_signature_alignment_with_orb_fallback"
    roi_refiner: str = "adaptive_roi"
    model_runtime: str = "model_gateway"
    model_gateway_url: str = ""

    def to_debug_dict(self) -> Dict[str, Any]:
        return asdict(self)


def get_pipeline_core_config() -> PipelineCoreConfig:
    model_gateway_url = os.getenv("MODEL_GATEWAY_URL", "").strip()
    return PipelineCoreConfig(
        model_runtime="model_gateway" if model_gateway_url else "unconfigured",
        model_gateway_url=model_gateway_url,
    )
