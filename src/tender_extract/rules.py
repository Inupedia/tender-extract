"""向后兼容规则抽取门面：底层统一委派给 ConfigurableExtractionEngine。"""
from __future__ import annotations

from typing import Any, Optional

from .config import load_yaml
from .configurable_engine import ConfigurableExtractionEngine
from .schema import ExtractedField


class RuleExtractor:
    """兼容旧版 `RuleExtractor(config_path)` 调用接口，避免维护两套分裂的正则实现。"""

    def __init__(self, config_path: Optional[str] = None):
        self.config: dict[str, Any] = load_yaml(config_path) if config_path else {}
        patterns = self.config.get("patterns")
        custom_patterns = patterns if isinstance(patterns, dict) else {}
        self.engine = ConfigurableExtractionEngine(custom_patterns=custom_patterns)

    def extract_fields(
        self,
        text: str,
        full_content: Optional[str] = None,
    ) -> dict[str, ExtractedField]:
        return self.engine.extract_all_fields(text)

    def validate_extraction(self, field: ExtractedField) -> bool:
        if not field.values:
            return False
        threshold = float((self.config.get("base") or {}).get("confidence_threshold", 0.7))
        return field.confidence >= threshold and not field.conflicts
