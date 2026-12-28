"""审计友好的字段合并：选择 primary，但不丢弃候选证据（FieldMerger 兼容别名）。"""
from __future__ import annotations

from .merge import FieldMerger


class AuditPreservingFieldMerger(FieldMerger):
    """FieldMerger 已默认保留全部候选证据与冲突说明，此类保留向后兼容。"""
