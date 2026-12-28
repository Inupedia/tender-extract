"""
tender-extract: 面向中文标书的混合抽取流水线

架构：单次解析与几何索引 → 切块与模块路由 → 规则抽取 → 批量按需 LLM → 合并与全量证据定位
"""

__version__ = "0.4.0"
__author__ = "Tender Extract Team"

from .schema import (
    BoundingBox,
    CertificateRecord,
    CustomFieldSpec,
    DocumentMetadata,
    EvidenceLocation,
    EvidenceSpan,
    ExtractedField,
    ExtractionResult,
    PersonnelRecord,
    ProcessingConfig,
)
from .preprocess import MarkdownPreprocessor
from .chunker import DocumentChunker, ChunkingConfig
from .rules import RuleExtractor
from .ner import NERExtractor
from .dedupe import DeduplicationEngine
from .llm_cache import LLMCacheStore, get_llm_cache_store
from .llm_router import LLMRouter
from .merge import FieldMerger
from .pipeline import ExtractionPipeline
from .document_parser import DocumentParser, ParsedDocument
from .module_router import ModuleRouter, RoutedChunk, TENDER_MODULES
from .extraction_engine import ExtractionEngine
from .patterns import FIELD_PATTERNS
from .personnel_extractor import PersonnelExtractor, PersonnelInfo, CertificateInfo

TenderExtractor = ExtractionPipeline

__all__ = [
    "BoundingBox",
    "EvidenceLocation",
    "EvidenceSpan",
    "ExtractedField",
    "CustomFieldSpec",
    "DocumentMetadata",
    "ExtractionResult",
    "ProcessingConfig",
    "PersonnelRecord",
    "CertificateRecord",
    "MarkdownPreprocessor",
    "DocumentChunker",
    "ChunkingConfig",
    "RuleExtractor",
    "NERExtractor",
    "DeduplicationEngine",
    "LLMCacheStore",
    "get_llm_cache_store",
    "LLMRouter",
    "FieldMerger",
    "TenderExtractor",
    "ExtractionPipeline",
    "DocumentParser",
    "ParsedDocument",
    "ModuleRouter",
    "RoutedChunk",
    "TENDER_MODULES",
    "ExtractionEngine",
    "FIELD_PATTERNS",
    "PersonnelExtractor",
    "PersonnelInfo",
    "CertificateInfo",
]
