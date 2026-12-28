"""统一抽取流水线：单次解析 → 切块/路由 → 单遍规则抽取 → 批量 LLM 复核/恢复 → 合并与全量证据定位。"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

from .chunker import ChunkingConfig, DocumentChunker
from .configurable_engine import ConfigurableExtractionEngine
from .dedupe import DeduplicationEngine
from .document_parser import DocumentParser
from .evidence import EvidenceLocator
from .field_registry import FIELD_REGISTRY, get_expected_fields_for_modules
from .llm_router import LLMRouter
from .merge import FieldMerger
from .module_router import ModuleRouter, RoutedChunk
from .ner import NERExtractor
from .personnel_extractor import PersonnelExtractor
from .pii import mask_result
from .schema import (
    CertificateRecord,
    ChunkInfo,
    DocumentMetadata,
    ExtractedField,
    ExtractionResult,
    LLMRequest,
    PersonnelRecord,
    ProcessingConfig,
)

logger = logging.getLogger(__name__)


class ExtractionPipeline:
    """单文档抽取。支持外部注入可复用的无状态解析/规则组件以降低 HTTP 服务每请求初始化开销。"""

    def __init__(
        self,
        config: ProcessingConfig,
        *,
        parser: Optional[DocumentParser] = None,
        chunker: Optional[DocumentChunker] = None,
        router: Optional[ModuleRouter] = None,
        engine: Optional[ConfigurableExtractionEngine] = None,
        personnel_extractor: Optional[PersonnelExtractor] = None,
        merger: Optional[FieldMerger] = None,
    ):
        self.config = config
        self.parser = parser or DocumentParser(use_ocr=config.use_ocr)
        self.chunker = chunker or DocumentChunker(
            ChunkingConfig(
                max_tokens=config.max_chunk_tokens,
                overlap_tokens=config.overlap_tokens,
                min_chunk_tokens=200,
            )
        )
        self.router = router or ModuleRouter()
        self.engine = engine or ConfigurableExtractionEngine(
            config.custom_patterns,
            config.custom_fields,
        )
        self.personnel_extractor = personnel_extractor or PersonnelExtractor()
        self.merger = merger or FieldMerger()
        self.llm = LLMRouter(config)
        self.ner = NERExtractor(use_foolnltk=config.use_ner) if config.use_ner else None

    def extract_file(self, file_path: str, *, document_id: str | None = None) -> ExtractionResult:
        started = time.time()
        warnings: list[str] = []
        errors: list[str] = []
        path = Path(file_path)

        parsed = self.parser.parse(str(path))
        content = parsed.content
        chunks = self.chunker.chunk_document(content, parsed.filename)
        chunks, deduped_count = self._dedupe_chunks(chunks)

        routed: list[RoutedChunk] = []
        routing_summary = {"module_distribution": {}}
        if self.config.use_modules:
            routed = self.router.route_chunks(chunks)
            routing_summary = self.router.get_routing_summary(routed)

        # 单遍全文规则抽取：保留精确字符偏移，避免以往“全文+多模块切片”重复跑相同正则的 CPU 开销。
        fields = self.engine.extract_all_fields(content)

        if self.ner:
            ner_fields = self.ner.extract_entities(content, content)
            fields = self.ner.merge_with_rules(ner_fields, fields)

        personnel = self.personnel_extractor.extract_personnel(content)
        certificates = self.personnel_extractor.extract_certificates(content)

        custom_descriptions = {
            spec.name: spec.description
            for spec in self.config.custom_fields
            if spec.description
        }
        low_conf = self.engine.get_low_confidence_fields(fields, self.config.confidence_threshold)
        llm_calls = 0

        # 1) 已命中但低置信/冲突字段：批量 LLM 复核。
        if self.llm.is_enabled():
            review_requests: list[LLMRequest] = []
            review_contexts: dict[str, str] = {}
            for name in list(low_conf):
                field = fields.get(name)
                if field is None or not self.llm.should_use_llm(field, self.config.confidence_threshold):
                    continue
                context = self.llm.get_minimal_evidence_context(field, content)
                review_contexts[name] = context
                review_requests.append(
                    LLMRequest(
                        chunk_text=context,
                        field_name=name,
                        field_type=field.field_type,
                        existing_values=[v.value for v in field.values[:5]],
                    )
                )
            if review_requests:
                review_responses = self.llm.extract_batch_with_llm(
                    review_requests,
                    field_descriptions=custom_descriptions,
                )
                for req in review_requests:
                    response = review_responses.get(req.field_name)
                    target_field = fields.get(req.field_name)
                    if response and target_field is not None:
                        fields[req.field_name] = self.llm.merge_llm_results(
                            target_field,
                            response,
                            review_contexts[req.field_name],
                        )
                        llm_calls += 1
                    else:
                        warnings.append(f"LLM 未返回字段 {req.field_name}")

        # 2) 规则未命中字段 + 动态自定义字段：按模块聚合相同上下文后批量 LLM 恢复。
        module_ids = {item.module_id for item in routed if item.module_id != "general"}
        expected_fields = set(get_expected_fields_for_modules(module_ids))
        custom_llm_fields = {
            spec.name
            for spec in self.config.custom_fields
            if spec.llm_extract
        }
        expected_fields.update(custom_llm_fields)
        missing_fields = sorted(expected_fields.difference(fields))

        if self.llm.is_enabled() and (self.config.recover_missing_fields_with_llm or custom_llm_fields):
            missing_requests: list[LLMRequest] = []
            missing_contexts: dict[str, str] = {}
            module_context_cache: dict[str, str] = {}

            for name in missing_fields:
                is_custom = name in custom_llm_fields
                if not is_custom and not self.llm.should_recover_missing(name):
                    continue
                context = _shared_missing_field_context(
                    routed,
                    self.router,
                    name,
                    content,
                    module_context_cache=module_context_cache,
                )
                missing_contexts[name] = context
                missing_requests.append(
                    LLMRequest(
                        chunk_text=context,
                        field_name=name,
                        field_type=name,
                        existing_values=[],
                    )
                )

            if missing_requests:
                missing_responses = self.llm.extract_batch_with_llm(
                    missing_requests,
                    field_descriptions=custom_descriptions,
                )
                for req in missing_requests:
                    response = missing_responses.get(req.field_name)
                    if not response or not response.extracted_values:
                        continue
                    placeholder = ExtractedField(field_name=req.field_name, field_type=req.field_name)
                    fields[req.field_name] = self.llm.merge_llm_results(
                        placeholder,
                        response,
                        missing_contexts[req.field_name],
                    )
                    llm_calls += 1

        fields = self.merger.resolve_conflicts(fields)
        fields = self.engine._post_process(fields)

        personnel_records = [
            PersonnelRecord(
                name=p.name,
                role=p.role,
                id_card=p.id_card,
                education=p.education,
                major=p.major,
                graduation_school=p.graduation_school,
                graduation_date=p.graduation_date,
                certificates=p.certificates,
                contact=p.contact,
                confidence=p.confidence,
            )
            for p in personnel
        ]
        certificate_records = [
            CertificateRecord(
                cert_type=c.cert_type,
                cert_number=c.cert_number,
                holder_name=c.holder_name,
                issue_date=c.issue_date,
                expiry_date=c.expiry_date,
                issuer=c.issuer,
                level=c.level,
                major=c.major,
            )
            for c in certificates
        ]

        # 统一在规则/NER/LLM 全部合并后为字段、人员、证书做单次零重开 PDF 证据定位。
        locator = EvidenceLocator(
            parsed=parsed,
            file_path=path,
            document_id=document_id or path.name,
        )
        locator.enrich_fields(fields)
        locator.enrich_records(
            personnel_records,
            certificate_records,
            raw_personnel=personnel,
            raw_certificates=certificates,
        )
        evidence_stats = _evidence_stats(fields, personnel_records, certificate_records)

        stats = {
            "total_fields": len(fields),
            "fields_by_type": {name: 1 for name in fields},
            "avg_confidence": (
                sum(f.confidence for f in fields.values()) / len(fields) if fields else 0.0
            ),
            "low_confidence_count": len(low_conf),
            "missing_fields_considered": len(missing_fields),
            "modules_used": list(routing_summary.get("module_distribution", {}).keys()),
            "deduped_chunks": deduped_count,
            "personnel_count": len(personnel_records),
            "certificates_count": len(certificate_records),
            "original_format": parsed.original_format,
            "page_count": parsed.total_pages,
            "ocr_pages": (parsed.metadata or {}).get("ocr_pages", 0),
            **evidence_stats,
        }

        result = ExtractionResult(
            metadata=DocumentMetadata(
                filename=path.name,
                file_size=path.stat().st_size,
                total_lines=len(content.split("\n")),
                total_chunks=len(chunks),
                total_pages=parsed.total_pages,
                processing_time=time.time() - started,
                extraction_stats=stats,
            ),
            fields=fields,
            personnel=personnel_records,
            certificates=certificate_records,
            chunks_processed=len(chunks),
            llm_calls=llm_calls,
            cache_hits=self.llm.cache_hits,
            errors=errors,
            warnings=warnings,
        )
        if not self.config.include_pii:
            result = mask_result(result)
        if self.config.persist_llm_cache and llm_calls:
            self.llm.save_cache()
        return result

    def _dedupe_chunks(self, chunks: list[ChunkInfo]) -> tuple[list[ChunkInfo], int]:
        if not self.config.enable_dedupe or len(chunks) < 2:
            return chunks, 0
        engine = DeduplicationEngine(enable_lsh=self.config.enable_similarity_check)
        results = engine.process_chunks(chunks)
        kept = [chunk for chunk, result in zip(chunks, results) if not result.is_duplicate]
        return kept, len(chunks) - len(kept)


def _evidence_stats(
    fields: dict[str, ExtractedField],
    personnel: list[PersonnelRecord] | None = None,
    certificates: list[CertificateRecord] | None = None,
) -> dict[str, int]:
    spans = [span for field in fields.values() for span in field.values]
    located = [span for span in spans if span.location is not None and span.location.source_start >= 0]
    paged = [span for span in spans if span.location is not None and span.location.page is not None]
    boxed = [span for span in spans if span.location is not None and span.location.bbox is not None]
    personnel_located = sum(
        1 for item in (personnel or []) if item.location is not None and item.location.source_start >= 0
    )
    cert_located = sum(
        1 for item in (certificates or []) if item.location is not None and item.location.source_start >= 0
    )
    return {
        "evidence_span_count": len(spans),
        "evidence_located_count": len(located),
        "evidence_page_count": len(paged),
        "evidence_bbox_count": len(boxed),
        "personnel_located_count": personnel_located,
        "certificates_located_count": cert_located,
    }


def _module_shared_context(
    routed: list[RoutedChunk],
    module_id: str,
    full_content: str,
) -> str:
    pieces: list[str] = []
    seen: set[str] = set()
    for item in routed:
        if item.module_id != module_id:
            continue
        text = item.chunk.content.strip()
        if text and text not in seen:
            pieces.append(text)
            seen.add(text)
        if sum(len(piece) for piece in pieces) >= 2400:
            break
    return "\n---\n".join(pieces)[:2400] or full_content[:1600]


def _shared_missing_field_context(
    routed: list[RoutedChunk],
    router: ModuleRouter,
    field_name: str,
    full_content: str,
    *,
    module_context_cache: dict[str, str],
) -> str:
    # 将同一模块的缺失字段对齐到同一份模块上下文，使 LLMRouter 自动把它们合并为单次批量请求。
    field_def = FIELD_REGISTRY.get(field_name)
    active_modules = {item.module_id for item in routed if item.module_id != "general"}
    if field_def and field_def.modules:
        matching_modules = [m for m in field_def.modules if m in active_modules]
        if len(matching_modules) == 1:
            mod_id = matching_modules[0]
            if mod_id not in module_context_cache:
                module_context_cache[mod_id] = _module_shared_context(routed, mod_id, full_content)
            return module_context_cache[mod_id]
    return _missing_field_context(routed, router, field_name, full_content)


def _missing_field_context(
    routed: list[RoutedChunk], router: ModuleRouter, field_name: str, full_content: str
) -> str:
    pieces: list[str] = []
    seen: set[str] = set()
    for item in routed:
        if field_name not in router.get_module_target_fields(item.module_id):
            continue
        text = item.chunk.content.strip()
        if text and text not in seen:
            pieces.append(text)
            seen.add(text)
        if sum(len(piece) for piece in pieces) >= 2400:
            break
    return "\n---\n".join(pieces)[:2400] or full_content[:1600]


def _chunk_offset(full_content: str, chunk: ChunkInfo) -> int:
    # 优先使用 chunker 给出的行位置作为搜索锚点，降低重复模板总是命中第一次出现的概率。
    lines = full_content.split("\n")
    anchor = 0
    if chunk.start_line > 1 and chunk.start_line <= len(lines):
        anchor = sum(len(line) + 1 for line in lines[: chunk.start_line - 1])
    pos = full_content.find(chunk.content, anchor)
    if pos != -1:
        return pos
    pos = full_content.find(chunk.content)
    return pos if pos != -1 else anchor


def _lift_offsets(fields: dict[str, ExtractedField], offset: int, full_content: str) -> None:
    if offset <= 0:
        return
    for field in fields.values():
        for span in field.values:
            if span.start < 0 or span.end < 0:
                continue
            span.start += offset
            span.end += offset
            if span.end <= len(full_content):
                start = max(0, span.start - 80)
                end = min(len(full_content), span.end + 80)
                span.ref = full_content[start:end].strip()


def _merge_field_maps(
    left: dict[str, ExtractedField], right: dict[str, ExtractedField]
) -> dict[str, ExtractedField]:
    merged = dict(left)
    for name, field in right.items():
        if name not in merged:
            merged[name] = field
            continue
        existing = merged[name]
        by_key = {(v.value, v.start, v.end, v.source): v for v in existing.values}
        for value in field.values:
            by_key.setdefault((value.value, value.start, value.end, value.source), value)
        existing.values = sorted(by_key.values(), key=lambda x: x.confidence, reverse=True)
        if existing.values:
            existing.primary_value = existing.values[0].value
            existing.confidence = existing.values[0].confidence
        existing.conflicts = list(dict.fromkeys([*existing.conflicts, *field.conflicts]))
    return merged
