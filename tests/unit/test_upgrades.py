from concurrent.futures import ThreadPoolExecutor
import json
import time
from pathlib import Path

import pytest

from tender_extract import CustomFieldSpec, LLMCacheStore, RuleExtractor
from tender_extract.document_parser import ParsedDocument
from tender_extract.evidence import EvidenceLocator
from tender_extract.llm_router import LLMRouter
from tender_extract.pipeline import ExtractionPipeline
from tender_extract.schema import (
    CertificateRecord,
    EvidenceSpan,
    ExtractedField,
    LLMRequest,
    PersonnelRecord,
    ProcessingConfig,
)


pytestmark = pytest.mark.unit


def _make_valid_id(prefix14: str) -> str:
    body = prefix14 + "852"
    weights = [7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2]
    check_chars = "10X98765432"
    total = sum(int(body[i]) * weights[i] for i in range(17))
    return body + check_chars[total % 11]


def test_sqlite_cache_ttl_lru_legacy_migration_and_thread_safety(tmp_path: Path) -> None:
    legacy_path = tmp_path / "llm_cache.json"
    legacy_path.write_text(
        json.dumps(
            {
                "legacy-key": {
                    "field_name": "construction_site",
                    "extracted_values": ["青羊区"],
                    "confidence": 0.9,
                    "reasoning": "legacy",
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    store = LLMCacheStore(tmp_path, ttl_hours=24.0, max_entries=5)
    assert store.get("legacy-key")["extracted_values"] == ["青羊区"]

    def _writer(i: int) -> None:
        store.set(
            f"k-{i}",
            {
                "field_name": f"f-{i}",
                "extracted_values": [f"v-{i}"],
                "confidence": 0.8,
                "reasoning": "",
            },
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(_writer, range(12)))

    exported = store.export_dict()
    assert len(exported) <= 5

    expiring_dir = tmp_path / "ttl"
    short_store = LLMCacheStore(expiring_dir, ttl_hours=0.00001, max_entries=10)
    short_store.set(
        "temp",
        {"field_name": "x", "extracted_values": ["1"], "confidence": 0.8, "reasoning": ""},
    )
    time.sleep(0.06)
    assert short_store.get("temp") is None


def test_llm_router_batches_same_context_and_populates_per_field_cache(
    tmp_path: Path, monkeypatch
) -> None:
    router = LLMRouter(
        ProcessingConfig(
            llm_provider="siliconflow",
            llm_api_key="test-key",
            cache_dir=str(tmp_path),
            persist_llm_cache=True,
            llm_batch_size=4,
        )
    )
    calls: list[str] = []

    def fake_complete(prompt: str, *, max_tokens=None, json_mode=False):
        calls.append(prompt)
        return json.dumps(
            {
                "fields": {
                    "construction_site": {
                        "extracted_values": ["成都市高新区"],
                        "confidence": 0.91,
                        "reasoning": "原文明确写出",
                    },
                    "project_duration": {
                        "extracted_values": ["180日历天"],
                        "confidence": 0.89,
                        "reasoning": "工期要求",
                    },
                }
            },
            ensure_ascii=False,
        )

    monkeypatch.setattr(router, "_complete", fake_complete)
    shared_text = "项目概况：建设地点位于成都市高新区，计划工期180日历天。"
    requests = [
        LLMRequest(chunk_text=shared_text, field_name="construction_site", field_type="construction_site"),
        LLMRequest(chunk_text=shared_text, field_name="project_duration", field_type="project_duration"),
    ]

    responses = router.extract_batch_with_llm(requests)
    assert len(calls) == 1
    assert responses["construction_site"].extracted_values == ["成都市高新区"]
    assert responses["project_duration"].extracted_values == ["180日历天"]

    # 后续单字段调用应直接命中刚才批量写入的单字段缓存，不再触发网络调用
    single = router.extract_with_llm(requests[0])
    assert single is not None
    assert single.extracted_values == ["成都市高新区"]
    assert len(calls) == 1
    assert router.cache_hits == 1


def test_local_llm_endpoint_ignores_broken_socks_proxy_env(monkeypatch) -> None:
    monkeypatch.setenv("ALL_PROXY", "socks5://127.0.0.1:1080")
    monkeypatch.setenv("HTTPS_PROXY", "socks5://127.0.0.1:1080")
    router = LLMRouter(
        ProcessingConfig(
            llm_provider="vllm",
            llm_model="Qwen/Qwen3-8B",
            llm_base_url="http://127.0.0.1:8000/v1",
            persist_llm_cache=False,
        )
    )
    assert router.is_enabled() is True


def test_custom_field_spec_regex_and_llm_recovery(tmp_path: Path, monkeypatch) -> None:
    doc = tmp_path / "custom_fields.md"
    doc.write_text(
        "# 商务条款\n项目名称：智慧园区升级采购项目\n质保期：36个月免费维保\n违约金上限不超过合同总额的10%。\n",
        encoding="utf-8",
    )
    config = ProcessingConfig(
        llm_provider="siliconflow",
        llm_api_key="test-key",
        persist_llm_cache=False,
        recover_missing_fields_with_llm=False,
        custom_fields=[
            CustomFieldSpec(
                name="warranty_period",
                description="质保期或免费维护期",
                patterns=[r"质保期[：:]\s*([^，。\n]{2,20})"],
                confidence=0.96,
                llm_extract=False,
            ),
            CustomFieldSpec(
                name="penalty_cap",
                description="违约金上限比例",
                llm_extract=True,
            ),
        ],
    )
    pipeline = ExtractionPipeline(config)
    monkeypatch.setattr(
        pipeline.llm,
        "_complete",
        lambda prompt, **kw: json.dumps(
            {"extracted_values": ["合同总额的10%"], "confidence": 0.87, "reasoning": "商务条款"},
            ensure_ascii=False,
        ),
    )

    result = pipeline.extract_file(str(doc))
    assert result.fields["warranty_period"].primary_value == "36个月免费维保"
    assert result.fields["warranty_period"].values[0].location is not None
    assert result.fields["penalty_cap"].primary_value == "合同总额的10%"
    assert result.fields["penalty_cap"].values[0].location.source_text == "合同总额的10%"


def test_evidence_locator_uses_page_segments_and_in_memory_geometry_plus_personnel_records(
    tmp_path: Path,
) -> None:
    valid_id = _make_valid_id("11010119900307")
    page1 = "项目名称：跨页重复测试项目\n开标时间：2026年5月1日"
    page2 = f"投标截止时间：2026年5月1日\n项目经理：周明\n身份证号：{valid_id}\n建造师证书编号：JZ2026008899"
    content = f"{page1}\n\n{page2}"
    p2_start = len(page1) + 2

    parsed = ParsedDocument(
        content=content,
        filename="synthetic.pdf",
        original_format="pdf",
        total_pages=2,
        page_contents=[page1, page2],
        page_segments=[(1, 0, len(page1)), (2, p2_start, len(content))],
        pdf_page_geometry={
            2: {
                "width": 595.0,
                "height": 842.0,
                "lines": [
                    {
                        "text": "投标截止时间：2026 年 5 月 1 日",
                        "compact": "投标截止时间：2026年5月1日",
                        "bbox": (72.0, 100.0, 260.0, 114.0),
                        "spans": [("投标截止时间：2026 年 5 月 1 日", 72.0, 100.0, 260.0, 114.0)],
                        "compact_map": [
                            (0, idx, c_idx)
                            for c_idx, idx in enumerate(
                                i for i, ch in enumerate("投标截止时间：2026 年 5 月 1 日") if not ch.isspace()
                            )
                        ],
                    },
                    {
                        "text": "项目经理：周明",
                        "compact": "项目经理：周明",
                        "bbox": (72.0, 130.0, 180.0, 144.0),
                        "spans": [("项目经理：周明", 72.0, 130.0, 180.0, 144.0)],
                        "compact_map": [(0, i, i) for i in range(len("项目经理：周明"))],
                    },
                    {
                        "text": "建造师证书编号：JZ2026008899",
                        "compact": "建造师证书编号：JZ2026008899",
                        "bbox": (72.0, 160.0, 280.0, 174.0),
                        "spans": [("建造师证书编号：JZ2026008899", 72.0, 160.0, 280.0, 174.0)],
                        "compact_map": [(0, i, i) for i in range(len("建造师证书编号：JZ2026008899"))],
                    },
                ],
            }
        },
    )

    date_offset = content.rindex("2026年5月1日")
    span = EvidenceSpan(
        value="2026年5月1日",
        start=date_offset,
        end=date_offset + len("2026年5月1日"),
        confidence=0.98,
        source="regex_enhanced",
    )
    fields = {
        "bid_date": ExtractedField(
            field_name="bid_date",
            field_type="bid_date",
            values=[span],
            primary_value="2026年5月1日",
            confidence=0.98,
        )
    }
    people = [PersonnelRecord(name="周明", role="项目经理", id_card=valid_id, confidence=0.9)]
    certs = [CertificateRecord(cert_type="建造师", cert_number="JZ2026008899", holder_name="周明")]

    locator = EvidenceLocator(parsed, tmp_path / "nonexistent.pdf", "synthetic.pdf")
    locator.enrich_fields(fields)
    locator.enrich_records(people, certs)

    # 即使第1页也有“2026年5月1日”，基于 page_segments 偏移应精确定位到第2页而非误落第1页
    assert span.location is not None
    assert span.location.page == 2
    assert span.location.bbox is not None
    assert people[0].location is not None
    assert people[0].location.page == 2
    assert people[0].location.bbox is not None
    assert certs[0].location is not None
    assert certs[0].location.page == 2
    assert certs[0].location.bbox is not None


def test_rule_extractor_backward_compatible_facade() -> None:
    extractor = RuleExtractor()
    fields = extractor.extract_fields("项目名称：兼容门面测试工程\n项目编号：FACADE-001\n")
    assert fields["project_number"].primary_value == "FACADE-001"
    assert extractor.validate_extraction(fields["project_number"]) is True
