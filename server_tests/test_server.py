import json
from pathlib import Path
from urllib.parse import quote

from fastapi.testclient import TestClient

import tender_extract.server as server
from tender_extract.server import app


client = TestClient(app)
ROOT = Path(__file__).resolve().parents[1]


def test_healthz() -> None:
    response = client.get("/healthz")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert "version" in payload


def test_info_reports_runtime_capabilities() -> None:
    response = client.get("/v1/info")
    assert response.status_code == 200
    payload = response.json()
    assert payload["name"] == "tender-extract-server"
    assert payload["capabilities"]["pdf"] is True
    assert payload["capabilities"]["structured_evidence"] is True
    assert payload["capabilities"]["personnel_evidence"] is True
    assert payload["capabilities"]["pii_redaction_default"] is True
    assert payload["capabilities"]["multi_llm_provider"] is True
    assert payload["capabilities"]["llm_batching"] is True
    assert payload["capabilities"]["sqlite_llm_cache"] is True
    assert payload["capabilities"]["custom_fields"] is True
    assert payload["capabilities"]["package_extraction"] is True
    assert payload["capabilities"]["batch_extraction"] is True
    assert payload["provider_discovery"] == "/v1/providers"


def test_provider_discovery_lists_common_providers() -> None:
    response = client.get("/v1/providers")
    assert response.status_code == 200
    payload = response.json()
    providers = {item["id"]: item for item in payload["providers"]}

    assert {
        "openai",
        "anthropic",
        "gemini",
        "deepseek",
        "qwen",
        "siliconflow",
        "openrouter",
        "ollama",
        "vllm",
        "openai_compat",
    }.issubset(providers)
    assert providers["deepseek"]["api_key_env"] == "DEEPSEEK_API_KEY"
    assert providers["vllm"]["local"] is True
    assert providers["vllm"]["auth_required"] is False
    assert payload["custom_openai_compatible"]["provider"] == "openai_compat"


def test_extract_real_example_pdf() -> None:
    path = ROOT / "examples" / "example.pdf"
    with path.open("rb") as handle:
        response = client.post(
            "/v1/extract?llm_provider=none&use_ocr=false",
            files={"file": (path.name, handle, "application/pdf")},
        )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert response.headers["x-request-id"] == payload["request_id"]
    assert payload["llm_provider"] == "none"
    result = payload["result"]
    assert result["metadata"]["total_pages"] == 10
    assert result["fields"]["project_number"]["primary_value"] == "2024BFFFZ01583"
    assert result["fields"]["tenderer"]["primary_value"] == "合肥市公安局瑶海分局"
    assert result["fields"]["procurement_agent"]["primary_value"] == "合肥市政府采购中心"
    assert result["fields"]["budget_amount"]["primary_value"] == "437.677万元"
    assert result["fields"]["project_name"]["primary_value"].startswith("合肥市公安局瑶海分局雪亮工程")
    evidence = result["fields"]["project_number"]["values"][0]["location"]
    assert evidence["document_id"] == "example.pdf"
    assert evidence["page"] == 1
    assert evidence["bbox"] is not None


def test_extract_supports_dynamic_custom_fields() -> None:
    custom = json.dumps(
        [
            {
                "name": "warranty_period",
                "description": "质保期限",
                "patterns": [r"质保期[：:]\s*([^，。\n]{2,20})"],
                "confidence": 0.96,
                "llm_extract": False,
            }
        ],
        ensure_ascii=False,
    )
    doc = "项目名称：定制字段服务测试\n质保期：三年免费质保\n".encode("utf-8")
    response = client.post(
        f"/v1/extract?llm_provider=none&custom_fields={quote(custom)}",
        files={"file": ("custom.md", doc, "text/markdown")},
    )
    assert response.status_code == 200, response.text
    fields = response.json()["result"]["fields"]
    assert fields["warranty_period"]["primary_value"] == "三年免费质保"

    bad = client.post(
        "/v1/extract?llm_provider=none&custom_fields=not-json",
        files={"file": ("custom.md", doc, "text/markdown")},
    )
    assert bad.status_code == 400


def test_batch_extract_multiple_files() -> None:
    response = client.post(
        "/v1/extract/batch?llm_provider=none",
        files=[
            ("files", ("a.md", "项目名称：甲采购项目\n项目编号：BATCH-A01\n".encode("utf-8"), "text/markdown")),
            ("files", ("b.md", "项目名称：乙采购项目\n项目编号：BATCH-B02\n".encode("utf-8"), "text/markdown")),
        ],
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["count"] == 2
    assert payload["results"][0]["fields"]["project_number"]["primary_value"] == "BATCH-A01"
    assert payload["results"][1]["fields"]["project_number"]["primary_value"] == "BATCH-B02"


def test_package_extract_resolves_amendments_and_isolates_bidders() -> None:
    manifest = {
        "package_id": "pkg-2026-01",
        "project_name": "智慧水务多文件招标包",
        "documents": [
            {"id": "tender-v1", "path": "tender.md", "role": "tender", "revision": 1},
            {
                "id": "amend-v2",
                "path": "amendment.md",
                "role": "amendment",
                "revision": 2,
            },
            {"id": "bid-a", "path": "bid_a.md", "role": "bid", "bidder": "甲工程有限公司"},
            {"id": "bid-b", "path": "bid_b.md", "role": "bid", "bidder": "乙建设集团有限公司"},
        ],
    }
    response = client.post(
        "/v1/package/extract?llm_provider=none",
        data={"manifest": json.dumps(manifest, ensure_ascii=False)},
        files=[
            (
                "files",
                (
                    "tender.md",
                    "项目名称：智慧水务多文件招标包\n项目编号：PKG-2026-01\n预算金额：500万元\n".encode("utf-8"),
                    "text/markdown",
                ),
            ),
            (
                "files",
                (
                    "amendment.md",
                    "预算金额：580万元\n投标截止时间：2026-09-20 10:00:00\n".encode("utf-8"),
                    "text/markdown",
                ),
            ),
            (
                "files",
                (
                    "bid_a.md",
                    "投标人：甲工程有限公司\n投标报价：550万元\n".encode("utf-8"),
                    "text/markdown",
                ),
            ),
            (
                "files",
                (
                    "bid_b.md",
                    "投标人：乙建设集团有限公司\n投标报价：560万元\n".encode("utf-8"),
                    "text/markdown",
                ),
            ),
        ],
    )
    assert response.status_code == 200, response.text
    pkg = response.json()["result"]
    assert pkg["package_id"] == "pkg-2026-01"
    # 补遗文件优先级高于原招标文件
    assert pkg["tender_fields"]["budget_amount"]["primary_value"] == "580万元"
    assert pkg["tender_fields"]["budget_amount"]["selected_from_document"] == "amend-v2"
    # A/B 投标人报价严格隔离
    assert pkg["bidder_fields"]["甲工程有限公司"]["bid_amount"]["primary_value"] == "550万元"
    assert pkg["bidder_fields"]["乙建设集团有限公司"]["bid_amount"]["primary_value"] == "560万元"


def test_package_extract_blocks_unuploaded_host_paths() -> None:
    manifest = {
        "package_id": "pkg-traversal",
        "documents": [{"id": "leak", "path": "/etc/passwd", "role": "tender"}],
    }
    response = client.post(
        "/v1/package/extract?llm_provider=none",
        data={"manifest": json.dumps(manifest)},
        files=[("files", ("safe.md", b"project_number: SAFE-12345", "text/markdown"))],
    )
    assert response.status_code == 400
    assert "was not uploaded" in response.json()["detail"]


def test_rejects_unsupported_upload() -> None:
    response = client.post(
        "/v1/extract",
        files={"file": ("sample.exe", b"not a document", "application/octet-stream")},
    )
    assert response.status_code == 415


def test_rejects_unknown_llm_provider() -> None:
    response = client.post(
        "/v1/extract?llm_provider=not-a-provider",
        files={"file": ("sample.txt", b"project name: demo", "text/plain")},
    )
    assert response.status_code == 400
    assert "未知 LLM 提供商" in response.json()["detail"]


def test_optional_api_key_protects_extraction(monkeypatch) -> None:
    monkeypatch.setattr(server, "API_KEY", "test-secret")

    missing = client.post(
        "/v1/extract",
        files={"file": ("sample.txt", b"project name: demo", "text/plain")},
    )
    assert missing.status_code == 401

    allowed = client.post(
        "/v1/extract?llm_provider=none",
        headers={"X-API-Key": "test-secret"},
        files={"file": ("sample.txt", b"project name: demo", "text/plain")},
    )
    assert allowed.status_code == 200
