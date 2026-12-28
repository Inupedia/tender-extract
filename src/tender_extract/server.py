"""HTTP service wrapper for tender-extract.

The server stays thin while production-hardened: heavy stateless components (regex engine,
chunker, module router, personnel extractor, SQLite LLM cache store) are reused across
requests, API keys are verified in constant time, and single-file, batch, and project-level
tender-package endpoints are exposed for upper-layer business systems.
"""
from __future__ import annotations

from functools import lru_cache
import hmac
import json
import logging
import os
import tempfile
import uuid
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool
import yaml

from .chunker import ChunkingConfig, DocumentChunker
from .configurable_engine import ConfigurableExtractionEngine
from .document_parser import (
    PADDLEOCR_AVAILABLE,
    PYMUPDF_AVAILABLE,
    PYTHON_DOCX_AVAILABLE,
    DocumentParser,
)
from .llm_providers import get_provider, list_providers, provider_public_dict
from .merge import FieldMerger
from .module_router import ModuleRouter
from .personnel_extractor import PersonnelExtractor
from .pipeline import ExtractionPipeline
from .schema import CustomFieldSpec, ProcessingConfig
from .tender_package import (
    PackageDocument,
    TenderPackageManifest,
    extract_package,
    validate_package_manifest,
)

logger = logging.getLogger(__name__)

SERVER_VERSION = os.getenv("TENDER_SERVER_VERSION", "dev")
MAX_UPLOAD_MB = int(os.getenv("TENDER_SERVER_MAX_UPLOAD_MB", "50"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
MAX_PACKAGE_UPLOAD_MB = int(
    os.getenv("TENDER_SERVER_MAX_PACKAGE_UPLOAD_MB", str(max(200, MAX_UPLOAD_MB * 4)))
)
MAX_PACKAGE_UPLOAD_BYTES = MAX_PACKAGE_UPLOAD_MB * 1024 * 1024
DEFAULT_LLM_PROVIDER = os.getenv("TENDER_SERVER_LLM_PROVIDER", "none")
DEFAULT_LLM_MODEL = os.getenv("TENDER_SERVER_LLM_MODEL") or None
DEFAULT_LLM_BASE_URL = os.getenv("TENDER_SERVER_LLM_BASE_URL") or None
DEFAULT_LLM_API_KEY = os.getenv("TENDER_SERVER_LLM_API_KEY") or None
DEFAULT_USE_OCR = os.getenv("TENDER_SERVER_USE_OCR", "false").lower() in {"1", "true", "yes", "on"}
CACHE_DIR = os.getenv("TENDER_SERVER_CACHE_DIR", "/data/cache")
CACHE_TTL_HOURS = float(os.getenv("TENDER_SERVER_CACHE_TTL_HOURS", "24"))
API_KEY = os.getenv("TENDER_SERVER_API_KEY") or None
SUPPORTED_SUFFIXES = {".pdf", ".docx", ".txt", ".md", ".markdown"}

_SHARED_ROUTER = ModuleRouter()
_SHARED_ENGINE = ConfigurableExtractionEngine()
_SHARED_PERSONNEL = PersonnelExtractor()
_SHARED_MERGER = FieldMerger()


@lru_cache(maxsize=2)
def _get_shared_parser(use_ocr: bool) -> DocumentParser:
    return DocumentParser(use_ocr=use_ocr)


@lru_cache(maxsize=8)
def _get_shared_chunker(max_tokens: int, overlap_tokens: int) -> DocumentChunker:
    return DocumentChunker(
        ChunkingConfig(
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
            min_chunk_tokens=200,
        )
    )


def _build_pipeline(config: ProcessingConfig) -> ExtractionPipeline:
    shared_engine = (
        _SHARED_ENGINE
        if not config.custom_patterns and not config.custom_fields
        else ConfigurableExtractionEngine(config.custom_patterns, config.custom_fields)
    )
    return ExtractionPipeline(
        config,
        parser=_get_shared_parser(config.use_ocr),
        chunker=_get_shared_chunker(config.max_chunk_tokens, config.overlap_tokens),
        router=_SHARED_ROUTER,
        engine=shared_engine,
        personnel_extractor=_SHARED_PERSONNEL,
        merger=_SHARED_MERGER,
    )


app = FastAPI(
    title="tender-extract-server",
    version=SERVER_VERSION,
    description="中文采购与招投标文档结构化抽取服务",
    docs_url="/docs",
    redoc_url="/redoc",
)


def _require_api_key(x_api_key: Annotated[str | None, Header()] = None) -> None:
    """Protect extraction endpoints only when TENDER_SERVER_API_KEY is configured."""

    if API_KEY and (not x_api_key or not hmac.compare_digest(x_api_key, API_KEY)):
        raise HTTPException(status_code=401, detail="invalid API key")


def _resolve_provider(provider_id: str):
    try:
        return get_provider(provider_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _default_provider_id() -> str:
    try:
        return get_provider(DEFAULT_LLM_PROVIDER).id
    except ValueError:
        return "none"


def _parse_custom_fields(raw_json: str | None) -> list[CustomFieldSpec]:
    if not raw_json or not raw_json.strip():
        return []
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"invalid custom_fields JSON: {exc.msg}") from exc
    if not isinstance(parsed, list):
        raise HTTPException(status_code=400, detail="custom_fields must be a JSON array")
    try:
        return [CustomFieldSpec.model_validate(item) for item in parsed]
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=f"invalid custom_fields specification: {exc}") from exc


def _make_processing_config(
    *,
    llm_provider: str | None,
    llm_model: str | None,
    llm_base_url: str | None,
    x_llm_api_key: str | None,
    confidence_threshold: float,
    include_pii: bool,
    use_ocr: bool | None,
    custom_fields: list[CustomFieldSpec],
):
    provider_spec = _resolve_provider(llm_provider or DEFAULT_LLM_PROVIDER)
    uses_server_default = provider_spec.id == _default_provider_id()
    effective_model = llm_model or (DEFAULT_LLM_MODEL if uses_server_default else None)
    effective_base_url = llm_base_url or (DEFAULT_LLM_BASE_URL if uses_server_default else None)
    effective_api_key = x_llm_api_key or (DEFAULT_LLM_API_KEY if uses_server_default else None)
    config = ProcessingConfig(
        llm_provider=provider_spec.id,
        llm_model=effective_model,
        llm_base_url=effective_base_url,
        llm_api_key=effective_api_key,
        confidence_threshold=confidence_threshold,
        include_pii=include_pii,
        use_ocr=DEFAULT_USE_OCR if use_ocr is None else use_ocr,
        cache_dir=CACHE_DIR,
        cache_ttl_hours=CACHE_TTL_HOURS,
        persist_llm_cache=True,
        custom_fields=custom_fields,
    )
    return provider_spec, config


def _validate_suffix(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise HTTPException(
            status_code=415,
            detail=f"unsupported file type: {suffix or '(none)'}; supported: {', '.join(sorted(SUPPORTED_SUFFIXES))}",
        )
    return suffix


async def _stream_upload_to_path(
    upload: UploadFile,
    dest_path: Path,
    *,
    remaining_budget_bytes: int,
    limit_mb: int,
) -> int:
    written = 0
    with dest_path.open("wb") as out:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            written += len(chunk)
            if written > remaining_budget_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"upload exceeds {limit_mb} MB upload limit",
                )
            out.write(chunk)
    if written == 0:
        raise HTTPException(status_code=400, detail=f"empty upload: {upload.filename or 'file'}")
    return written


@app.get("/healthz", tags=["system"])
def healthz() -> dict[str, str]:
    return {"status": "ok", "version": SERVER_VERSION}


@app.get("/v1/providers", tags=["system"])
def providers() -> dict[str, object]:
    """Return provider metadata only; no configured secret values are exposed."""

    return {
        "providers": [provider_public_dict(spec) for spec in list_providers()],
        "custom_openai_compatible": {
            "provider": "openai_compat",
            "base_url_env": "LLM_BASE_URL",
            "api_key_env": "LLM_API_KEY",
        },
    }


@app.get("/v1/info", tags=["system"])
def info() -> dict[str, object]:
    return {
        "name": "tender-extract-server",
        "version": SERVER_VERSION,
        "max_upload_mb": MAX_UPLOAD_MB,
        "max_package_upload_mb": MAX_PACKAGE_UPLOAD_MB,
        "default_llm_provider": _default_provider_id(),
        "default_llm_model": DEFAULT_LLM_MODEL,
        "supported_formats": sorted(SUPPORTED_SUFFIXES),
        "provider_discovery": "/v1/providers",
        "capabilities": {
            "pdf": PYMUPDF_AVAILABLE,
            "docx": PYTHON_DOCX_AVAILABLE,
            "ocr": PADDLEOCR_AVAILABLE,
            "structured_evidence": True,
            "personnel_evidence": True,
            "pii_redaction_default": True,
            "multi_llm_provider": True,
            "llm_batching": True,
            "sqlite_llm_cache": True,
            "custom_fields": True,
            "package_extraction": True,
            "batch_extraction": True,
            "api_key_configured": bool(API_KEY),
        },
    }


@app.post("/v1/extract", tags=["extraction"], dependencies=[Depends(_require_api_key)])
async def extract_document(
    file: Annotated[UploadFile, File(description="PDF / DOCX / TXT / Markdown document")],
    llm_provider: Annotated[str | None, Query(description="Override server default LLM provider")] = None,
    llm_model: Annotated[str | None, Query(description="Override server default model")] = None,
    llm_base_url: Annotated[str | None, Query(description="Override provider API base URL")] = None,
    x_llm_api_key: Annotated[
        str | None,
        Header(alias="X-LLM-API-Key", description="Request-scoped upstream LLM API key; never returned"),
    ] = None,
    confidence_threshold: Annotated[float, Query(ge=0.0, le=1.0)] = 0.7,
    include_pii: Annotated[bool, Query(description="Return unmasked PII; default false")] = False,
    use_ocr: Annotated[bool | None, Query(description="Request OCR when OCR dependencies are installed")] = None,
    custom_fields: Annotated[
        str | None,
        Query(description="Optional JSON array of CustomFieldSpec objects for dynamic schema extraction"),
    ] = None,
) -> JSONResponse:
    filename = Path(file.filename or "upload").name
    try:
        suffix = _validate_suffix(filename)
    except HTTPException:
        await file.close()
        raise

    temp_path: Path | None = None
    request_id = uuid.uuid4().hex

    try:
        parsed_custom_fields = _parse_custom_fields(custom_fields)
        provider_spec, config = _make_processing_config(
            llm_provider=llm_provider,
            llm_model=llm_model,
            llm_base_url=llm_base_url,
            x_llm_api_key=x_llm_api_key,
            confidence_threshold=confidence_threshold,
            include_pii=include_pii,
            use_ocr=use_ocr,
            custom_fields=parsed_custom_fields,
        )

        with tempfile.NamedTemporaryFile(prefix="tender-extract-", suffix=suffix, delete=False) as tmp:
            temp_path = Path(tmp.name)

        await _stream_upload_to_path(
            file,
            temp_path,
            remaining_budget_bytes=MAX_UPLOAD_BYTES,
            limit_mb=MAX_UPLOAD_MB,
        )

        def _run() -> dict[str, object]:
            pipeline = _build_pipeline(config)
            result = pipeline.extract_file(str(temp_path), document_id=filename)
            return result.model_dump(mode="json")

        result = await run_in_threadpool(_run)
        return JSONResponse(
            {
                "request_id": request_id,
                "server_version": SERVER_VERSION,
                "llm_provider": provider_spec.id,
                "llm_model": config.llm_model or provider_spec.default_model or None,
                "result": result,
            },
            headers={"X-Request-ID": request_id},
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("extraction failed request_id=%s filename=%s", request_id, filename)
        raise HTTPException(status_code=422, detail=f"extraction failed: {type(exc).__name__}") from exc
    finally:
        await file.close()
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


@app.post("/v1/extract/batch", tags=["extraction"], dependencies=[Depends(_require_api_key)])
async def extract_batch_documents(
    files: Annotated[list[UploadFile], File(description="Multiple PDF / DOCX / TXT / Markdown documents")],
    llm_provider: Annotated[str | None, Query(description="Override server default LLM provider")] = None,
    llm_model: Annotated[str | None, Query(description="Override server default model")] = None,
    llm_base_url: Annotated[str | None, Query(description="Override provider API base URL")] = None,
    x_llm_api_key: Annotated[
        str | None,
        Header(alias="X-LLM-API-Key", description="Request-scoped upstream LLM API key; never returned"),
    ] = None,
    confidence_threshold: Annotated[float, Query(ge=0.0, le=1.0)] = 0.7,
    include_pii: Annotated[bool, Query(description="Return unmasked PII; default false")] = False,
    use_ocr: Annotated[bool | None, Query(description="Request OCR when OCR dependencies are installed")] = None,
    custom_fields: Annotated[
        str | None,
        Query(description="Optional JSON array of CustomFieldSpec objects"),
    ] = None,
) -> JSONResponse:
    if not files:
        raise HTTPException(status_code=400, detail="at least one file is required")

    request_id = uuid.uuid4().hex
    try:
        parsed_custom_fields = _parse_custom_fields(custom_fields)
        provider_spec, config = _make_processing_config(
            llm_provider=llm_provider,
            llm_model=llm_model,
            llm_base_url=llm_base_url,
            x_llm_api_key=x_llm_api_key,
            confidence_threshold=confidence_threshold,
            include_pii=include_pii,
            use_ocr=use_ocr,
            custom_fields=parsed_custom_fields,
        )

        with tempfile.TemporaryDirectory(prefix="tender-batch-") as tmp_dir:
            staged: list[tuple[str, Path]] = []
            remaining = MAX_PACKAGE_UPLOAD_BYTES
            for idx, upload in enumerate(files):
                filename = Path(upload.filename or f"upload_{idx}").name
                _validate_suffix(filename)
                dest = Path(tmp_dir) / f"{idx:03d}_{filename}"
                used = await _stream_upload_to_path(
                    upload,
                    dest,
                    remaining_budget_bytes=remaining,
                    limit_mb=MAX_PACKAGE_UPLOAD_MB,
                )
                remaining -= used
                staged.append((filename, dest))

            def _run_batch() -> list[dict[str, object]]:
                pipeline = _build_pipeline(config)
                outputs: list[dict[str, object]] = []
                for orig_name, disk_path in staged:
                    extracted = pipeline.extract_file(str(disk_path), document_id=orig_name)
                    payload = extracted.model_dump(mode="json")
                    payload["metadata"]["filename"] = orig_name
                    outputs.append(payload)
                return outputs

            results = await run_in_threadpool(_run_batch)

        return JSONResponse(
            {
                "request_id": request_id,
                "server_version": SERVER_VERSION,
                "llm_provider": provider_spec.id,
                "llm_model": config.llm_model or provider_spec.default_model or None,
                "count": len(results),
                "results": results,
            },
            headers={"X-Request-ID": request_id},
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("batch extraction failed request_id=%s", request_id)
        raise HTTPException(status_code=422, detail=f"batch extraction failed: {type(exc).__name__}") from exc
    finally:
        for upload in files:
            await upload.close()


def _parse_package_manifest_payload(raw_manifest: str) -> dict[str, Any]:
    text = (raw_manifest or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="manifest is required")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        try:
            data = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise HTTPException(status_code=400, detail=f"invalid manifest JSON/YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise HTTPException(status_code=400, detail="manifest must be a JSON/YAML object")
    return data


@app.post("/v1/package/extract", tags=["extraction"], dependencies=[Depends(_require_api_key)])
async def extract_tender_package(
    manifest: Annotated[
        str,
        Form(description="JSON or YAML TenderPackageManifest; each document.path maps to an uploaded filename"),
    ],
    files: Annotated[
        list[UploadFile],
        File(description="Uploaded tender / amendment / clarification / bid files referenced by manifest"),
    ],
    llm_provider: Annotated[str | None, Query(description="Override server default LLM provider")] = None,
    llm_model: Annotated[str | None, Query(description="Override server default model")] = None,
    llm_base_url: Annotated[str | None, Query(description="Override provider API base URL")] = None,
    x_llm_api_key: Annotated[
        str | None,
        Header(alias="X-LLM-API-Key", description="Request-scoped upstream LLM API key; never returned"),
    ] = None,
    confidence_threshold: Annotated[float, Query(ge=0.0, le=1.0)] = 0.7,
    include_pii: Annotated[bool, Query(description="Return unmasked PII; default false")] = False,
    use_ocr: Annotated[bool | None, Query(description="Request OCR when OCR dependencies are installed")] = None,
    custom_fields: Annotated[
        str | None,
        Query(description="Optional JSON array of CustomFieldSpec objects"),
    ] = None,
) -> JSONResponse:
    if not files:
        raise HTTPException(status_code=400, detail="at least one uploaded file is required")

    request_id = uuid.uuid4().hex
    try:
        parsed_custom_fields = _parse_custom_fields(custom_fields)
        provider_spec, config = _make_processing_config(
            llm_provider=llm_provider,
            llm_model=llm_model,
            llm_base_url=llm_base_url,
            x_llm_api_key=x_llm_api_key,
            confidence_threshold=confidence_threshold,
            include_pii=include_pii,
            use_ocr=use_ocr,
            custom_fields=parsed_custom_fields,
        )
        raw_payload = _parse_package_manifest_payload(manifest)
        try:
            manifest_obj = TenderPackageManifest.model_validate(raw_payload)
        except ValidationError as exc:
            raise HTTPException(status_code=400, detail=f"invalid package manifest: {exc}") from exc

        with tempfile.TemporaryDirectory(prefix="tender-package-") as tmp_dir:
            tmp_root = Path(tmp_dir).resolve()
            uploaded_by_name: dict[str, Path] = {}
            remaining = MAX_PACKAGE_UPLOAD_BYTES

            for idx, upload in enumerate(files):
                orig_name = Path(upload.filename or f"upload_{idx}").name
                _validate_suffix(orig_name)
                if orig_name in uploaded_by_name:
                    raise HTTPException(
                        status_code=400,
                        detail=f"duplicate uploaded filename in package request: {orig_name}",
                    )
                dest = (tmp_root / f"{idx:03d}_{orig_name}").resolve()
                used = await _stream_upload_to_path(
                    upload,
                    dest,
                    remaining_budget_bytes=remaining,
                    limit_mb=MAX_PACKAGE_UPLOAD_MB,
                )
                remaining -= used
                uploaded_by_name[orig_name] = dest

            bound_docs: list[PackageDocument] = []
            for doc in manifest_obj.documents:
                # 仅允许绑定本次请求上传的文件名，严禁通过 manifest.path 访问宿主机任意路径
                requested_name = Path(doc.path).name
                staged_path = uploaded_by_name.get(doc.path) or uploaded_by_name.get(requested_name)
                if staged_path is None:
                    raise HTTPException(
                        status_code=400,
                        detail=f"manifest document '{doc.id}' references '{doc.path}', which was not uploaded",
                    )
                bound_docs.append(doc.model_copy(update={"path": str(staged_path)}))

            bound_manifest = manifest_obj.model_copy(update={"documents": bound_docs})
            try:
                validate_package_manifest(bound_manifest, check_files=True)
            except (ValueError, FileNotFoundError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

            def _run_package() -> dict[str, object]:
                pipeline = _build_pipeline(config)
                pkg_result = extract_package(bound_manifest, config, pipeline=pipeline)
                # 还原响应中对外展示的文件名为原始上传名，不暴露容器临时目录路径
                for doc_id, doc_res in pkg_result.documents.items():
                    orig_doc = next((d for d in manifest_obj.documents if d.id == doc_id), None)
                    if orig_doc is not None:
                        clean_name = Path(orig_doc.path).name
                        doc_res.document.path = clean_name
                        doc_res.extraction.metadata.filename = clean_name
                return pkg_result.model_dump(mode="json")

            package_payload = await run_in_threadpool(_run_package)

        return JSONResponse(
            {
                "request_id": request_id,
                "server_version": SERVER_VERSION,
                "llm_provider": provider_spec.id,
                "llm_model": config.llm_model or provider_spec.default_model or None,
                "result": package_payload,
            },
            headers={"X-Request-ID": request_id},
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("package extraction failed request_id=%s", request_id)
        raise HTTPException(status_code=422, detail=f"package extraction failed: {type(exc).__name__}") from exc
    finally:
        for upload in files:
            await upload.close()
