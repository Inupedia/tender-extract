"""敏感信息脱敏。"""
from __future__ import annotations

import re

from .schema import CertificateRecord, ExtractionResult, PersonnelRecord


_ID_CARD = re.compile(
    r"[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx]"
)
_MOBILE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")


def mask_id_card(value: str) -> str:
    if not value or len(value) < 10:
        return value
    return value[:6] + "****" + value[-4:]


def mask_text(value: str) -> str:
    return _ID_CARD.sub(lambda m: mask_id_card(m.group(0)), value)


def redact_for_cloud_llm(value: str) -> str:
    """云端 LLM 出站前最小化敏感信息；本地模型可跳过此步骤。"""
    value = mask_text(value)
    value = _MOBILE.sub(lambda m: m.group(0)[:3] + "****" + m.group(0)[-4:], value)
    value = _EMAIL.sub("[REDACTED_EMAIL]", value)
    return value


def mask_result(result: ExtractionResult) -> ExtractionResult:
    for field in result.fields.values():
        if field.primary_value:
            field.primary_value = mask_text(field.primary_value)
        for span in field.values:
            span.value = mask_text(span.value)
            if span.ref:
                span.ref = mask_text(span.ref)
            if span.location and span.location.source_text:
                span.location.source_text = mask_text(span.location.source_text)
    masked_people: list[PersonnelRecord] = []
    for person in result.personnel:
        data = person.model_dump()
        if data.get("id_card"):
            data["id_card"] = mask_id_card(data["id_card"])
        loc = data.get("location")
        if isinstance(loc, dict) and loc.get("source_text"):
            loc["source_text"] = mask_text(loc["source_text"])
        masked_people.append(PersonnelRecord.model_validate(data))
    result.personnel = masked_people
    masked_certs: list[CertificateRecord] = []
    for cert in result.certificates:
        cdata = cert.model_dump()
        cloc = cdata.get("location")
        if isinstance(cloc, dict) and cloc.get("source_text"):
            cloc["source_text"] = mask_text(cloc["source_text"])
        masked_certs.append(CertificateRecord.model_validate(cdata))
    result.certificates = masked_certs
    return result
