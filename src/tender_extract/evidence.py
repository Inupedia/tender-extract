"""Structured source provenance for extracted tender fields, personnel, and certificates."""
from __future__ import annotations

from bisect import bisect_right
import re
from pathlib import Path
from typing import Any, Optional

from .document_parser import ParsedDocument
from .schema import (
    BoundingBox,
    CertificateRecord,
    EvidenceLocation,
    EvidenceSpan,
    ExtractedField,
    PersonnelRecord,
)

try:
    import pymupdf

    PYMUPDF_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    try:
        import fitz as pymupdf

        PYMUPDF_AVAILABLE = True
    except ImportError:  # pragma: no cover - optional dependency
        pymupdf = None
        PYMUPDF_AVAILABLE = False


_HEADING_RE = re.compile(r"(?m)^(#{1,6})\s+(.+?)\s*$")


class EvidenceLocator:
    """Attach document/page/section/bbox provenance to EvidenceSpan and record objects.

    Character offsets, line numbers and Markdown section paths are available for all
    parsed formats. Physical pages and bounding boxes are emitted for PDFs using the
    single-pass geometry captured during parsing (falling back to PyMuPDF only when
    precomputed geometry is absent). Unknown geometry stays null rather than guessed.
    """

    def __init__(
        self,
        parsed: ParsedDocument,
        file_path: str | Path,
        document_id: str,
    ) -> None:
        self.parsed = parsed
        self.file_path = Path(file_path)
        self.document_id = document_id
        self.content = parsed.content
        self._headings = _build_heading_index(self.content)
        self._line_starts = _build_line_index(self.content)
        self._page_keys = [_search_key(text) for text in parsed.page_contents]
        self._segments: list[tuple[int, int, int]] = sorted(
            (int(p), int(s), int(e)) for p, s, e in (parsed.page_segments or [])
        )
        self._segment_starts = [s for _, s, _ in self._segments]
        self._geometry: dict[int, dict[str, Any]] = parsed.pdf_page_geometry or {}

    def _open_fallback_pdf(self):
        if (
            self.parsed.original_format == "pdf"
            and not self._geometry
            and PYMUPDF_AVAILABLE
            and self.file_path.exists()
        ):
            try:
                return pymupdf.open(str(self.file_path))
            except Exception:
                return None
        return None

    def enrich_fields(self, fields: dict[str, ExtractedField]) -> None:
        pdf = self._open_fallback_pdf()
        try:
            for field in fields.values():
                for span in field.values:
                    self._enrich_span(span, pdf)
        finally:
            if pdf is not None:
                pdf.close()

    def locate_anchor(
        self,
        value: str,
        *,
        start: int = -1,
        end: int = -1,
        ref: Optional[str] = None,
        pdf=None,
    ) -> EvidenceLocation:
        probe = EvidenceSpan(
            value=value,
            start=start,
            end=end,
            confidence=1.0,
            source="record",
            ref=ref,
        )
        own_pdf = pdf is None and self._open_fallback_pdf() or None
        try:
            self._enrich_span(probe, pdf or own_pdf)
        finally:
            if own_pdf is not None:
                own_pdf.close()
        assert probe.location is not None
        return probe.location

    def enrich_records(
        self,
        personnel_records: list[PersonnelRecord],
        certificate_records: list[CertificateRecord],
        *,
        raw_personnel: list[Any] | None = None,
        raw_certificates: list[Any] | None = None,
    ) -> None:
        if not personnel_records and not certificate_records:
            return
        pdf = self._open_fallback_pdf()
        try:
            for idx, record in enumerate(personnel_records):
                raw = raw_personnel[idx] if raw_personnel and idx < len(raw_personnel) else None
                anchor = record.name if record.name and record.name != "未知" else record.id_card
                if not anchor:
                    continue
                start = getattr(raw, "source_start", -1) if raw is not None else -1
                end = getattr(raw, "source_end", -1) if raw is not None else -1
                ref = getattr(raw, "source_text", None) if raw is not None else None
                record.location = self.locate_anchor(
                    anchor, start=start, end=end, ref=ref or None, pdf=pdf
                )

            for idx, cert in enumerate(certificate_records):
                raw = raw_certificates[idx] if raw_certificates and idx < len(raw_certificates) else None
                if not cert.cert_number:
                    continue
                start = getattr(raw, "source_start", -1) if raw is not None else -1
                end = getattr(raw, "source_end", -1) if raw is not None else -1
                ref = getattr(raw, "source_text", None) if raw is not None else None
                cert.location = self.locate_anchor(
                    cert.cert_number, start=start, end=end, ref=ref or None, pdf=pdf
                )
        finally:
            if pdf is not None:
                pdf.close()

    def _enrich_span(self, span: EvidenceSpan, pdf) -> None:
        start, end = _recover_offsets(span, self.content)
        if start >= 0 and end > start:
            span.start = start
            span.end = end
            source_text = self.content[start:end].strip() or None
            line_start = _line_at(self._line_starts, start)
            line_end = _line_at(self._line_starts, max(start, end - 1))
            section_path = _section_at(self._headings, start)
        else:
            source_text = None
            line_start = None
            line_end = None
            section_path = []

        page = None
        bbox = None
        if self.parsed.original_format == "pdf":
            page = self._page_from_offset(start) or self._find_pdf_page(span, source_text)
            if page is not None:
                if page in self._geometry:
                    bbox = _find_geometry_bbox(self._geometry[page], span, source_text)
                elif pdf is not None and 1 <= page <= len(pdf):
                    bbox = _find_pdf_bbox(pdf[page - 1], span, source_text)

        span.location = EvidenceLocation(
            document_id=self.document_id,
            page=page,
            section_path=section_path,
            line_start=line_start,
            line_end=line_end,
            bbox=bbox,
            source_text=source_text,
            source_start=start,
            source_end=end,
        )

    def _page_from_offset(self, offset: int) -> Optional[int]:
        if offset < 0 or not self._segments:
            return None
        idx = bisect_right(self._segment_starts, offset) - 1
        if idx < 0:
            return None
        page_num, seg_start, seg_end = self._segments[idx]
        if seg_start <= offset <= seg_end:
            return page_num
        return None

    def _find_pdf_page(self, span: EvidenceSpan, source_text: Optional[str]) -> Optional[int]:
        if not self._page_keys:
            return None
        candidates: list[str] = []
        for raw in (source_text, span.ref, span.value, span.normalized_value):
            key = _search_key(raw or "")
            if len(key) >= 3 and key not in candidates:
                candidates.append(key)
        candidates.sort(key=len, reverse=True)
        for candidate in candidates:
            for index, page_key in enumerate(self._page_keys, start=1):
                if candidate in page_key:
                    return index
        return None


def _recover_offsets(span: EvidenceSpan, content: str) -> tuple[int, int]:
    # Regex spans historically covered the whole match (label + value). When the
    # cleaned extracted value occurs inside that window, narrow provenance to the
    # actual value so highlighting does not swallow neighboring fields.
    if 0 <= span.start < span.end <= len(content):
        window = content[span.start:span.end]
        for candidate in (span.value, span.normalized_value):
            value = (candidate or "").strip()
            if not value:
                continue
            local = window.find(value)
            if local != -1:
                start = span.start + local
                return start, start + len(value)
            # Tolerate whitespace differences introduced by cleaners (e.g. date/amount spacing)
            tokens = [re.escape(ch) for ch in value if not ch.isspace()]
            if len(tokens) >= 2:
                flex_match = re.search(r"\s*".join(tokens), window)
                if flex_match:
                    return span.start + flex_match.start(), span.start + flex_match.end()
        return span.start, span.end

    for candidate in (span.value, span.normalized_value):
        value = (candidate or "").strip()
        if not value:
            continue
        start = content.find(value)
        if start != -1:
            return start, start + len(value)

    ref = (span.ref or "").strip()
    if ref:
        ref_start = content.find(ref)
        if ref_start != -1:
            for candidate in (span.value, span.normalized_value):
                value = (candidate or "").strip()
                local = ref.find(value) if value else -1
                if local != -1:
                    start = ref_start + local
                    return start, start + len(value)
            return ref_start, ref_start + len(ref)
    return -1, -1


def _build_line_index(content: str) -> list[int]:
    starts = [0]
    pos = content.find("\n")
    while pos != -1:
        starts.append(pos + 1)
        pos = content.find("\n", pos + 1)
    return starts


def _line_at(line_starts: list[int], offset: int) -> int:
    return bisect_right(line_starts, offset)


def _build_heading_index(content: str) -> list[tuple[int, list[str]]]:
    headings: list[tuple[int, list[str]]] = []
    path: list[str] = []
    for match in _HEADING_RE.finditer(content):
        level = len(match.group(1))
        title = match.group(2).strip()
        path = path[: max(level - 1, 0)]
        while len(path) < level - 1:
            path.append("")
        path.append(title)
        headings.append((match.start(), [item for item in path if item]))
    return headings


def _section_at(headings: list[tuple[int, list[str]]], offset: int) -> list[str]:
    current: list[str] = []
    for position, path in headings:
        if position > offset:
            break
        current = path
    return list(current)


def _search_key(text: str) -> str:
    text = re.sub(r"[\s|`*_#>]+", "", text)
    return text.strip().casefold()


def _interpolate_span_slice(
    span_tuple: tuple[str, float, float, float, float],
    char_start: int,
    char_end: int,
) -> tuple[float, float, float, float]:
    s_text, sx0, sy0, sx1, sy1 = span_tuple
    n = max(len(s_text), 1)
    width = sx1 - sx0
    height = sy1 - sy0
    # Horizontal text: interpolate x range proportionally across characters
    if width >= height * 0.8:
        rx0 = sx0 + width * (max(0, char_start) / n)
        rx1 = sx0 + width * (min(n, char_end) / n)
        if rx1 <= rx0:
            rx0, rx1 = sx0, sx1
        return rx0, sy0, rx1, sy1
    return sx0, sy0, sx1, sy1


def _union_rects(rects: list[tuple[float, float, float, float]]) -> Optional[tuple[float, float, float, float]]:
    if not rects:
        return None
    x0 = min(r[0] for r in rects)
    y0 = min(r[1] for r in rects)
    x1 = max(r[2] for r in rects)
    y1 = max(r[3] for r in rects)
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def _find_geometry_bbox(
    page_geo: dict[str, Any],
    span: EvidenceSpan,
    source_text: Optional[str],
) -> Optional[BoundingBox]:
    lines = page_geo.get("lines") or []
    if not lines:
        return None
    page_width = float(page_geo.get("width") or 0.0)
    page_height = float(page_geo.get("height") or 0.0)
    if page_width <= 0 or page_height <= 0:
        return None

    candidates: list[str] = []
    for raw in (span.value, source_text, span.normalized_value):
        value = (raw or "").strip()
        if not value or len(value) > 200 or value in candidates:
            continue
        candidates.append(value)

    # 1) Exact match within a single visual line
    for candidate in candidates:
        if "\n" in candidate:
            continue
        for line in lines:
            line_text: str = line["text"]
            idx = line_text.find(candidate)
            if idx == -1:
                continue
            target_end = idx + len(candidate)
            sub_rects: list[tuple[float, float, float, float]] = []
            cursor = 0
            for sp in line["spans"]:
                sp_len = len(sp[0])
                sp_start, sp_end = cursor, cursor + sp_len
                cursor = sp_end
                ov_start = max(idx, sp_start)
                ov_end = min(target_end, sp_end)
                if ov_start < ov_end:
                    sub_rects.append(_interpolate_span_slice(sp, ov_start - sp_start, ov_end - sp_start))
            merged = _union_rects(sub_rects) or line["bbox"]
            if merged and merged[2] > merged[0] and merged[3] > merged[1]:
                return BoundingBox(
                    x0=round(merged[0], 3),
                    y0=round(merged[1], 3),
                    x1=round(merged[2], 3),
                    y1=round(merged[3], 3),
                    page_width=round(page_width, 3),
                    page_height=round(page_height, 3),
                )

    # 2) Whitespace-insensitive match (handles PDF intra-token spacing and wrapped values)
    for candidate in candidates:
        compact_cand = "".join(ch for ch in candidate if not ch.isspace())
        if len(compact_cand) < 2:
            continue
        for line in lines:
            compact_line: str = line["compact"]
            c_idx = compact_line.find(compact_cand)
            if c_idx == -1:
                continue
            cmap = line["compact_map"]
            c_end = c_idx + len(compact_cand)
            per_span_bounds: dict[int, tuple[int, int]] = {}
            for span_idx, char_in_span, _ in cmap[c_idx:c_end]:
                if span_idx not in per_span_bounds:
                    per_span_bounds[span_idx] = (char_in_span, char_in_span + 1)
                else:
                    prev_s, prev_e = per_span_bounds[span_idx]
                    per_span_bounds[span_idx] = (min(prev_s, char_in_span), max(prev_e, char_in_span + 1))
            sub_rects = [
                _interpolate_span_slice(line["spans"][s_idx], c_s, c_e)
                for s_idx, (c_s, c_e) in per_span_bounds.items()
            ]
            merged = _union_rects(sub_rects) or line["bbox"]
            if merged and merged[2] > merged[0] and merged[3] > merged[1]:
                return BoundingBox(
                    x0=round(merged[0], 3),
                    y0=round(merged[1], 3),
                    x1=round(merged[2], 3),
                    y1=round(merged[3], 3),
                    page_width=round(page_width, 3),
                    page_height=round(page_height, 3),
                )

        # 3) Multi-line wrapped value across consecutive lines on the same page
        if len(lines) >= 2 and len(compact_cand) >= 6:
            for i in range(len(lines) - 1):
                joined = lines[i]["compact"] + lines[i + 1]["compact"]
                if compact_cand in joined:
                    merged = _union_rects([lines[i]["bbox"], lines[i + 1]["bbox"]])
                    if merged:
                        return BoundingBox(
                            x0=round(merged[0], 3),
                            y0=round(merged[1], 3),
                            x1=round(merged[2], 3),
                            y1=round(merged[3], 3),
                            page_width=round(page_width, 3),
                            page_height=round(page_height, 3),
                        )

    return None


def _find_pdf_bbox(page, span: EvidenceSpan, source_text: Optional[str]) -> Optional[BoundingBox]:
    candidates: list[str] = []
    for raw in (span.value, source_text, span.normalized_value):
        value = (raw or "").strip()
        if not value or "\n" in value or len(value) > 160 or value in candidates:
            continue
        candidates.append(value)

    for candidate in candidates:
        try:
            rects = page.search_for(candidate)
        except Exception:
            rects = []
        if not rects:
            continue
        rect = rects[0]
        return BoundingBox(
            x0=round(float(rect.x0), 3),
            y0=round(float(rect.y0), 3),
            x1=round(float(rect.x1), 3),
            y1=round(float(rect.y1), 3),
            page_width=round(float(page.rect.width), 3),
            page_height=round(float(page.rect.height), 3),
        )
    return None
