"""
文档解析层：支持 PDF/DOCX/TXT/Markdown 输入，统一转换为 Markdown 中间格式

成熟方案核心思想：
1. 解析层：将任意格式文档转换为 Markdown + Pages 中间层
2. 保留标题层级、段落结构、表格信息
3. 为后续切块和模块路由提供统一输入
"""
import os
import re
import logging
from pathlib import Path
from typing import Optional, Dict, Any
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# 可选依赖
try:
    import pymupdf  # PyMuPDF (fitz)
    PYMUPDF_AVAILABLE = True
except ImportError:
    try:
        import fitz as pymupdf
        PYMUPDF_AVAILABLE = True
    except ImportError:
        PYMUPDF_AVAILABLE = False
        logger.info("pymupdf未安装，PDF解析将不可用。安装: pip install pymupdf")

try:
    from docx import Document as DocxDocument
    PYTHON_DOCX_AVAILABLE = True
except ImportError:
    PYTHON_DOCX_AVAILABLE = False
    logger.info("python-docx未安装，DOCX解析将不可用。安装: pip install python-docx")

try:
    from paddleocr import PaddleOCR
    PADDLEOCR_AVAILABLE = True
except ImportError:
    PADDLEOCR_AVAILABLE = False
    logger.info("paddleocr未安装，OCR功能将不可用。安装: pip install paddlepaddle paddleocr")


@dataclass
class ParsedDocument:
    """解析后的文档结构"""
    content: str  # Markdown格式的文本内容
    filename: str
    original_format: str  # pdf/docx/txt/md
    total_pages: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
    tables: list = field(default_factory=list)  # 提取的表格数据
    page_contents: list = field(default_factory=list)  # 按页的内容
    page_segments: list = field(default_factory=list)  # [(page_num, char_start, char_end), ...]
    pdf_page_geometry: Dict[int, Dict[str, Any]] = field(default_factory=dict)  # 单次解析缓存的页面文本坐标


class DocumentParser:
    """
    统一文档解析器

    支持格式：
    - PDF: 通过 PyMuPDF 解析，提取文本和表格
    - PDF (扫描件): 通过 PaddleOCR 识别文字
    - DOCX: 通过 python-docx 解析，保留标题层级
    - TXT/MD: 直接读取

    智能检测策略：
    - 逐页判断是文字页还是扫描页
    - 文字页用 PyMuPDF 直接提取（快）
    - 扫描页/图片页用 PaddleOCR 识别（准）
    """

    SUPPORTED_EXTENSIONS = {'.pdf', '.docx', '.txt', '.md', '.markdown'}

    # 扫描页判定阈值：每页文字少于此字符数视为扫描页
    SCANNED_PAGE_THRESHOLD = 50

    def __init__(self, use_ocr: bool = True):
        """
        Args:
            use_ocr: 是否启用 OCR（对扫描页自动调用 PaddleOCR）
        """
        self.use_ocr = use_ocr and PADDLEOCR_AVAILABLE
        self._ocr_engine = None
        self._check_dependencies()

    def _check_dependencies(self):
        """检查可用的解析依赖"""
        self.available_formats = {'.txt', '.md', '.markdown'}
        if PYMUPDF_AVAILABLE:
            self.available_formats.add('.pdf')
        if PYTHON_DOCX_AVAILABLE:
            self.available_formats.add('.docx')

    def _get_ocr_engine(self):
        """懒加载 OCR 引擎（首次使用时初始化，避免无需时的开销）"""
        if self._ocr_engine is None and self.use_ocr:
            logger.info("初始化 PaddleOCR 引擎...")
            self._ocr_engine = PaddleOCR(
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
            )
        return self._ocr_engine

    def _is_scanned_page(self, page) -> bool:
        """判断一页是否为扫描页（无可提取文字或文字过少）"""
        text = page.get_text("text").strip()
        # 文字少于阈值 → 视为扫描页
        if len(text) < self.SCANNED_PAGE_THRESHOLD:
            return True
        # 如果页面有图片且文字很少，也可能是扫描件
        images = page.get_images(full=True)
        if images and len(text) < self.SCANNED_PAGE_THRESHOLD * 3:
            # 检查图片面积占比
            page_area = page.rect.width * page.rect.height
            for img in images:
                xref = img[0]
                try:
                    img_rect = page.get_image_bbox(xref)
                    img_area = img_rect.width * img_rect.height
                    if img_area > page_area * 0.5:  # 图片占页面50%以上
                        return True
                except Exception:
                    pass
        return False

    def _ocr_page(self, page) -> str:
        """对单页进行 OCR 识别"""
        ocr = self._get_ocr_engine()
        if ocr is None:
            return ""

        # 将页面渲染为图片
        pix = page.get_pixmap(dpi=200)
        img_bytes = pix.tobytes("png")

        # 保存临时文件供 PaddleOCR 处理
        import tempfile
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
            tmp.write(img_bytes)
            tmp_path = tmp.name

        try:
            result = ocr.predict(tmp_path)
            lines = []
            for res in result:
                if hasattr(res, 'rec_texts'):
                    lines.extend(res.rec_texts)
                elif isinstance(res, dict) and 'rec_texts' in res:
                    lines.extend(res['rec_texts'])
                else:
                    # 兼容不同版本的输出格式
                    try:
                        for item in res:
                            if hasattr(item, 'rec_texts'):
                                lines.extend(item.rec_texts)
                            elif isinstance(item, dict) and 'text' in item:
                                lines.append(item['text'])
                    except (TypeError, AttributeError):
                        pass
            return "\n".join(lines)
        except Exception as e:
            logger.warning(f"OCR 识别失败: {e}")
            return ""
        finally:
            os.unlink(tmp_path)

    def can_parse(self, file_path: str) -> bool:
        """检查是否能解析指定文件"""
        ext = Path(file_path).suffix.lower()
        return ext in self.available_formats

    def parse(self, file_path: str) -> ParsedDocument:
        """
        解析文档，统一输出 Markdown 格式

        Args:
            file_path: 文件路径

        Returns:
            ParsedDocument 包含 Markdown 内容和元数据
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")

        ext = path.suffix.lower()
        if ext not in self.available_formats:
            raise ValueError(
                f"不支持的文件格式: {ext}。"
                f"可用格式: {self.available_formats}。"
                f"安装 pymupdf 支持 PDF，python-docx 支持 DOCX。"
            )

        logger.info(f"解析文档: {path.name} (格式: {ext})")

        if ext == '.pdf':
            return self._parse_pdf(file_path)
        elif ext == '.docx':
            return self._parse_docx(file_path)
        elif ext == '.doc':
            raise ValueError("不支持旧版 Word .doc，请另存为 .docx 后再抽取。")
        elif ext in ('.md', '.markdown'):
            return self._parse_markdown(file_path)
        else:
            return self._parse_text(file_path)

    def _parse_pdf(self, file_path: str) -> ParsedDocument:
        """
        解析 PDF 文件

        智能策略：
        - 逐页判断是文字页还是扫描页
        - 文字页：PyMuPDF 直接提取（快速）
        - 扫描页：PaddleOCR 识别文字（准确）
        - 同时提取表格结构
        """
        doc = pymupdf.open(file_path)
        pages_content = []
        all_tables = []
        page_markdown_chunks: list[tuple[int, str]] = []
        pdf_page_geometry: Dict[int, Dict[str, Any]] = {}
        ocr_pages = 0

        try:
            for page_num, page in enumerate(doc):
                pno = page_num + 1
                page_width = round(float(page.rect.width), 3)
                page_height = round(float(page.rect.height), 3)
                is_scanned = self._is_scanned_page(page)

                if is_scanned and self.use_ocr:
                    # 扫描页 → OCR 识别
                    ocr_pages += 1
                    logger.info(f"  第{pno}页: 扫描页，使用 OCR 识别")
                    ocr_text = self._ocr_page(page)
                    pages_content.append(ocr_text)
                    cleaned_page = self._clean_pdf_content(f"<!-- OCR page {pno} -->\n{ocr_text}")
                    if cleaned_page:
                        page_markdown_chunks.append((pno, cleaned_page))
                    pdf_page_geometry[pno] = {
                        "width": page_width,
                        "height": page_height,
                        "lines": [],
                    }
                else:
                    # 文字页 → PyMuPDF 单次提取文本、表格与坐标几何索引
                    page_text = page.get_text("text")
                    pages_content.append(page_text)

                    page_parts: list[str] = []
                    tables = page.find_tables()
                    table_bboxes = []
                    for table in tables:
                        table_data = table.extract()
                        bbox = getattr(table, "bbox", None)
                        if bbox:
                            table_bboxes.append(bbox)
                        if table_data:
                            all_tables.append({
                                'page': pno,
                                'data': table_data
                            })
                            table_md = self._table_to_markdown(table_data)
                            if table_md:
                                page_parts.append(table_md)

                    blocks = page.get_text("dict")["blocks"]
                    pdf_page_geometry[pno] = {
                        "width": page_width,
                        "height": page_height,
                        "lines": self._extract_page_geometry_lines(blocks),
                    }
                    page_markdown = self._blocks_to_markdown(
                        blocks, pno, skip_bboxes=table_bboxes
                    )
                    if page_markdown:
                        page_parts.append(page_markdown)

                    cleaned_page = self._clean_pdf_content("\n\n".join(page_parts))
                    if cleaned_page:
                        page_markdown_chunks.append((pno, cleaned_page))
        finally:
            doc.close()

        page_segments: list[tuple[int, int, int]] = []
        joined_parts: list[str] = []
        cursor = 0
        for pno, chunk_text in page_markdown_chunks:
            if joined_parts:
                cursor += 2  # "\n\n" separator
            start = cursor
            end = start + len(chunk_text)
            page_segments.append((pno, start, end))
            joined_parts.append(chunk_text)
            cursor = end

        content = "\n\n".join(joined_parts)

        metadata = {
            'page_count': len(pages_content),
            'ocr_pages': ocr_pages,
            'text_pages': len(pages_content) - ocr_pages,
        }
        if ocr_pages > 0:
            logger.info(f"  OCR 统计: {ocr_pages} 页扫描件已识别")

        return ParsedDocument(
            content=content,
            filename=Path(file_path).name,
            original_format='pdf',
            total_pages=len(pages_content),
            metadata=metadata,
            tables=all_tables,
            page_contents=pages_content,
            page_segments=page_segments,
            pdf_page_geometry=pdf_page_geometry,
        )

    @staticmethod
    def _extract_page_geometry_lines(blocks: list) -> list[dict[str, Any]]:
        """从 PyMuPDF blocks 中收集行/span 文本与坐标，供证据定位阶段零 I/O 查询 bbox。"""
        geometry_lines: list[dict[str, Any]] = []
        for block in blocks:
            if block.get("type") != 0:
                continue
            for line_data in block.get("lines", []):
                raw_spans = []
                raw_parts: list[str] = []
                compact_parts: list[str] = []
                compact_map: list[tuple[int, int, int]] = []  # (span_idx, char_idx_in_span, compact_idx)
                compact_cursor = 0

                for span in line_data.get("spans", []):
                    raw_text = span.get("text", "")
                    bbox = span.get("bbox")
                    if not raw_text or not bbox or len(bbox) != 4:
                        continue
                    span_idx = len(raw_spans)
                    sx0, sy0, sx1, sy1 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
                    raw_spans.append((raw_text, sx0, sy0, sx1, sy1))
                    raw_parts.append(raw_text)
                    for char_i, ch in enumerate(raw_text):
                        if not ch.isspace():
                            compact_parts.append(ch)
                            compact_map.append((span_idx, char_i, compact_cursor))
                            compact_cursor += 1

                if not raw_spans:
                    continue
                line_text = "".join(raw_parts)
                compact_text = "".join(compact_parts)
                if not compact_text:
                    continue
                lb = line_data.get("bbox")
                if lb and len(lb) == 4:
                    line_bbox = (float(lb[0]), float(lb[1]), float(lb[2]), float(lb[3]))
                else:
                    line_bbox = (
                        min(s[1] for s in raw_spans),
                        min(s[2] for s in raw_spans),
                        max(s[3] for s in raw_spans),
                        max(s[4] for s in raw_spans),
                    )
                geometry_lines.append({
                    "text": line_text,
                    "compact": compact_text,
                    "bbox": line_bbox,
                    "spans": raw_spans,
                    "compact_map": compact_map,
                })
        return geometry_lines

    def _blocks_to_markdown(self, blocks: list, page_num: int, skip_bboxes: list | None = None) -> str:
        """将 PDF 文本块转换为 Markdown。与表格 bbox 重叠的块跳过，避免重复抽取。"""
        lines = []
        skip_bboxes = skip_bboxes or []

        for block in blocks:
            if block["type"] != 0:
                continue
            if skip_bboxes and _bbox_overlaps(block.get("bbox"), skip_bboxes):
                continue

            for line_data in block.get("lines", []):
                line_text = ""
                max_size = 0
                is_bold = False

                for span in line_data.get("spans", []):
                    text = span.get("text", "").strip()
                    if not text:
                        continue
                    line_text += text
                    size = span.get("size", 12)
                    max_size = max(max_size, size)
                    if "bold" in span.get("font", "").lower() or \
                       span.get("flags", 0) & 2**4:
                        is_bold = True

                if not line_text.strip():
                    continue

                # 基于字体大小推断标题级别
                if max_size >= 18 and is_bold:
                    lines.append(f"# {line_text}")
                elif max_size >= 15 and is_bold:
                    lines.append(f"## {line_text}")
                elif max_size >= 13 and is_bold:
                    lines.append(f"### {line_text}")
                elif is_bold and len(line_text) < 50:
                    lines.append(f"#### {line_text}")
                else:
                    lines.append(line_text)

                prev_size = max_size

        return "\n".join(lines)

    def _table_to_markdown(self, table_data: list) -> str:
        """将表格数据转换为 Markdown 表格"""
        if not table_data or len(table_data) < 1:
            return ""

        lines = []
        # 表头
        header = table_data[0]
        header_cells = [str(cell or '').strip() for cell in header]
        lines.append("| " + " | ".join(header_cells) + " |")
        lines.append("| " + " | ".join(["---"] * len(header_cells)) + " |")

        # 数据行
        for row in table_data[1:]:
            cells = [str(cell or '').strip() for cell in row]
            # 补齐列数
            while len(cells) < len(header_cells):
                cells.append('')
            lines.append("| " + " | ".join(cells[:len(header_cells)]) + " |")

        return "\n".join(lines)

    def _clean_pdf_content(self, content: str) -> str:
        """清理 PDF 提取的内容"""
        # 移除过多连续空行
        content = re.sub(r'\n{4,}', '\n\n\n', content)
        # 移除页眉页脚常见模式
        content = re.sub(r'第\s*\d+\s*页\s*共\s*\d+\s*页', '', content)
        content = re.sub(r'Page\s+\d+\s+of\s+\d+', '', content, flags=re.IGNORECASE)
        # 合并被分页断开的段落
        content = re.sub(r'([^\n])\n([^\n#|])', r'\1\n\2', content)
        return content.strip()

    def _parse_docx(self, file_path: str) -> ParsedDocument:
        """
        解析 DOCX 文件

        保留标题层级、段落、表格结构
        """
        doc = DocxDocument(file_path)
        markdown_parts = []
        all_tables = []

        para_by_element = {p._element: p for p in doc.paragraphs}
        table_by_element = {t._element: t for t in doc.tables}

        for element in doc.element.body:
            tag = element.tag.split('}')[-1] if '}' in element.tag else element.tag

            if tag == 'p':
                para = para_by_element.get(element)
                if para:
                    md_line = self._paragraph_to_markdown(para)
                    if md_line:
                        markdown_parts.append(md_line)

            elif tag == 'tbl':
                table = table_by_element.get(element)
                if table:
                    table_md, table_data = self._docx_table_to_markdown(table)
                    if table_md:
                        markdown_parts.append(table_md)
                        all_tables.append({'data': table_data})

        content = "\n\n".join(markdown_parts)

        return ParsedDocument(
            content=content,
            filename=Path(file_path).name,
            original_format='docx',
            total_pages=0,
            metadata={},
            tables=all_tables
        )

    def _paragraph_to_markdown(self, para) -> Optional[str]:
        """将 DOCX 段落转换为 Markdown"""
        text = para.text.strip()
        if not text:
            return None

        style_name = (para.style.name or '').lower() if para.style else ''

        # 标题检测
        if 'heading 1' in style_name or style_name == '标题 1':
            return f"# {text}"
        elif 'heading 2' in style_name or style_name == '标题 2':
            return f"## {text}"
        elif 'heading 3' in style_name or style_name == '标题 3':
            return f"### {text}"
        elif 'heading 4' in style_name or style_name == '标题 4':
            return f"#### {text}"
        elif 'heading' in style_name or '标题' in style_name:
            # 尝试提取标题级别
            level_match = re.search(r'(\d)', style_name)
            if level_match:
                level = min(int(level_match.group(1)), 6)
                return f"{'#' * level} {text}"
            return f"### {text}"

        # 列表检测
        if style_name.startswith('list') or '列表' in style_name:
            return f"- {text}"

        return text

    def _docx_table_to_markdown(self, table) -> tuple:
        """将 DOCX 表格转换为 Markdown"""
        rows_data = []
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            rows_data.append(cells)

        if not rows_data:
            return None, []

        md = self._table_to_markdown(rows_data)
        return md, rows_data

    def _parse_markdown(self, file_path: str) -> ParsedDocument:
        """解析 Markdown 文件（直接读取）"""
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        return ParsedDocument(
            content=content,
            filename=Path(file_path).name,
            original_format='md',
            total_pages=1,
            metadata={}
        )

    def _parse_text(self, file_path: str) -> ParsedDocument:
        """解析纯文本文件"""
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        return ParsedDocument(
            content=content,
            filename=Path(file_path).name,
            original_format='txt',
            total_pages=1,
            metadata={}
        )

    @staticmethod
    def get_supported_extensions() -> set:
        """获取当前环境支持的文件扩展名"""
        extensions = {'.txt', '.md', '.markdown'}
        if PYMUPDF_AVAILABLE:
            extensions.add('.pdf')
        if PYTHON_DOCX_AVAILABLE:
            extensions.add('.docx')
        return extensions


def _bbox_overlaps(bbox, others) -> bool:
    if not bbox:
        return False
    x0, y0, x1, y1 = bbox
    for ox0, oy0, ox1, oy1 in others:
        if x0 < ox1 and x1 > ox0 and y0 < oy1 and y1 > oy0:
            return True
    return False
