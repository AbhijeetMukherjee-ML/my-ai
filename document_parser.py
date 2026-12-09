"""
Document Parser Module
Extracts text, structural sections, and metadata from PDF, PPTX, DOCX, TXT, and Markdown files.
Supports both `pypdf` (pure Python) and `pymupdf` (fitz).
"""

import io
import logging
import os
from typing import Any, Dict, List, Optional

logging.getLogger("pypdf").setLevel(logging.ERROR)

class DocumentChunk:
    def __init__(self, text: str, metadata: Dict[str, Any]):
        self.text = text.strip()
        self.metadata = metadata

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "metadata": self.metadata
        }

    def __repr__(self):
        source = self.metadata.get("source", "unknown")
        loc = self.metadata.get("location", "")
        return f"<DocumentChunk source='{source}' loc='{loc}' len={len(self.text)}>"


def split_text_into_chunks(text: str, chunk_size: int = 800, chunk_overlap: int = 150) -> List[str]:
    """Splits a long block of text into overlapping chunks respecting sentence/paragraph boundaries."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    paragraphs = text.split("\n\n")
    current_chunk = []
    current_length = 0

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        
        if len(para) > chunk_size:
            words = para.split(" ")
            sub_chunk = []
            sub_len = 0
            for word in words:
                if sub_len + len(word) + 1 > chunk_size and sub_chunk:
                    chunk_str = " ".join(sub_chunk)
                    chunks.append(chunk_str)
                    overlap_words = sub_chunk[-max(1, int(len(sub_chunk) * 0.2)):]
                    sub_chunk = list(overlap_words)
                    sub_len = sum(len(w) + 1 for w in sub_chunk)
                sub_chunk.append(word)
                sub_len += len(word) + 1
            if sub_chunk:
                chunks.append(" ".join(sub_chunk))
            continue

        if current_length + len(para) + 2 > chunk_size and current_chunk:
            chunk_str = "\n\n".join(current_chunk)
            chunks.append(chunk_str)
            if len(current_chunk[-1]) < chunk_overlap:
                current_chunk = [current_chunk[-1], para]
                current_length = sum(len(p) + 2 for p in current_chunk)
            else:
                current_chunk = [para]
                current_length = len(para)
        else:
            current_chunk.append(para)
            current_length += len(para) + 2

    if current_chunk:
        chunks.append("\n\n".join(current_chunk))

    return chunks


def parse_pdf(file_source: Any, filename: str) -> List[DocumentChunk]:
    """Extracts text per page from PDF using pypdf or PyMuPDF (fitz)."""
    # 1. Try pypdf (pure Python)
    try:
        from pypdf import PdfReader
        if isinstance(file_source, str):
            reader = PdfReader(file_source)
        elif isinstance(file_source, bytes):
            reader = PdfReader(io.BytesIO(file_source))
        elif hasattr(file_source, "read"):
            data = file_source.read()
            # If Streamlit UploadedFile, reset pointer
            if hasattr(file_source, "seek"):
                file_source.seek(0)
            reader = PdfReader(io.BytesIO(data))
        else:
            reader = PdfReader(file_source)

        chunks = []
        total_pages = len(reader.pages)
        for page_num, page in enumerate(reader.pages):
            text = (page.extract_text() or "").strip()
            if not text:
                continue

            page_chunks = split_text_into_chunks(text, chunk_size=800, chunk_overlap=150)
            for idx, chunk_text in enumerate(page_chunks):
                metadata = {
                    "source": filename,
                    "file_type": "pdf",
                    "page": page_num + 1,
                    "total_pages": total_pages,
                    "location": f"Page {page_num + 1} of {total_pages}",
                    "chunk_index": idx
                }
                chunks.append(DocumentChunk(chunk_text, metadata))
        return chunks
    except ImportError:
        pass

    # 2. Try fitz (PyMuPDF)
    try:
        import fitz
        if isinstance(file_source, (str, bytes, io.BytesIO)):
            if isinstance(file_source, str):
                doc = fitz.open(file_source)
            elif isinstance(file_source, bytes):
                doc = fitz.open(stream=file_source, filetype="pdf")
            else:
                doc = fitz.open(stream=file_source.read(), filetype="pdf")
        else:
            data = file_source.read() if hasattr(file_source, "read") else file_source
            doc = fitz.open(stream=data, filetype="pdf")

        chunks = []
        total_pages = len(doc)
        for page_num in range(total_pages):
            page = doc[page_num]
            text = page.get_text("text").strip()
            if not text:
                continue

            page_chunks = split_text_into_chunks(text, chunk_size=800, chunk_overlap=150)
            for idx, chunk_text in enumerate(page_chunks):
                metadata = {
                    "source": filename,
                    "file_type": "pdf",
                    "page": page_num + 1,
                    "total_pages": total_pages,
                    "location": f"Page {page_num + 1} of {total_pages}",
                    "chunk_index": idx
                }
                chunks.append(DocumentChunk(chunk_text, metadata))

        doc.close()
        return chunks
    except ImportError:
        raise ImportError("No PDF parser installed. Please install pypdf (`uv add pypdf`) or pymupdf.")


def parse_pptx(file_source: Any, filename: str) -> List[DocumentChunk]:
    """
    Extracts text, slide titles, tables, and speaker notes from PowerPoint (.pptx).
    """
    from pptx import Presentation

    if isinstance(file_source, (str, bytes)):
        if isinstance(file_source, str):
            prs = Presentation(file_source)
        else:
            prs = Presentation(io.BytesIO(file_source))
    elif hasattr(file_source, "read"):
        data = file_source.read()
        if hasattr(file_source, "seek"):
            file_source.seek(0)
        prs = Presentation(io.BytesIO(data))
    else:
        prs = Presentation(file_source)

    chunks = []
    total_slides = len(prs.slides)

    for slide_idx, slide in enumerate(prs.slides):
        slide_num = slide_idx + 1
        slide_title = ""
        slide_texts = []
        table_texts = []
        notes_text = ""

        # Extract title if present
        if slide.shapes.title and slide.shapes.title.text:
            slide_title = slide.shapes.title.text.strip()

        # Iterate shapes
        for shape in slide.shapes:
            if shape == slide.shapes.title:
                continue
            
            # Text frames (bullet points, text boxes)
            if shape.has_text_frame:
                for paragraph in shape.text_frame.paragraphs:
                    line = paragraph.text.strip()
                    if line:
                        slide_texts.append(line)

            # Tables
            if shape.has_table:
                table = shape.table
                table_rows = []
                for row in table.rows:
                    row_cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                    if any(row_cells):
                        table_rows.append(" | ".join(row_cells))
                if table_rows:
                    table_texts.append("[Table Content]:\n" + "\n".join(table_rows))

        # Speaker notes
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            nt = slide.notes_slide.notes_text_frame.text.strip()
            if nt:
                notes_text = f"[Speaker Notes]: {nt}"

        # Combine slide contents
        full_slide_content = []
        if slide_title:
            full_slide_content.append(f"Slide Title: {slide_title}")
        if slide_texts:
            full_slide_content.extend(slide_texts)
        if table_texts:
            full_slide_content.extend(table_texts)
        if notes_text:
            full_slide_content.append(notes_text)

        slide_full_text = "\n".join(full_slide_content).strip()
        if not slide_full_text:
            continue

        slide_chunks = split_text_into_chunks(slide_full_text, chunk_size=800, chunk_overlap=150)
        for idx, chunk_text in enumerate(slide_chunks):
            metadata = {
                "source": filename,
                "file_type": "pptx",
                "slide": slide_num,
                "total_slides": total_slides,
                "slide_title": slide_title or f"Slide {slide_num}",
                "location": f"Slide {slide_num} of {total_slides} ({slide_title})" if slide_title else f"Slide {slide_num} of {total_slides}",
                "chunk_index": idx
            }
            chunks.append(DocumentChunk(chunk_text, metadata))

    return chunks


def parse_docx(file_source: Any, filename: str) -> List[DocumentChunk]:
    """
    Extracts text, headings, and tables from Word (.docx).
    """
    import docx

    if isinstance(file_source, (str, bytes)):
        if isinstance(file_source, str):
            doc = docx.Document(file_source)
        else:
            doc = docx.Document(io.BytesIO(file_source))
    elif hasattr(file_source, "read"):
        data = file_source.read()
        if hasattr(file_source, "seek"):
            file_source.seek(0)
        doc = docx.Document(io.BytesIO(data))
    else:
        doc = docx.Document(file_source)

    chunks = []
    current_section = "Introduction"
    content_blocks = []

    for p in doc.paragraphs:
        txt = p.text.strip()
        if not txt:
            continue
        if p.style.name.startswith("Heading"):
            if content_blocks:
                section_text = "\n".join(content_blocks)
                sec_chunks = split_text_into_chunks(section_text, chunk_size=800, chunk_overlap=150)
                for idx, c_text in enumerate(sec_chunks):
                    chunks.append(DocumentChunk(c_text, {
                        "source": filename,
                        "file_type": "docx",
                        "section": current_section,
                        "location": f"Section: {current_section}",
                        "chunk_index": idx
                    }))
                content_blocks = []
            current_section = txt
        else:
            content_blocks.append(txt)

    for table in doc.tables:
        t_rows = []
        for row in table.rows:
            cells = [c.text.strip().replace("\n", " ") for c in row.cells]
            if any(cells):
                t_rows.append(" | ".join(cells))
        if t_rows:
            content_blocks.append("[Table]:\n" + "\n".join(t_rows))

    if content_blocks:
        section_text = "\n".join(content_blocks)
        sec_chunks = split_text_into_chunks(section_text, chunk_size=800, chunk_overlap=150)
        for idx, c_text in enumerate(sec_chunks):
            chunks.append(DocumentChunk(c_text, {
                "source": filename,
                "file_type": "docx",
                "section": current_section,
                "location": f"Section: {current_section}",
                "chunk_index": idx
            }))

    return chunks


def parse_plaintext(file_source: Any, filename: str) -> List[DocumentChunk]:
    """Extracts text from TXT, MD, CSV, etc."""
    if isinstance(file_source, str):
        if os.path.exists(file_source):
            with open(file_source, "r", encoding="utf-8", errors="replace") as f:
                text = f.read()
        else:
            text = file_source
    elif isinstance(file_source, bytes):
        text = file_source.decode("utf-8", errors="replace")
    elif hasattr(file_source, "read"):
        raw = file_source.read()
        if hasattr(file_source, "seek"):
            file_source.seek(0)
        text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
    else:
        text = str(file_source)

    chunks = split_text_into_chunks(text, chunk_size=800, chunk_overlap=150)
    result = []
    for idx, c_text in enumerate(chunks):
        result.append(DocumentChunk(c_text, {
            "source": filename,
            "file_type": "txt",
            "location": f"Part {idx + 1}",
            "chunk_index": idx
        }))
    return result


def parse_file(
    file_source: Any,
    filename: str,
    file_path: Optional[str] = None
) -> List[DocumentChunk]:
    """Unified entrypoint to parse any supported document type and attach real disk path."""
    if file_path is None and isinstance(file_source, str) and os.path.exists(file_source):
        file_path = os.path.abspath(file_source)

    lower_name = filename.lower()

    if lower_name.endswith(".pdf"):
        chunks = parse_pdf(file_source, filename)
    elif lower_name.endswith(".pptx") or lower_name.endswith(".ppt"):
        try:
            chunks = parse_pptx(file_source, filename)
        except Exception as e:
            if lower_name.endswith(".ppt"):
                raise ValueError(
                    f"Legacy binary .ppt file format cannot be parsed directly. Please save/export '{filename}' as .pptx in PowerPoint or Keynote first."
                ) from e
            raise
    elif lower_name.endswith(".docx") or lower_name.endswith(".doc"):
        try:
            chunks = parse_docx(file_source, filename)
        except Exception as e:
            if lower_name.endswith(".doc"):
                raise ValueError(
                    f"Legacy binary .doc file format cannot be parsed directly. Please save/export '{filename}' as modern .docx in Word or Pages first."
                ) from e
            raise
    elif lower_name.endswith((".txt", ".md", ".csv", ".json", ".rtf", ".log")):
        chunks = parse_plaintext(file_source, filename)
    else:
        try:
            chunks = parse_plaintext(file_source, filename)
        except Exception:
            raise ValueError(
                f"Unsupported file format: {filename}. Supported formats: PDF (.pdf), PowerPoint (.pptx), Word (.docx), Text (.txt, .md)"
            )

    if file_path:
        for chunk in chunks:
            chunk.metadata["file_path"] = file_path

    return chunks
