"""
Document Editor Module
Directly inspects, edits, creates, backs up, and undoes changes on local
PowerPoint (.pptx), Word (.docx), PDF (.pdf), and Text/Markdown files on disk.
100% offline — uses python-pptx, python-docx, pypdf, and native Swift pdf_helper.
"""

import csv
import difflib
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import uuid
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape as xml_escape
import zipfile
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from vector_store import LocalVectorStore

WORKSPACE_DIR = os.path.dirname(os.path.abspath(__file__))
BACKUP_DIR = os.path.join(WORKSPACE_DIR, ".docai_backups")
PDF_HELPER_BIN = os.path.join(WORKSPACE_DIR, "bin", "pdf_helper")

TEXT_EXTENSIONS = {
    ".txt", ".md", ".csv", ".tsv", ".json", ".yaml", ".yml",
    ".xml", ".html", ".css", ".js", ".ts", ".py", ".sh", ".swift", ".rtf", ".log",
}


def _clean_bullet(text: str) -> str:
    """Strips leading markdown/unicode bullet markers that LLMs sometimes emit."""
    if not isinstance(text, str):
        return str(text)
    cleaned = re.sub(r"^\s*(?:[-*•◦▪‣]+|\d+[.)])\s+", "", text).strip()
    return cleaned if cleaned else text.strip()


def _coerce_int(val: Any, default: Optional[int] = None) -> Optional[int]:
    if val is None or val == "":
        return default
    if isinstance(val, bool):
        return default
    if isinstance(val, int):
        return val
    try:
        return int(str(val).strip())
    except Exception:
        return default


def _replace_text_in_paragraph(
    paragraph: Any,
    old_text: str,
    new_text: str,
    case_sensitive: bool = False,
) -> int:
    """
    Replaces `old_text` with `new_text` inside a python-docx or python-pptx paragraph
    while preserving run/paragraph formatting wherever possible.
    Returns count of replacements made in this paragraph.
    """
    if not old_text:
        return 0

    full_text = paragraph.text or ""
    if not full_text:
        return 0

    flags = 0 if case_sensitive else re.IGNORECASE

    # Check whether paragraph contains a match at all
    if old_text in full_text:
        mode = "exact"
    elif not case_sensitive and re.search(re.escape(old_text), full_text, flags=flags):
        mode = "regex_ci"
    else:
        ws_pattern = re.sub(r"\s+", r"\\s+", re.escape(old_text.strip()))
        if ws_pattern and re.search(ws_pattern, full_text, flags=flags):
            mode = "ws_norm"
        else:
            return 0

    def _apply_sub(s: str) -> Tuple[str, int]:
        if mode == "exact":
            cnt = s.count(old_text)
            return s.replace(old_text, new_text), cnt
        if mode == "regex_ci":
            return re.subn(re.escape(old_text), lambda _m: new_text, s, flags=flags)
        ws_pat = re.sub(r"\s+", r"\\s+", re.escape(old_text.strip()))
        return re.subn(ws_pat, lambda _m: new_text, s, flags=flags)

    runs = list(getattr(paragraph, "runs", []))
    if runs:
        # 1. Try replacing inside individual runs to preserve per-run formatting
        run_hits = 0
        for run in runs:
            rtxt = run.text or ""
            new_rtxt, cnt = _apply_sub(rtxt)
            if cnt > 0:
                run.text = new_rtxt
                run_hits += cnt
        if run_hits > 0:
            return run_hits

        # 2. Match spans multiple runs: replace on combined text and put in first run
        new_full, cnt = _apply_sub(full_text)
        if cnt > 0:
            runs[0].text = new_full
            for extra_run in runs[1:]:
                extra_run.text = ""
            return cnt
        return 0
    else:
        new_full, cnt = _apply_sub(full_text)
        if cnt > 0:
            paragraph.text = new_full
            return cnt
        return 0


def _run_pdf_helper(args: List[str]) -> Dict[str, Any]:
    if not os.path.isfile(PDF_HELPER_BIN):
        raise RuntimeError(f"Native PDF helper not found at {PDF_HELPER_BIN}. Run build_app.sh first.")
    proc = subprocess.run(
        [PDF_HELPER_BIN] + args,
        capture_output=True,
        text=True,
        timeout=60,
    )
    out = (proc.stdout or "").strip()
    if out:
        try:
            data = json.loads(out)
        except json.JSONDecodeError as e:
            raise RuntimeError(f"Invalid pdf_helper output: {out}") from e
        if not data.get("ok", False):
            raise RuntimeError(data.get("error", f"pdf_helper failed with code {proc.returncode}"))
        return data
    raise RuntimeError(proc.stderr.strip() or f"pdf_helper failed with exit code {proc.returncode}")


def get_document_structure(file_path: str) -> Dict[str, Any]:
    """Reads live structural representation of a local PPTX, DOCX, PDF, or text file."""
    abs_path = os.path.abspath(file_path)
    if not os.path.isfile(abs_path):
        raise FileNotFoundError(f"File not found: {abs_path}")

    filename = os.path.basename(abs_path)
    ext = os.path.splitext(filename)[1].lower()

    if ext == ".pptx":
        from pptx import Presentation
        from pptx.enum.shapes import MSO_SHAPE_TYPE

        prs = Presentation(abs_path)
        slides = []
        for idx, slide in enumerate(prs.slides, start=1):
            title = ""
            if slide.shapes.title and slide.shapes.title.text:
                title = slide.shapes.title.text.strip()

            bullets: List[str] = []
            tables: List[List[List[str]]] = []
            image_count = 0

            for shape in slide.shapes:
                if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                    image_count += 1
                if shape == slide.shapes.title:
                    continue
                if shape.has_text_frame:
                    for p in shape.text_frame.paragraphs:
                        t = (p.text or "").strip()
                        if t:
                            bullets.append(t)
                if shape.has_table:
                    t_rows: List[List[str]] = []
                    for row in shape.table.rows:
                        t_rows.append([(cell.text or "").strip().replace("\n", " ") for cell in row.cells])
                    tables.append(t_rows)

            notes = ""
            if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
                notes = (slide.notes_slide.notes_text_frame.text or "").strip()

            slides.append({
                "slide_number": idx,
                "title": title,
                "bullets": bullets,
                "tables": tables,
                "notes": notes,
                "image_count": image_count,
            })

        return {
            "file_path": abs_path,
            "source": filename,
            "file_type": "pptx",
            "slide_count": len(slides),
            "slides": slides,
        }

    elif ext == ".docx":
        import docx

        doc = docx.Document(abs_path)
        paragraphs = []
        p_idx = 0
        for p in doc.paragraphs:
            txt = (p.text or "").strip()
            if not txt:
                continue
            p_idx += 1
            paragraphs.append({
                "index": p_idx,
                "style": p.style.name if p.style else "Normal",
                "text": txt,
            })

        tables = []
        for t_idx, table in enumerate(doc.tables, start=1):
            rows = []
            for row in table.rows:
                rows.append([(c.text or "").strip().replace("\n", " ") for c in row.cells])
            tables.append({
                "table_index": t_idx,
                "rows": rows,
            })

        return {
            "file_path": abs_path,
            "source": filename,
            "file_type": "docx",
            "paragraph_count": len(paragraphs),
            "paragraphs": paragraphs,
            "tables": tables,
        }

    elif ext == ".pdf":
        try:
            data = _run_pdf_helper(["inspect", abs_path])
            return {
                "file_path": abs_path,
                "source": filename,
                "file_type": "pdf",
                "page_count": data.get("page_count", 0),
                "metadata": data.get("metadata", {}),
                "pages": data.get("pages", []),
            }
        except Exception:
            from pypdf import PdfReader

            reader = PdfReader(abs_path)
            pages = []
            for idx, page in enumerate(reader.pages, start=1):
                pages.append({
                    "page_number": idx,
                    "text": (page.extract_text() or "").strip(),
                })
            return {
                "file_path": abs_path,
                "source": filename,
                "file_type": "pdf",
                "page_count": len(pages),
                "metadata": {},
                "pages": pages,
            }

    elif ext == ".xlsx":
        sheets = _read_xlsx_sheets(abs_path)
        return {
            "ok": True,
            "file_path": abs_path,
            "source": filename,
            "file_type": "xlsx",
            "sheet_count": len(sheets),
            "sheets": sheets,
        }

    else:
        with open(abs_path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()
        lines = content.splitlines()
        return {
            "ok": True,
            "file_path": abs_path,
            "source": filename,
            "file_type": ext.lstrip(".") or "txt",
            "line_count": len(lines),
            "content": content,
        }


def _idx_to_col_letters(idx0: int) -> str:
    n = idx0 + 1
    out = []
    while n > 0:
        n, rem = divmod(n - 1, 26)
        out.append(chr(65 + rem))
    return "".join(reversed(out))


def _col_letters_to_idx0(letters: str) -> int:
    val = 0
    for ch in letters.upper():
        if "A" <= ch <= "Z":
            val = val * 26 + (ord(ch) - 64)
    return max(0, val - 1)


def _parse_cell_ref(ref: str) -> Tuple[int, int]:
    """Converts A1-style ref into 1-based (row, col)."""
    m = re.match(r"^\s*([A-Za-z]+)(\d+)\s*$", str(ref or ""))
    if not m:
        raise ValueError(f"Invalid spreadsheet cell reference: {ref!r}")
    return int(m.group(2)), _col_letters_to_idx0(m.group(1)) + 1


def _read_xlsx_sheets(file_path: str) -> List[Dict[str, Any]]:
    """Pure-stdlib OpenXML .xlsx reader returning sheet names and 2D row lists."""
    with zipfile.ZipFile(file_path, "r") as zf:
        names_set = set(zf.namelist())
        shared: List[str] = []
        if "xl/sharedStrings.xml" in names_set:
            s_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in s_root:
                if si.tag.endswith("si"):
                    texts = [el.text or "" for el in si.iter() if el.tag.endswith("}t") or el.tag == "t"]
                    shared.append("".join(texts))

        rels_map: Dict[str, str] = {}
        if "xl/_rels/workbook.xml.rels" in names_set:
            r_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
            for rel in r_root:
                rid = rel.attrib.get("Id") or ""
                tgt = rel.attrib.get("Target") or ""
                if rid and tgt:
                    tgt_norm = tgt.lstrip("/")
                    if not tgt_norm.startswith("xl/"):
                        tgt_norm = "xl/" + tgt_norm
                    rels_map[rid] = tgt_norm

        sheet_entries: List[Tuple[str, str]] = []
        if "xl/workbook.xml" in names_set:
            w_root = ET.fromstring(zf.read("xl/workbook.xml"))
            for el in w_root.iter():
                if el.tag.endswith("}sheet") or el.tag == "sheet":
                    sname = el.attrib.get("name") or f"Sheet{len(sheet_entries) + 1}"
                    rid = ""
                    for k, v in el.attrib.items():
                        if k.endswith("}id") or k == "r:id":
                            rid = v
                            break
                    target_xml = rels_map.get(rid, f"xl/worksheets/sheet{len(sheet_entries) + 1}.xml")
                    if target_xml in names_set:
                        sheet_entries.append((sname, target_xml))

        if not sheet_entries:
            ws_files = sorted(n for n in names_set if re.match(r"xl/worksheets/sheet\d+\.xml$", n))
            sheet_entries = [(f"Sheet{i + 1}", p) for i, p in enumerate(ws_files)]

        sheets: List[Dict[str, Any]] = []
        for sname, ws_path in sheet_entries:
            ws_root = ET.fromstring(zf.read(ws_path))
            row_map: Dict[int, Dict[int, str]] = {}
            max_r = 0
            max_c = 0
            for c_el in ws_root.iter():
                if not (c_el.tag.endswith("}c") or c_el.tag == "c"):
                    continue
                ref = c_el.attrib.get("r") or ""
                if not ref:
                    continue
                try:
                    r_1, c_1 = _parse_cell_ref(ref)
                except Exception:
                    continue
                ctype = c_el.attrib.get("t") or ""
                val_str = ""
                if ctype == "inlineStr":
                    val_str = "".join(t.text or "" for t in c_el.iter() if t.tag.endswith("}t") or t.tag == "t")
                else:
                    v_el = next((ch for ch in c_el if ch.tag.endswith("}v") or ch.tag == "v"), None)
                    if v_el is not None and v_el.text is not None:
                        if ctype == "s":
                            try:
                                val_str = shared[int(v_el.text)]
                            except Exception:
                                val_str = v_el.text
                        elif ctype == "b":
                            val_str = "TRUE" if v_el.text == "1" else "FALSE"
                        else:
                            val_str = v_el.text
                row_map.setdefault(r_1, {})[c_1] = val_str
                max_r = max(max_r, r_1)
                max_c = max(max_c, c_1)

            rows: List[List[str]] = []
            for r_i in range(1, max_r + 1):
                rm = row_map.get(r_i, {})
                rows.append([rm.get(c_i, "") for c_i in range(1, max_c + 1)])
            sheets.append({"name": sname, "rows": rows})
        return sheets


def _write_xlsx_sheets(file_path: str, sheets: List[Dict[str, Any]]) -> None:
    """Writes a minimal valid OpenXML .xlsx workbook atomically using pure stdlib."""
    if not sheets:
        sheets = [{"name": "Sheet1", "rows": [[""]]}]

    safe_sheets: List[Dict[str, Any]] = []
    used_names: set = set()
    for idx, sh in enumerate(sheets, start=1):
        raw_name = re.sub(r"[:\\/?*\[\]]", "_", str(sh.get("name") or f"Sheet{idx}")).strip()[:31] or f"Sheet{idx}"
        sname = raw_name
        suffix = 2
        while sname.lower() in used_names:
            sname = f"{raw_name[:28]}_{suffix}"
            suffix += 1
        used_names.add(sname.lower())
        safe_sheets.append({"name": sname, "rows": list(sh.get("rows") or [])})

    os.makedirs(os.path.dirname(os.path.abspath(file_path)) or ".", exist_ok=True)
    root_p, ext = os.path.splitext(file_path)
    tmp_path = f"{root_p}.docai_tmp_{uuid.uuid4().hex[:6]}{ext or '.xlsx'}"

    override_lines = "\n".join(
        f'  <Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        for i in range(1, len(safe_sheets) + 1)
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n'
        '  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>\n'
        '  <Default Extension="xml" ContentType="application/xml"/>\n'
        '  <Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>\n'
        '  <Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>\n'
        f"{override_lines}\n</Types>"
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
        '  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>\n'
        '</Relationships>'
    )
    sheet_tags = "\n".join(
        f'    <sheet name="{xml_escape(sh["name"], {chr(34): "&quot;"})}" sheetId="{i}" r:id="rId{i}"/>'
        for i, sh in enumerate(safe_sheets, start=1)
    )
    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">\n'
        f"  <sheets>\n{sheet_tags}\n  </sheets>\n</workbook>"
    )
    wb_rels_tags = "\n".join(
        f'  <Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{i}.xml"/>'
        for i in range(1, len(safe_sheets) + 1)
    ) + f'\n  <Relationship Id="rId{len(safe_sheets) + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
    wb_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
        f"{wb_rels_tags}\n</Relationships>"
    )
    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<fonts count="1"><font><sz val="11"/><name val="Calibri"/></font></fonts>'
        '<fills count="1"><fill><patternFill patternType="none"/></fill></fills>'
        '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        '<cellXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/></cellXfs>'
        '</styleSheet>'
    )

    with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("xl/workbook.xml", workbook_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", wb_rels)
        zf.writestr("xl/styles.xml", styles_xml)

        for idx, sh in enumerate(safe_sheets, start=1):
            row_xmls: List[str] = []
            for r_1, row in enumerate(sh["rows"], start=1):
                cells_xml: List[str] = []
                for c_0, raw_v in enumerate(row):
                    ref = f"{_idx_to_col_letters(c_0)}{r_1}"
                    s_v = "" if raw_v is None else str(raw_v)
                    if re.match(r"^-?\d+(?:\.\d+)?$", s_v.strip()) and not (len(s_v.strip()) > 1 and s_v.strip().startswith("0") and "." not in s_v):
                        cells_xml.append(f'<c r="{ref}"><v>{s_v.strip()}</v></c>')
                    else:
                        cells_xml.append(f'<c r="{ref}" t="inlineStr"><is><t>{xml_escape(s_v)}</t></is></c>')
                row_xmls.append(f'    <row r="{r_1}">{"".join(cells_xml)}</row>')
            ws_xml = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
                '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">\n'
                f'  <sheetData>\n{chr(10).join(row_xmls)}\n  </sheetData>\n</worksheet>'
            )
            zf.writestr(f"xl/worksheets/sheet{idx}.xml", ws_xml)

    os.replace(tmp_path, file_path)


def format_structure_for_llm(structure: Dict[str, Any], max_chars: int = 7000) -> str:
    """Renders a compact, numbered structure snapshot for accurate local LLM editing."""
    ftype = structure.get("file_type", "")
    lines: List[str] = [f"File: {structure.get('source', '')} (type: {ftype})"]

    if ftype == "pptx":
        lines.append(f"Total slides: {structure.get('slide_count', 0)}")
        for s in structure.get("slides", []):
            lines.append(f"\n[Slide {s['slide_number']}] Title: {s.get('title') or '(Untitled)'}")
            for b_idx, b in enumerate(s.get("bullets", []), start=1):
                lines.append(f"  - Bullet {b_idx}: {b}")
            for t_idx, tbl in enumerate(s.get("tables", []), start=1):
                lines.append(f"  [Table {t_idx}]")
                for r_idx, row in enumerate(tbl, start=1):
                    lines.append(f"    Row {r_idx}: " + " | ".join(row))
            if s.get("notes"):
                lines.append(f"  Speaker Notes: {s['notes']}")

    elif ftype == "docx":
        lines.append(f"Total paragraphs: {structure.get('paragraph_count', 0)}")
        for p in structure.get("paragraphs", []):
            lines.append(f"[P{p['index']} | {p['style']}]: {p['text']}")
        for tbl in structure.get("tables", []):
            lines.append(f"\n[Table {tbl['table_index']}]")
            for r_idx, row in enumerate(tbl.get("rows", []), start=1):
                lines.append(f"  Row {r_idx}: " + " | ".join(row))

    elif ftype == "pdf":
        lines.append(f"Total pages: {structure.get('page_count', 0)}")
        meta = structure.get("metadata", {})
        if any(meta.values()):
            lines.append(f"Metadata: title={meta.get('title', '')}, author={meta.get('author', '')}")
        for p in structure.get("pages", []):
            lines.append(f"\n[Page {p['page_number']}]\n{p.get('text', '').strip()}")

    elif ftype == "xlsx":
        lines.append(f"Total sheets: {structure.get('sheet_count', 0)}")
        for sh in structure.get("sheets", []):
            lines.append(f"\n[Sheet: {sh.get('name', 'Sheet1')}]")
            for r_idx, row in enumerate(sh.get("rows", []), start=1):
                lines.append(f"  Row {r_idx}: " + " | ".join(str(c) for c in row))

    else:
        lines.append(f"Lines: {structure.get('line_count', 0)}")
        lines.append(structure.get("content", ""))

    joined = "\n".join(lines)
    if len(joined) > max_chars:
        joined = joined[: max_chars - 40] + "\n...[truncated for context window]..."
    return joined


def create_backup(file_path: str) -> str:
    """Creates a timestamped copy of `file_path` in BACKUP_DIR before editing."""
    abs_path = os.path.abspath(file_path)
    os.makedirs(BACKUP_DIR, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    base = os.path.basename(abs_path)
    backup_name = f"{ts}__{uuid.uuid4().hex[:6]}__{base}"
    backup_path = os.path.join(BACKUP_DIR, backup_name)
    shutil.copy2(abs_path, backup_path)
    return backup_path


def undo_edit(
    vector_store: LocalVectorStore,
    edit_id: Optional[str] = None,
    file_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Restores the backup from `edit_history`, marks it undone, and re-indexes the file."""
    edit = vector_store.get_undoable_edit(edit_id=edit_id, file_path=file_path)
    if not edit:
        return {"ok": False, "error": "No undoable edits found."}

    target_path = edit["file_path"]
    backup_path = edit["backup_path"]

    if backup_path == "__CREATED__":
        if os.path.isfile(target_path):
            os.remove(target_path)
        vector_store.delete_document(target_path)
        vector_store.mark_edit_undone(edit["id"])
        return {
            "ok": True,
            "edit_id": edit["id"],
            "file_path": target_path,
            "source": edit["source"],
            "summary": f"Removed newly created file {edit['source']}.",
            "structure": None,
        }

    if not os.path.isfile(backup_path):
        return {"ok": False, "error": f"Backup file missing at {backup_path}"}

    shutil.copy2(backup_path, target_path)
    vector_store.mark_edit_undone(edit["id"])
    if any(d.get("file_path") == target_path for d in vector_store.get_documents()):
        vector_store.index_file(target_path)
    structure = get_document_structure(target_path)

    return {
        "ok": True,
        "edit_id": edit["id"],
        "file_path": target_path,
        "source": edit["source"],
        "summary": f"Restored {edit['source']} prior to: {edit['summary']}",
        "structure": structure,
    }


def _atomic_save_pptx(prs: Any, file_path: str) -> None:
    root, ext = os.path.splitext(file_path)
    tmp_path = f"{root}.docai_tmp_{uuid.uuid4().hex[:6]}{ext}"
    prs.save(tmp_path)
    os.replace(tmp_path, file_path)


def _atomic_save_docx(doc: Any, file_path: str) -> None:
    root, ext = os.path.splitext(file_path)
    tmp_path = f"{root}.docai_tmp_{uuid.uuid4().hex[:6]}{ext}"
    doc.save(tmp_path)
    os.replace(tmp_path, file_path)


def _atomic_write_text(content: str, file_path: str) -> None:
    root, ext = os.path.splitext(file_path)
    tmp_path = f"{root}.docai_tmp_{uuid.uuid4().hex[:6]}{ext or '.txt'}"
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(content)
    os.replace(tmp_path, file_path)


def _atomic_write_pdf_writer(writer: Any, file_path: str) -> None:
    root, ext = os.path.splitext(file_path)
    tmp_path = f"{root}.docai_tmp_{uuid.uuid4().hex[:6]}{ext or '.pdf'}"
    with open(tmp_path, "wb") as f:
        writer.write(f)
    os.replace(tmp_path, file_path)


def _normalize_action(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Normalizes LLM-emitted action dicts defensively across nested/aliased fields."""
    if not isinstance(raw, dict):
        return {}
    act: Dict[str, Any] = {}
    if isinstance(raw.get("params"), dict):
        act.update(raw["params"])
    for k, v in raw.items():
        if k != "params":
            act[k] = v

    # Alias normalization
    if "op" not in act and "operation" in act:
        act["op"] = act["operation"]
    if "old_text" not in act:
        for alias in ("find", "target", "search_text", "from_text"):
            if alias in act and act[alias] is not None:
                act["old_text"] = act[alias]
                break
    if "new_text" not in act:
        for alias in ("replace", "replacement", "to_text"):
            if alias in act and act[alias] is not None:
                act["new_text"] = act[alias]
                break

    if "slide_number" not in act and "slide" in act:
        act["slide_number"] = act["slide"]
    if "page_number" not in act and "page" in act:
        act["page_number"] = act["page"]
    if "paragraph_index" not in act and "paragraph" in act:
        act["paragraph_index"] = act["paragraph"]

    for int_field in ("slide_number", "page_number", "paragraph_index", "table_index", "row", "col", "angle"):
        if int_field in act:
            act[int_field] = _coerce_int(act[int_field])

    if "bullets" in act and isinstance(act["bullets"], str):
        act["bullets"] = [b.strip() for b in act["bullets"].splitlines() if b.strip()]
    if "bullets" not in act and act.get("op") == "add_bullet" and act.get("text"):
        act["bullets"] = [str(act["text"])]

    return act


def _delete_pptx_slide(prs: Any, slide_index_0: int) -> None:
    xml_slides = prs.slides._sldIdLst
    slides = list(xml_slides)
    if slide_index_0 < 0 or slide_index_0 >= len(slides):
        raise ValueError(f"Slide {slide_index_0 + 1} out of range (1..{len(slides)}).")
    sldId = slides[slide_index_0]
    rId = sldId.rId
    prs.part.drop_rel(rId)
    xml_slides.remove(sldId)


def _style_pptx_slide(slide: Any, prs: Any, is_title_slide: bool) -> None:
    """Applies a clean widescreen navy & cyan visual theme while keeping standard placeholders intact."""
    from pptx.dml.color import RGBColor
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.util import Inches, Pt

    bg = slide.background
    fill = bg.fill
    fill.solid()
    if is_title_slide:
        fill.fore_color.rgb = RGBColor(11, 19, 43)  # Deep Midnight Navy
        accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.28), prs.slide_height)
        accent.fill.solid()
        accent.fill.fore_color.rgb = RGBColor(25, 211, 238)  # Electric Cyan
        accent.line.fill.background()
        if slide.shapes.title:
            slide.shapes.title.left = Inches(0.95)
            slide.shapes.title.top = Inches(2.15)
            slide.shapes.title.width = Inches(11.4)
            slide.shapes.title.height = Inches(1.8)
            for p in slide.shapes.title.text_frame.paragraphs:
                p.font.name = "Helvetica Neue"
                p.font.size = Pt(40)
                p.font.bold = True
                p.font.color.rgb = RGBColor(248, 250, 252)
        if len(slide.placeholders) > 1:
            sub = slide.placeholders[1]
            sub.left = Inches(0.95)
            sub.top = Inches(4.1)
            sub.width = Inches(11.2)
            sub.height = Inches(1.4)
            for p in sub.text_frame.paragraphs:
                p.font.name = "Helvetica Neue"
                p.font.size = Pt(20)
                p.font.color.rgb = RGBColor(148, 210, 235)
    else:
        fill.fore_color.rgb = RGBColor(248, 250, 252)  # Clean Slate White
        top_bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), prs.slide_width, Inches(0.16))
        top_bar.fill.solid()
        top_bar.fill.fore_color.rgb = RGBColor(25, 211, 238)
        top_bar.line.fill.background()
        if slide.shapes.title:
            slide.shapes.title.left = Inches(0.85)
            slide.shapes.title.top = Inches(0.48)
            slide.shapes.title.width = Inches(11.6)
            slide.shapes.title.height = Inches(0.95)
            for p in slide.shapes.title.text_frame.paragraphs:
                p.font.name = "Helvetica Neue"
                p.font.size = Pt(28)
                p.font.bold = True
                p.font.color.rgb = RGBColor(15, 23, 42)
        if len(slide.placeholders) > 1:
            body = slide.placeholders[1]
            body.left = Inches(0.85)
            body.top = Inches(1.65)
            body.width = Inches(11.6)
            body.height = Inches(5.2)


def _apply_pptx_actions(file_path: str, actions: List[Dict[str, Any]]) -> List[str]:
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.util import Inches, Pt

    changes: List[str] = []
    os.makedirs(os.path.dirname(file_path) or ".", exist_ok=True)
    is_create = any(a.get("op") == "create_presentation" for a in actions) or not os.path.isfile(file_path)
    prs = Presentation() if is_create else Presentation(file_path)
    if is_create:
        prs.slide_width = Inches(13.333)
        prs.slide_height = Inches(7.5)

    for act in actions:
        op = act.get("op", "")

        if op == "create_presentation":
            slides_spec = act.get("slides") or []
            if not slides_spec and act.get("title"):
                slides_spec = [{"title": act.get("title"), "bullets": act.get("bullets") or [], "notes": act.get("notes") or ""}]
            if not slides_spec:
                slides_spec = [{"title": "Presentation", "bullets": ["Key Overview"]}]
            is_rich = bool(
                act.get("rich_mode")
                or act.get("theme")
                or act.get("include_images")
                or len(slides_spec) >= 5
                or any(
                    isinstance(s, dict) and any(k in s for k in ("image_query", "image_path", "layout", "stats", "left_bullets"))
                    for s in slides_spec
                )
            )
            if is_rich:
                import pptx_studio
                total_built = pptx_studio.build_rich_presentation(
                    prs,
                    slides_spec,
                    deck_title=str(act.get("title") or ""),
                    theme_name=str(act.get("theme") or ""),
                    include_images=bool(act.get("include_images", True)),
                    topic_hint=str(act.get("topic") or act.get("title") or ""),
                )
                changes.append(f"Created rich {total_built}-slide presentation")
                continue
            for i, raw_sspec in enumerate(slides_spec):
                sspec = {"title": raw_sspec, "bullets": []} if isinstance(raw_sspec, str) else raw_sspec
                if not isinstance(sspec, dict):
                    continue
                is_cover = i == 0 and (not sspec.get("bullets") or len(sspec.get("bullets") or []) <= 1) and len(slides_spec) > 1
                layout_idx = 0 if is_cover else (1 if len(prs.slide_layouts) > 1 else 0)
                slide = prs.slides.add_slide(prs.slide_layouts[layout_idx])
                if slide.shapes.title and sspec.get("title"):
                    slide.shapes.title.text = str(sspec["title"])
                bullets = sspec.get("bullets") or []
                subtitle = sspec.get("subtitle") or ""
                if is_cover and subtitle and len(slide.placeholders) > 1:
                    slide.placeholders[1].text = str(subtitle)
                elif bullets and len(slide.placeholders) > 1:
                    tf = slide.placeholders[1].text_frame
                    tf.clear()
                    tf.word_wrap = True
                    for b_idx, b_txt in enumerate(bullets):
                        p = tf.paragraphs[0] if b_idx == 0 else tf.add_paragraph()
                        p.text = _clean_bullet(str(b_txt))
                        p.space_after = Pt(10)
                        p.font.name = "Helvetica Neue"
                        p.font.size = Pt(19)
                        if not is_cover:
                            p.font.color.rgb = RGBColor(30, 41, 59)
                _style_pptx_slide(slide, prs, is_title_slide=is_cover)
                tbl_spec = sspec.get("table")
                if isinstance(tbl_spec, dict) and (tbl_spec.get("rows") or tbl_spec.get("headers")):
                    headers = [str(x) for x in (tbl_spec.get("headers") or [])]
                    rows_data = [[str(c) for c in r] for r in (tbl_spec.get("rows") or [])]
                    all_rows = ([headers] if headers else []) + rows_data
                    if all_rows:
                        ncols = max(len(r) for r in all_rows)
                        shape_tbl = slide.shapes.add_table(len(all_rows), ncols, Inches(0.85), Inches(3.8), Inches(11.6), Inches(2.6)).table
                        for r_i, row_vals in enumerate(all_rows):
                            for c_i in range(ncols):
                                cell = shape_tbl.cell(r_i, c_i)
                                cell.text = row_vals[c_i] if c_i < len(row_vals) else ""
                if sspec.get("notes"):
                    slide.notes_slide.notes_text_frame.text = str(sspec["notes"])
            changes.append(f"Created presentation with {len(prs.slides)} slide(s)")

        elif op == "replace_text":
            old_t = str(act.get("old_text") or "")
            new_t = str(act.get("new_text") if act.get("new_text") is not None else "")
            target_slide = act.get("slide_number")
            if not old_t:
                raise ValueError("replace_text requires old_text")

            hits = 0
            for idx, slide in enumerate(prs.slides, start=1):
                if target_slide and idx != target_slide:
                    continue
                for shape in slide.shapes:
                    if shape.has_text_frame:
                        for p in shape.text_frame.paragraphs:
                            hits += _replace_text_in_paragraph(p, old_t, new_t)
                    if shape.has_table:
                        for row in shape.table.rows:
                            for cell in row.cells:
                                for p in cell.text_frame.paragraphs:
                                    hits += _replace_text_in_paragraph(p, old_t, new_t)
                if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
                    for p in slide.notes_slide.notes_text_frame.paragraphs:
                        hits += _replace_text_in_paragraph(p, old_t, new_t)

            if hits == 0:
                scope = f" on slide {target_slide}" if target_slide else ""
                raise ValueError(f"Text '{old_t}' was not found{scope}.")
            changes.append(f"Replaced '{old_t}' -> '{new_t}' ({hits} occurrence(s))")

        elif op == "edit_slide":
            s_num = act.get("slide_number")
            if not s_num or s_num < 1 or s_num > len(prs.slides):
                raise ValueError(f"Invalid slide_number {s_num}. Presentation has {len(prs.slides)} slide(s).")
            slide = prs.slides[s_num - 1]
            if act.get("title") is not None and slide.shapes.title:
                tf = slide.shapes.title.text_frame
                if tf.paragraphs and tf.paragraphs[0].runs:
                    tf.paragraphs[0].runs[0].text = str(act["title"])
                    for r in tf.paragraphs[0].runs[1:]:
                        r.text = ""
                    for extra_p in tf.paragraphs[1:]:
                        for r in extra_p.runs:
                            r.text = ""
                elif tf.paragraphs:
                    tf.paragraphs[0].text = str(act["title"])
                else:
                    slide.shapes.title.text = str(act["title"])
                changes.append(f"Updated title of Slide {s_num}")
            if act.get("bullets") is not None:
                body_shape = None
                for shape in slide.shapes:
                    if shape != slide.shapes.title and shape.has_text_frame and (shape.is_placeholder or (shape.text or "").strip()):
                        body_shape = shape
                        break
                if body_shape is None:
                    from pptx.util import Inches
                    body_shape = slide.shapes.add_textbox(Inches(0.9), Inches(1.7), Inches(11.0), Inches(4.8))
                tf = body_shape.text_frame
                # Snapshot existing run typography so rewritten bullets preserve style
                tmpl_name, tmpl_size, tmpl_bold, tmpl_italic, tmpl_rgb = None, None, None, None, None
                for p0 in tf.paragraphs:
                    if p0.runs and (p0.text or "").strip():
                        f0 = p0.runs[0].font
                        tmpl_name = f0.name
                        tmpl_size = f0.size
                        tmpl_bold = f0.bold
                        tmpl_italic = f0.italic
                        try:
                            if f0.color and f0.color.rgb is not None:
                                tmpl_rgb = f0.color.rgb
                        except Exception:
                            tmpl_rgb = None
                        break
                tf.clear()
                for b_idx, b_txt in enumerate(act["bullets"]):
                    p = tf.paragraphs[0] if b_idx == 0 else tf.add_paragraph()
                    p.text = _clean_bullet(str(b_txt))
                    if p.runs:
                        r0 = p.runs[0]
                        if tmpl_name:
                            r0.font.name = tmpl_name
                        if tmpl_size:
                            r0.font.size = tmpl_size
                        if tmpl_bold is not None:
                            r0.font.bold = tmpl_bold
                        if tmpl_italic is not None:
                            r0.font.italic = tmpl_italic
                        if tmpl_rgb is not None:
                            try:
                                r0.font.color.rgb = tmpl_rgb
                            except Exception:
                                pass
                changes.append(f"Updated bullets on Slide {s_num}")
            if act.get("notes") is not None:
                slide.notes_slide.notes_text_frame.text = str(act["notes"])
                changes.append(f"Updated speaker notes on Slide {s_num}")

        elif op == "add_bullet":
            s_num = act.get("slide_number")
            bullets = act.get("bullets") or ([act["text"]] if act.get("text") else [])
            if not s_num or s_num < 1 or s_num > len(prs.slides):
                raise ValueError(f"Invalid slide_number {s_num}. Presentation has {len(prs.slides)} slide(s).")
            if not bullets:
                raise ValueError("add_bullet requires bullets or text")
            slide = prs.slides[s_num - 1]
            body_shape = None
            for shape in slide.shapes:
                if shape != slide.shapes.title and shape.has_text_frame:
                    body_shape = shape
                    break
            if body_shape is None:
                body_shape = slide.shapes.add_textbox(Inches(0.9), Inches(1.7), Inches(11.0), Inches(4.8))
            tf = body_shape.text_frame
            for b_txt in bullets:
                clean = _clean_bullet(str(b_txt))
                if len(tf.paragraphs) == 1 and not (tf.paragraphs[0].text or "").strip():
                    p = tf.paragraphs[0]
                else:
                    p = tf.add_paragraph()
                p.text = clean
                changes.append(f"Added bullet to Slide {s_num}: '{clean}'")

        elif op == "add_slide":
            title = str(act.get("title") or "New Slide")
            bullets = act.get("bullets") or ([act["text"]] if act.get("text") else [])
            notes = act.get("notes")
            layout_idx = 1 if len(prs.slide_layouts) > 1 else 0
            slide = prs.slides.add_slide(prs.slide_layouts[layout_idx])
            if slide.shapes.title:
                slide.shapes.title.text = title
            if bullets and len(slide.placeholders) > 1:
                tf = slide.placeholders[1].text_frame
                tf.clear()
                tf.word_wrap = True
                for b_idx, b_txt in enumerate(bullets):
                    p = tf.paragraphs[0] if b_idx == 0 else tf.add_paragraph()
                    p.text = _clean_bullet(str(b_txt))
                    p.space_after = Pt(10)
                    p.font.size = Pt(19)
            _style_pptx_slide(slide, prs, is_title_slide=False)
            if notes:
                slide.notes_slide.notes_text_frame.text = str(notes)
            changes.append(f"Added Slide {len(prs.slides)}: '{title}'")

        elif op == "set_notes":
            s_num = act.get("slide_number") or 1
            if s_num < 1 or s_num > len(prs.slides):
                raise ValueError(f"Invalid slide_number {s_num}")
            notes = str(act.get("notes") or act.get("text") or act.get("content") or "")
            prs.slides[s_num - 1].notes_slide.notes_text_frame.text = notes
            changes.append(f"Updated speaker notes on Slide {s_num}")

        elif op == "add_table":
            s_num = act.get("slide_number") or len(prs.slides)
            if s_num < 1 or s_num > len(prs.slides):
                raise ValueError(f"Invalid slide_number {s_num}")
            headers = [str(x) for x in (act.get("headers") or [])]
            rows_data = [[str(c) for c in r] for r in (act.get("rows") or [])]
            all_rows = ([headers] if headers else []) + rows_data
            if not all_rows:
                raise ValueError("add_table requires headers or rows")
            ncols = max(len(r) for r in all_rows)
            tbl = prs.slides[s_num - 1].shapes.add_table(len(all_rows), ncols, Inches(0.85), Inches(2.4), Inches(11.6), Inches(3.2)).table
            for r_i, row_vals in enumerate(all_rows):
                for c_i in range(ncols):
                    tbl.cell(r_i, c_i).text = row_vals[c_i] if c_i < len(row_vals) else ""
            changes.append(f"Added {len(all_rows)}x{ncols} table to Slide {s_num}")

        elif op == "delete_slide":
            s_num = act.get("slide_number")
            if not s_num:
                raise ValueError("delete_slide requires slide_number")
            _delete_pptx_slide(prs, s_num - 1)
            changes.append(f"Deleted Slide {s_num}")

        elif op == "edit_table_cell":
            s_num = act.get("slide_number")
            t_idx = act.get("table_index") or 1
            r_num = act.get("row")
            c_num = act.get("col")
            val = str(act.get("new_text") if act.get("new_text") is not None else act.get("text", ""))
            if not s_num or s_num < 1 or s_num > len(prs.slides):
                raise ValueError(f"Invalid slide_number {s_num}")
            if not r_num or not c_num:
                raise ValueError("edit_table_cell requires 1-based row and col")
            slide = prs.slides[s_num - 1]
            tables = [s.table for s in slide.shapes if s.has_table]
            if t_idx < 1 or t_idx > len(tables):
                raise ValueError(f"Table {t_idx} not found on Slide {s_num}")
            tbl = tables[t_idx - 1]
            if r_num < 1 or r_num > len(tbl.rows) or c_num < 1 or c_num > len(tbl.columns):
                raise ValueError(f"Cell ({r_num}, {c_num}) out of bounds")
            cell = tbl.cell(r_num - 1, c_num - 1)
            if cell.text_frame.paragraphs:
                cell.text_frame.paragraphs[0].text = val
                for extra in cell.text_frame.paragraphs[1:]:
                    extra.text = ""
            else:
                cell.text = val
            changes.append(f"Updated Slide {s_num} table cell ({r_num}, {c_num}) to '{val}'")

        elif op == "set_slide_image":
            s_num = act.get("slide_number")
            if not s_num or s_num < 1 or s_num > len(prs.slides):
                raise ValueError(f"Invalid slide_number {s_num}. Presentation has {len(prs.slides)} slide(s).")
            img_path_arg = act.get("image_path")
            img_q = str(act.get("image_query") or act.get("query") or act.get("new_text") or "").strip()
            if not img_path_arg and not img_q:
                raise ValueError("set_slide_image requires image_query or image_path")
            import pptx_studio
            resolved_img, img_src = pptx_studio.fetch_slide_image(
                query=img_q or os.path.basename(str(img_path_arg or "")),
                theme_name=str(act.get("theme") or "executive"),
                explicit_path=img_path_arg,
                prefer_online=True,
            )
            cap = str(act.get("caption") or (f"Source: {img_src}" if img_src and img_src != "generated" else ""))
            msg_res = pptx_studio.apply_slide_image(
                prs,
                prs.slides[s_num - 1],
                resolved_img,
                caption=cap,
                theme_name=str(act.get("theme") or "executive"),
            )
            changes.append(f"Slide {s_num}: {msg_res}")

        else:
            raise ValueError(f"Unsupported PPTX edit operation: '{op}'")

    _atomic_save_pptx(prs, file_path)
    return changes


def _nonempty_docx_paragraphs(doc: Any) -> List[Any]:
    return [p for p in doc.paragraphs if (p.text or "").strip()]


def _apply_docx_actions(file_path: str, actions: List[Dict[str, Any]]) -> List[str]:
    import docx
    from docx.shared import Pt, RGBColor

    changes: List[str] = []
    os.makedirs(os.path.dirname(file_path) or ".", exist_ok=True)
    is_create = any(a.get("op") == "create_document" for a in actions) or not os.path.isfile(file_path)
    doc = docx.Document() if is_create else docx.Document(file_path)
    if is_create:
        try:
            normal_style = doc.styles["Normal"]
            normal_style.font.name = "Calibri"
            normal_style.font.size = Pt(11)
        except Exception:
            pass

    def _add_docx_table(headers: List[str], rows_data: List[List[str]]) -> int:
        all_rows = ([headers] if headers else []) + rows_data
        if not all_rows:
            return 0
        ncols = max(len(r) for r in all_rows)
        tbl = doc.add_table(rows=len(all_rows), cols=ncols)
        try:
            tbl.style = "Table Grid"
        except Exception:
            pass
        for r_i, row_vals in enumerate(all_rows):
            for c_i in range(ncols):
                cell = tbl.cell(r_i, c_i)
                cell.text = str(row_vals[c_i]) if c_i < len(row_vals) else ""
                if r_i == 0 and headers and cell.paragraphs and cell.paragraphs[0].runs:
                    cell.paragraphs[0].runs[0].bold = True
        return len(all_rows)

    for act in actions:
        op = act.get("op", "")

        if op == "create_document":
            if act.get("title"):
                h0 = doc.add_heading(str(act["title"]), level=0)
                for r in h0.runs:
                    r.font.color.rgb = RGBColor(15, 23, 42)
            for raw_sec in act.get("sections") or []:
                sec = {"heading": "", "content": raw_sec} if isinstance(raw_sec, str) else raw_sec
                if not isinstance(sec, dict):
                    continue
                if sec.get("heading"):
                    h1 = doc.add_heading(str(sec["heading"]), level=1)
                    for r in h1.runs:
                        r.font.color.rgb = RGBColor(12, 74, 110)
                if sec.get("content"):
                    for para_line in str(sec["content"]).split("\n\n"):
                        if para_line.strip():
                            p = doc.add_paragraph(para_line.strip())
                            p.paragraph_format.space_after = Pt(6)
                for b in sec.get("bullets") or []:
                    clean_b = _clean_bullet(str(b))
                    if clean_b:
                        doc.add_paragraph(clean_b, style="List Bullet")
                if isinstance(sec.get("table"), dict):
                    _add_docx_table(
                        [str(x) for x in (sec["table"].get("headers") or [])],
                        [[str(c) for c in r] for r in (sec["table"].get("rows") or [])],
                    )
            if act.get("bullets"):
                for b in act["bullets"]:
                    clean_b = _clean_bullet(str(b))
                    if clean_b:
                        doc.add_paragraph(clean_b, style="List Bullet")
            if isinstance(act.get("table"), dict):
                _add_docx_table(
                    [str(x) for x in (act["table"].get("headers") or [])],
                    [[str(c) for c in r] for r in (act["table"].get("rows") or [])],
                )
            if act.get("content"):
                for para_line in str(act["content"]).split("\n\n"):
                    if para_line.strip():
                        p = doc.add_paragraph(para_line.strip())
                        p.paragraph_format.space_after = Pt(6)
            changes.append(f"Created Word document '{os.path.basename(file_path)}'")

        elif op == "replace_text":
            old_t = str(act.get("old_text") or "")
            new_t = str(act.get("new_text") if act.get("new_text") is not None else "")
            if not old_t:
                raise ValueError("replace_text requires old_text")
            hits = 0
            for p in doc.paragraphs:
                hits += _replace_text_in_paragraph(p, old_t, new_t)
            for tbl in doc.tables:
                for row in tbl.rows:
                    for cell in row.cells:
                        for p in cell.paragraphs:
                            hits += _replace_text_in_paragraph(p, old_t, new_t)
            if hits == 0:
                raise ValueError(f"Text '{old_t}' was not found in the Word document.")
            changes.append(f"Replaced '{old_t}' -> '{new_t}' ({hits} occurrence(s))")

        elif op == "edit_paragraph":
            p_idx = act.get("paragraph_index")
            raw_t = act.get("new_text")
            if raw_t is None or not str(raw_t).strip():
                raw_t = act.get("content")
            if raw_t is None or not str(raw_t).strip():
                raw_t = act.get("text")
            new_t = str(raw_t or "").strip()
            if not new_t:
                raise ValueError(f"edit_paragraph on paragraph {p_idx} requires non-empty replacement text.")
            nonempty = _nonempty_docx_paragraphs(doc)
            if not p_idx or p_idx < 1 or p_idx > len(nonempty):
                raise ValueError(f"Invalid paragraph_index {p_idx}. Document has {len(nonempty)} non-empty paragraph(s).")
            p = nonempty[p_idx - 1]
            if p.runs:
                p.runs[0].text = new_t
                for r in p.runs[1:]:
                    r.text = ""
            else:
                p.text = new_t
            changes.append(f"Updated paragraph {p_idx}")

        elif op == "edit_section":
            heading_target = str(act.get("heading") or "").strip()
            new_content = str(act.get("content") or act.get("new_text") or "").strip()
            if not heading_target:
                raise ValueError("edit_section requires heading")

            found_idx = None
            for idx, p in enumerate(doc.paragraphs):
                if p.style and p.style.name.startswith("Heading"):
                    if heading_target.lower() in (p.text or "").lower():
                        found_idx = idx
                        break
            if found_idx is None:
                raise ValueError(f"Section heading '{heading_target}' not found.")

            # Replace body paragraphs until next Heading
            body_paras = []
            for p in doc.paragraphs[found_idx + 1 :]:
                if p.style and p.style.name.startswith("Heading"):
                    break
                if (p.text or "").strip():
                    body_paras.append(p)
            if body_paras:
                first = body_paras[0]
                if first.runs:
                    first.runs[0].text = new_content
                    for r in first.runs[1:]:
                        r.text = ""
                else:
                    first.text = new_content
                for extra in body_paras[1:]:
                    extra._element.getparent().remove(extra._element)
            else:
                doc.add_paragraph(new_content)
            changes.append(f"Updated section '{heading_target}'")

        elif op == "add_section":
            heading = str(act.get("heading") or act.get("title") or "New Section").strip()
            content = str(act.get("content") or act.get("text") or "").strip()
            doc.add_heading(heading, level=1)
            if content:
                for para_line in content.split("\n\n"):
                    if para_line.strip():
                        doc.add_paragraph(para_line.strip())
            changes.append(f"Added section '{heading}'")

        elif op == "append_paragraph":
            content = str(act.get("content") or act.get("text") or act.get("new_text") or "").strip()
            if not content:
                raise ValueError("append_paragraph requires content or text")
            doc.add_paragraph(content)
            changes.append(f"Appended paragraph: '{content[:60]}...' " if len(content) > 60 else f"Appended paragraph: '{content}'")

        elif op == "delete_paragraph":
            p_idx = act.get("paragraph_index")
            nonempty = _nonempty_docx_paragraphs(doc)
            if not p_idx or p_idx < 1 or p_idx > len(nonempty):
                raise ValueError(f"Invalid paragraph_index {p_idx}")
            p = nonempty[p_idx - 1]
            p._element.getparent().remove(p._element)
            changes.append(f"Deleted paragraph {p_idx}")

        elif op == "edit_table_cell":
            t_idx = act.get("table_index") or 1
            r_num = act.get("row")
            c_num = act.get("col")
            val = str(act.get("new_text") if act.get("new_text") is not None else act.get("text", ""))
            if t_idx < 1 or t_idx > len(doc.tables):
                raise ValueError(f"Table {t_idx} not found (document has {len(doc.tables)} table(s))")
            tbl = doc.tables[t_idx - 1]
            if not r_num or not c_num or r_num < 1 or r_num > len(tbl.rows) or c_num < 1 or c_num > len(tbl.columns):
                raise ValueError(f"Cell ({r_num}, {c_num}) out of bounds")
            cell = tbl.cell(r_num - 1, c_num - 1)
            if cell.paragraphs and cell.paragraphs[0].runs:
                cell.paragraphs[0].runs[0].text = val
                for r in cell.paragraphs[0].runs[1:]:
                    r.text = ""
            else:
                cell.text = val
            changes.append(f"Updated table {t_idx} cell ({r_num}, {c_num}) to '{val}'")

        elif op == "add_bullets":
            bullets = act.get("bullets") or ([act["text"]] if act.get("text") else [])
            if not bullets:
                raise ValueError("add_bullets requires bullets")
            for b in bullets:
                doc.add_paragraph(_clean_bullet(str(b)), style="List Bullet")
            changes.append(f"Added {len(bullets)} bullet(s)")

        elif op == "add_table":
            headers = [str(x) for x in (act.get("headers") or [])]
            rows_data = [[str(c) for c in r] for r in (act.get("rows") or [])]
            cnt = _add_docx_table(headers, rows_data)
            if cnt == 0:
                raise ValueError("add_table requires headers or rows")
            changes.append(f"Added {cnt}-row table to Word document")

        else:
            raise ValueError(f"Unsupported DOCX edit operation: '{op}'")

    _atomic_save_docx(doc, file_path)
    return changes


def _apply_pdf_actions(file_path: str, actions: List[Dict[str, Any]]) -> List[str]:
    from pypdf import PdfReader, PdfWriter

    changes: List[str] = []

    for act in actions:
        op = act.get("op", "")

        if op == "create_pdf":
            payload = {
                "title": act.get("title") or "",
                "sections": act.get("sections") or [],
                "content": act.get("content") or act.get("text") or "",
            }
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
                json.dump(payload, tf)
                payload_path = tf.name
            tmp_out = f"{file_path}.docai_tmp_{uuid.uuid4().hex[:6]}.pdf"
            try:
                res = _run_pdf_helper(["create", tmp_out, payload_path])
                os.replace(tmp_out, file_path)
                changes.append(f"Created PDF with {res.get('total_pages', 1)} page(s)")
            finally:
                if os.path.exists(payload_path):
                    os.remove(payload_path)
                if os.path.exists(tmp_out):
                    os.remove(tmp_out)

        elif op == "replace_text":
            old_t = str(act.get("old_text") or "")
            new_t = str(act.get("new_text") if act.get("new_text") is not None else "")
            page_num = act.get("page_number") or 0
            if not old_t:
                raise ValueError("replace_text requires old_text")
            tmp_out = f"{file_path}.docai_tmp_{uuid.uuid4().hex[:6]}.pdf"
            try:
                res = _run_pdf_helper(["replace", file_path, tmp_out, old_t, new_t, str(page_num)])
                os.replace(tmp_out, file_path)
                changes.append(
                    f"Replaced '{old_t}' -> '{new_t}' ({res.get('replacements', 1)} match(es) on page(s) {res.get('pages_modified', [])})"
                )
            finally:
                if os.path.exists(tmp_out):
                    os.remove(tmp_out)

        elif op == "add_annotation":
            page_num = act.get("page_number") or 1
            note = str(act.get("note") or act.get("text") or act.get("content") or "").strip()
            if not note:
                raise ValueError("add_annotation requires note/text")
            tmp_out = f"{file_path}.docai_tmp_{uuid.uuid4().hex[:6]}.pdf"
            try:
                _run_pdf_helper(["annotate", file_path, tmp_out, str(page_num), note])
                os.replace(tmp_out, file_path)
                changes.append(f"Added note annotation on Page {page_num}: '{note}'")
            finally:
                if os.path.exists(tmp_out):
                    os.remove(tmp_out)

        elif op == "append_page":
            payload = {
                "heading": act.get("heading") or act.get("title") or "",
                "content": act.get("content") or act.get("text") or "",
            }
            if not payload["heading"] and not payload["content"]:
                raise ValueError("append_page requires heading or content")
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
                json.dump(payload, tf)
                payload_path = tf.name
            tmp_out = f"{file_path}.docai_tmp_{uuid.uuid4().hex[:6]}.pdf"
            try:
                res = _run_pdf_helper(["append-page", file_path, tmp_out, payload_path])
                os.replace(tmp_out, file_path)
                changes.append(f"Appended {res.get('pages_added', 1)} page(s) (total: {res.get('total_pages')})")
            finally:
                if os.path.exists(payload_path):
                    os.remove(payload_path)
                if os.path.exists(tmp_out):
                    os.remove(tmp_out)

        elif op == "delete_pages":
            pages_to_del = act.get("pages") or ([act["page_number"]] if act.get("page_number") else [])
            del_set = {_coerce_int(p) for p in pages_to_del if _coerce_int(p)}
            if not del_set:
                raise ValueError("delete_pages requires page_number or pages list")
            reader = PdfReader(file_path)
            if len(del_set) >= len(reader.pages):
                raise ValueError("Cannot delete all pages from a PDF.")
            writer = PdfWriter()
            for idx, page in enumerate(reader.pages, start=1):
                if idx not in del_set:
                    writer.add_page(page)
            _atomic_write_pdf_writer(writer, file_path)
            changes.append(f"Deleted page(s): {sorted(del_set)}")

        elif op == "rotate_pages":
            angle = act.get("angle") or 90
            pages_to_rot = act.get("pages") or ([act["page_number"]] if act.get("page_number") else [])
            rot_set = {_coerce_int(p) for p in pages_to_rot if _coerce_int(p)}
            reader = PdfReader(file_path)
            writer = PdfWriter()
            for idx, page in enumerate(reader.pages, start=1):
                if not rot_set or idx in rot_set:
                    page.rotate(angle)
                writer.add_page(page)
            _atomic_write_pdf_writer(writer, file_path)
            changes.append(f"Rotated page(s) {sorted(rot_set) if rot_set else 'all'} by {angle}°")

        elif op == "reorder_pages":
            order = [_coerce_int(p) for p in (act.get("order") or []) if _coerce_int(p)]
            reader = PdfReader(file_path)
            if not order or any(p < 1 or p > len(reader.pages) for p in order):
                raise ValueError(f"Invalid page order {order} for {len(reader.pages)}-page PDF")
            writer = PdfWriter()
            for p in order:
                writer.add_page(reader.pages[p - 1])
            _atomic_write_pdf_writer(writer, file_path)
            changes.append(f"Reordered pages to {order}")

        elif op == "update_metadata":
            reader = PdfReader(file_path)
            writer = PdfWriter()
            for page in reader.pages:
                writer.add_page(page)
            meta = dict(reader.metadata or {})
            if act.get("title"):
                meta["/Title"] = str(act["title"])
            if act.get("author"):
                meta["/Author"] = str(act["author"])
            if act.get("subject"):
                meta["/Subject"] = str(act["subject"])
            writer.add_metadata(meta)
            _atomic_write_pdf_writer(writer, file_path)
            changes.append("Updated PDF metadata")

        else:
            raise ValueError(f"Unsupported PDF edit operation: '{op}'")

    return changes


def _apply_xlsx_actions(file_path: str, actions: List[Dict[str, Any]]) -> List[str]:
    changes: List[str] = []
    has_create = any(a.get("op") == "create_spreadsheet" for a in actions)
    if has_create:
        sheets: List[Dict[str, Any]] = []
    else:
        sheets = _read_xlsx_sheets(file_path) if os.path.isfile(file_path) else [{"name": "Sheet1", "rows": []}]

    def _pick_sheet(spec: Any) -> Dict[str, Any]:
        if not sheets:
            sheets.append({"name": "Sheet1", "rows": []})
        if isinstance(spec, int) and 1 <= spec <= len(sheets):
            return sheets[spec - 1]
        s_str = str(spec or "").strip()
        if s_str:
            for sh in sheets:
                if sh["name"].lower() == s_str.lower():
                    return sh
            try:
                idx = int(s_str)
                if 1 <= idx <= len(sheets):
                    return sheets[idx - 1]
            except Exception:
                pass
        return sheets[0]

    for act in actions:
        op = act.get("op", "")
        if op == "create_spreadsheet":
            spec_sheets = act.get("sheets")
            if isinstance(spec_sheets, list) and spec_sheets:
                for idx, sspec in enumerate(spec_sheets, start=1):
                    if not isinstance(sspec, dict):
                        continue
                    sname = str(sspec.get("name") or sspec.get("title") or f"Sheet{idx}")
                    rows: List[List[str]] = []
                    hdrs = sspec.get("headers")
                    if isinstance(hdrs, list) and hdrs:
                        rows.append([str(h) for h in hdrs])
                    for r in (sspec.get("rows") or []):
                        if isinstance(r, list):
                            rows.append([str(c) for c in r])
                    sheets.append({"name": sname, "rows": rows})
            else:
                sname = str(act.get("sheet") or act.get("sheet_name") or act.get("title") or "Sheet1")
                rows = []
                hdrs = act.get("headers")
                if isinstance(hdrs, list) and hdrs:
                    rows.append([str(h) for h in hdrs])
                for r in (act.get("rows") or []):
                    if isinstance(r, list):
                        rows.append([str(c) for c in r])
                sheets.append({"name": sname, "rows": rows or [[""]]})
            changes.append(f"Created spreadsheet with {len(sheets)} sheet(s)")

        elif op == "edit_cell":
            sh = _pick_sheet(act.get("sheet") or act.get("sheet_name"))
            if act.get("cell"):
                r_num, c_num = _parse_cell_ref(str(act["cell"]))
            else:
                r_num = _coerce_int(act.get("row"), 1) or 1
                c_num = _coerce_int(act.get("col") or act.get("column"), 1) or 1
            if r_num < 1 or c_num < 1:
                raise ValueError(f"Spreadsheet indices must be >= 1 (got row={r_num}, col={c_num})")
            new_val = act.get("value") if act.get("value") is not None else (
                act.get("new_text") if act.get("new_text") is not None else act.get("text", "")
            )
            while len(sh["rows"]) < r_num:
                sh["rows"].append([])
            while len(sh["rows"][r_num - 1]) < c_num:
                sh["rows"][r_num - 1].append("")
            sh["rows"][r_num - 1][c_num - 1] = str(new_val)
            changes.append(f"Updated {sh['name']} ({r_num}, {c_num}) -> '{new_val}'")

        elif op == "append_row":
            sh = _pick_sheet(act.get("sheet") or act.get("sheet_name"))
            vals = act.get("values") or act.get("row") or act.get("cells") or []
            if not isinstance(vals, list):
                vals = [vals]
            sh["rows"].append([str(v) for v in vals])
            changes.append(f"Appended row to {sh['name']}")

        elif op == "replace_text":
            old_t = str(act.get("old_text") or "")
            new_t = str(act.get("new_text") if act.get("new_text") is not None else "")
            if not old_t:
                raise ValueError("replace_text requires old_text")
            hits = 0
            target_sh_spec = act.get("sheet") or act.get("sheet_name")
            target_sheets = [_pick_sheet(target_sh_spec)] if target_sh_spec else sheets
            for sh in target_sheets:
                for r_i, row in enumerate(sh["rows"]):
                    for c_i, cell_val in enumerate(row):
                        s_val = str(cell_val)
                        if old_t in s_val:
                            row[c_i] = s_val.replace(old_t, new_t)
                            hits += 1
            if hits == 0:
                raise ValueError(f"Text '{old_t}' not found in spreadsheet.")
            changes.append(f"Replaced '{old_t}' -> '{new_t}' ({hits} cell(s))")

        else:
            raise ValueError(f"Unsupported spreadsheet operation: '{op}'")

    _write_xlsx_sheets(file_path, sheets)
    return changes


def _apply_text_actions(file_path: str, actions: List[Dict[str, Any]]) -> List[str]:
    changes: List[str] = []
    ext = os.path.splitext(file_path)[1].lower()
    content = ""
    if os.path.isfile(file_path):
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()

    for act in actions:
        op = act.get("op", "")
        if op == "create_file" or op == "rewrite_file":
            content = str(act.get("content") or act.get("new_text") or act.get("text") or "")
            verb = "Created" if op == "create_file" else "Rewrote"
            changes.append(f"{verb} {os.path.basename(file_path)}")
        elif op == "replace_text":
            old_t = str(act.get("old_text") or "")
            new_t = str(act.get("new_text") if act.get("new_text") is not None else "")
            if not old_t:
                raise ValueError("replace_text requires old_text")
            if old_t in content:
                cnt = content.count(old_t)
                content = content.replace(old_t, new_t)
            else:
                content, cnt = re.subn(re.escape(old_t), lambda _m: new_t, content, flags=re.IGNORECASE)
            if cnt == 0:
                raise ValueError(f"Text '{old_t}' not found in file.")
            changes.append(f"Replaced '{old_t}' -> '{new_t}' ({cnt} occurrence(s))")
        elif op == "append_text":
            extra = str(act.get("content") or act.get("text") or act.get("new_text") or "")
            if content and not content.endswith("\n"):
                content += "\n"
            content += extra + "\n"
            changes.append("Appended text to file")
        elif ext == ".csv" and op in ("edit_cell", "append_row"):
            rows = list(csv.reader(io.StringIO(content)))
            if op == "edit_cell":
                r_num = _coerce_int(act.get("row"), 1) or 1
                c_num = _coerce_int(act.get("col") or act.get("column"), 1) or 1
                new_val = str(act.get("value") if act.get("value") is not None else act.get("new_text", ""))
                while len(rows) < r_num:
                    rows.append([])
                while len(rows[r_num - 1]) < c_num:
                    rows[r_num - 1].append("")
                rows[r_num - 1][c_num - 1] = new_val
                changes.append(f"Updated CSV cell ({r_num}, {c_num}) -> '{new_val}'")
            else:
                vals = act.get("values") or act.get("row") or []
                rows.append([str(v) for v in (vals if isinstance(vals, list) else [vals])])
                changes.append("Appended CSV row")
            buf = io.StringIO()
            csv.writer(buf).writerows(rows)
            content = buf.getvalue()
        else:
            raise ValueError(f"Unsupported text edit operation: '{op}'")

    os.makedirs(os.path.dirname(os.path.abspath(file_path)) or ".", exist_ok=True)
    _atomic_write_text(content, file_path)
    return changes


def _build_diff_preview(before_text: str, after_text: str, max_lines: int = 30) -> str:
    diff_lines = list(
        difflib.unified_diff(
            before_text.splitlines(),
            after_text.splitlines(),
            fromfile="before",
            tofile="after",
            lineterm="",
            n=2,
        )
    )
    if not diff_lines:
        return "(Binary/metadata updated; text unchanged)"
    if len(diff_lines) > max_lines:
        diff_lines = diff_lines[:max_lines] + ["... (diff truncated) ..."]
    return "\n".join(diff_lines)


def apply_actions(
    file_path: str,
    raw_actions: List[Dict[str, Any]],
    vector_store: LocalVectorStore,
    index_in_store: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Validates, backs up, applies direct edits to a local file on disk,
    selectively re-indexes it ONLY if already attached (or index_in_store=True),
    and records the edit in edit_history.
    """
    abs_path = os.path.abspath(file_path)
    ext = os.path.splitext(abs_path)[1].lower()
    actions = [_normalize_action(a) for a in raw_actions if isinstance(a, dict)]
    if not actions:
        return {"ok": False, "error": "No valid edit actions were generated."}

    existed_before = os.path.isfile(abs_path)
    is_create_op = any(
        a.get("op") in ("create_presentation", "create_document", "create_pdf", "create_spreadsheet", "create_file")
        for a in actions
    )
    if not existed_before and not is_create_op:
        return {"ok": False, "error": f"Target file does not exist: {abs_path}"}

    before_text = ""
    backup_path = "__CREATED__"
    if existed_before:
        before_struct = get_document_structure(abs_path)
        before_text = format_structure_for_llm(before_struct, max_chars=25000)
        backup_path = create_backup(abs_path)

    try:
        if ext == ".pptx":
            changes = _apply_pptx_actions(abs_path, actions)
        elif ext == ".docx":
            changes = _apply_docx_actions(abs_path, actions)
        elif ext == ".pdf":
            changes = _apply_pdf_actions(abs_path, actions)
        elif ext == ".xlsx":
            changes = _apply_xlsx_actions(abs_path, actions)
        else:
            changes = _apply_text_actions(abs_path, actions)
    except Exception as exc:
        if existed_before and os.path.isfile(backup_path):
            shutil.copy2(backup_path, abs_path)
        return {"ok": False, "error": str(exc)}

    after_struct = get_document_structure(abs_path)
    after_text = format_structure_for_llm(after_struct, max_chars=25000)
    diff_preview = _build_diff_preview(before_text, after_text)

    if index_in_store is None:
        already_attached = any(d.get("file_path") == abs_path for d in vector_store.get_documents())
        should_index = already_attached
    else:
        should_index = bool(index_in_store)

    if should_index:
        vector_store.index_file(abs_path)

    edit_id = uuid.uuid4().hex[:12]
    summary = "; ".join(changes)
    op_names = ",".join(dict.fromkeys(a.get("op", "edit") for a in actions))
    vector_store.record_edit(
        edit_id=edit_id,
        file_path=abs_path,
        source=os.path.basename(abs_path),
        backup_path=backup_path,
        operation=op_names,
        summary=summary,
        diff_preview=diff_preview,
    )

    return {
        "ok": True,
        "file_path": abs_path,
        "source": os.path.basename(abs_path),
        "edit_id": edit_id,
        "backup_path": backup_path,
        "changes": changes,
        "summary": summary,
        "diff_preview": diff_preview,
        "structure": after_struct,
    }
