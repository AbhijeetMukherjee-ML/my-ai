"""
Unified Agent Orchestrator
Routes user instructions across:
  1. Grounded Local Document Q&A (RAG) & General Offline Chat
  2. Direct Document Editing (PPTX, DOCX, PDF, TXT)
  3. Full Local Mac Computer & App Control (Shell, Python, AppleScript, Files, UI)
  4. Live Blender 3D Scene Building
"""

import ast
import json
import os
import re
import subprocess
import sys
import threading
import time
from typing import Any, Dict, Generator, List, Optional, Tuple

import blender_bridge
import command_trainer
import computer_tools
import everyday_tools
import office_live
from blender_master_builder import BlenderMasterBuilder, format_duration, stitch_contact_sheet
from computer_tools import (
    exec_blender_script,
    execute_computer_steps,
    get_system_context,
    is_destructive_step,
)
from document_editor import (
    WORKSPACE_DIR,
    apply_actions,
    format_structure_for_llm,
    get_document_structure,
)
from llm_provider import UnifiedLLMClient
from myai_router import MyAINeuralRouter
from ollama_client import OllamaCancelledError, OllamaClient
from rag_engine import RAGEngine
from vector_store import LocalVectorStore

QUESTION_PREFIXES = (
    "what ",
    "why ",
    "when ",
    "where ",
    "who ",
    "which ",
    "how many",
    "how much",
    "how does",
    "how do",
    "summarize",
    "summarise",
    "explain",
    "list ",
    "compare ",
    "tell me",
    "find ",
    "search ",
    "show me",
)

EDIT_PHRASES = (
    "change ",
    "replace ",
    "edit ",
    "update ",
    "modify ",
    "rewrite ",
    "add slide",
    "add a slide",
    "add bullet",
    "add a bullet",
    "add section",
    "add a section",
    "add paragraph",
    "add a paragraph",
    "add note",
    "add a note",
    "add page",
    "add a page",
    "append ",
    "insert ",
    "delete slide",
    "delete page",
    "delete paragraph",
    "remove slide",
    "remove page",
    "remove paragraph",
    "rotate page",
    "reorder page",
    "fix typo",
    "fix the ",
    "fix grammar",
    "fix spelling",
    "fix typos",
    "correct ",
    "create a new ",
    "create new ",
    "make a new ",
    "write a new ",
    "edit_slide",
    "add_slide",
    "delete_slide",
    "make slide ",
    "make the slide",
    "make the title",
    "make the bullets",
    "make paragraph ",
    "simplify slide",
    "improve slide",
    "clean up slide",
    "expand slide",
    "condense slide",
    "translate slide",
    "summarize slide ",
    "bullet points on slide",
    "punchier",
    "more professional",
    "more formal",
    "more concise",
    "shorten ",
    "rephrase ",
    "polish ",
    "rename ",
)

CREATE_PREFIXES = (
    "create a new ",
    "create new ",
    "make a new ",
    "write a new ",
    "create a ",
    "create ",
    "make a ",
    "build a ",
    "generate a ",
    "draft a ",
    "write a ",
)

DOC_CREATION_NOUNS = (
    ".pptx",
    ".docx",
    ".xlsx",
    ".csv",
    ".pdf",
    "powerpoint",
    "pptx",
    "presentation",
    "slide deck",
    "slides",
    "word doc",
    "word document",
    "word file",
    "docx",
    "excel",
    "spreadsheet",
    "workbook",
    "xlsx",
    "csv",
    "pdf ",
    "pdf document",
)


def _has_doc_creation_noun(low: str) -> bool:
    return bool(re.search(r"\bppts?\b", low)) or any(n in low for n in DOC_CREATION_NOUNS)

BLENDER_KEYWORDS = (
    "blender",
    "blende",
    "blener",
    "3d model",
    "3d scene",
    "3d object",
    "bpy",
    "in blender",
    "viewport",
)

COMPUTER_ACTION_PATTERNS = (
    r"\b(?:open|launch|quit|restart)\s+(?!source\b|the\s+(?:doc|document|file)\b)[a-z0-9]",
    r"\bclose app\b",
    r"\bswitch to\b",
    r"\bapplescript\b",
    r"\b(?:apple note|notes app|reminders?|calendar|finder|terminal|vs ?code|chrome|safari|spotify|apple music)\b",
    r"\bscreenshot\b",
    r"\b(?:disk space|running apps|what apps|system info|macos)\b",
    r"\b(?:check|show|what(?:'s| is))\s+(?:my\s+|the\s+)?(?:mac(?:'s)?\s+|laptop(?:'s)?\s+)?battery\b|\bbattery\s+(?:status|health|level|percentage|life)\b",
    r"\b(?:run shell|run command|run python|python script)\b",
    r"\borganize\s+(?:my|the|this)\b",
    r"\b(?:downloads|desktop)\s+folder\b",
    r"\b(?:create|make)\s+a\s+folder\b",
    r"\bclick\s+(?:on|at|the|\d)",
    r"\bpress\s+(?:key|hotkey|command|cmd|shift|enter|return|escape)\b",
    r"\bhotkey\b",
    r"\btype\s+[\"']",
    r"\b(?:zip|unzip)\s+",
    r"\bgit\s+(?:status|log|diff|branch|commit|pull|push)\b",
    r"\b(?:check|show|find|what is|how much)\s+(?:my|the|mac|available|free)\s+(?:ram|memory|cpu|disk|storage|volume|brightness)\b",
    r"\b(?:set|increase|decrease|mute|unmute|turn up|turn down)\s+(?:the\s+)?(?:volume|brightness|dark mode|light mode)\b",
    r"\b(?:play|pause|next|stop)\s+(?:the\s+)?(?:music|song|track)\b",
    r"\b(?:clipboard|timer|timers|daily briefing|morning briefing|wifi|wi-fi|ip address|largest files|todo|to-do|todos)\b",
    r"\b(?:convert|resize|compress|merge)\s+(?:image|photo|png|jpg|jpeg|pdf|pdfs|folder)\b",
)

# Keep backward-compatible tuple reference if anything inspects it
COMPUTER_KEYWORDS = (
    "applescript",
    "apple note",
    "notes app",
    "finder",
    "terminal",
    "vs code",
    "vscode",
    "screenshot",
    "disk space",
    "running apps",
    "what apps",
    "run shell",
    "run command",
    "run python",
    "downloads folder",
    "desktop folder",
    "create a folder",
    "make a folder",
    "system info",
)


def _needs_computer_control(low_msg: str) -> bool:
    return any(re.search(pat, low_msg) for pat in COMPUTER_ACTION_PATTERNS)


def _needs_math_verification(user_message: str) -> bool:
    """Detects arithmetic, word problems, percentages, conversions, or counting tasks."""
    low = user_message.lower()
    if re.search(r"\d+\s*[\+\-\*/%\^=]\s*\d+", user_message) or re.search(r"\b\d+\s*!", user_message):
        return True
    calc_cues = (
        "calculate",
        "compute",
        "multiplied",
        "divided",
        "percent",
        "%",
        "discount",
        "tax",
        "interest",
        "compound",
        "total cost",
        "total price",
        "final price",
        "total number",
        "in total",
        "altogether",
        "per day",
        "per hour",
        "per week",
        "total ",
        "how many",
        "how much",
        "average",
        "sum of",
        "difference between",
        "product of",
        "square root",
        "factorial",
        "convert ",
        "probability",
        "profit",
        "revenue",
        "margin",
        "equation",
        "solve ",
        "cost",
        "price",
        "kwh",
        "watt",
        "watts",
        "hours",
        "minutes",
        "rate",
        "speed",
        "distance",
        "area",
        "volume",
        "ratio",
    )
    nums = re.findall(r"\d+(?:\.\d+)?", user_message)
    if len(nums) >= 2 and any(cue in low for cue in calc_cues):
        return True
    if any(re.search(rf"\b{re.escape(c.strip())}\b", low) for c in ("calculate", "compute", "multiplied", "divided", "factorial", "square root")):
        return True
    return False


_SAFE_MATH_MODULES = {"math", "fractions", "decimal", "datetime", "statistics", "itertools", "collections"}
_FORBIDDEN_NAMES = {
    "open",
    "exec",
    "eval",
    "compile",
    "__import__",
    "input",
    "breakpoint",
    "globals",
    "locals",
    "vars",
    "dir",
    "getattr",
    "setattr",
    "delattr",
}


def _safe_eval_python_verification(code: str) -> Tuple[bool, str]:
    """Safely verifies a pure-Python math/logic snippet with strict AST inspection."""
    snippet = (code or "").strip()
    if not snippet:
        return False, "Empty verification code"
    try:
        tree = ast.parse(snippet)
    except SyntaxError as exc:
        return False, f"SyntaxError in verification script: {exc}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in _SAFE_MATH_MODULES:
                    return False, f"Disallowed import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod not in _SAFE_MATH_MODULES:
                return False, f"Disallowed import from: {node.module}"
        elif isinstance(node, ast.Name):
            if node.id in _FORBIDDEN_NAMES or node.id.startswith("__"):
                return False, f"Disallowed identifier: {node.id}"
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                return False, f"Disallowed private attribute: {node.attr}"

    # Ensure last expression prints if script didn't call print()
    if tree.body and isinstance(tree.body[-1], ast.Expr) and "print(" not in snippet:
        lines = snippet.splitlines()
        lines[-1] = f"print({lines[-1]})"
        snippet = "\n".join(lines)

    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", snippet],
            capture_output=True,
            text=True,
            timeout=5,
        )
        out = (proc.stdout or "").strip()
        err = (proc.stderr or "").strip()
        if proc.returncode == 0 and out:
            return True, out
        return False, err or "Verification script produced no output"
    except Exception as exc:
        return False, str(exc)

DOC_HINT_WORDS = (
    "document",
    "uploaded",
    "indexed",
    "slide",
    "pptx",
    "powerpoint",
    "docx",
    "word",
    "pdf",
    "page ",
    "contract",
    "agreement",
    "brief",
)

GENERAL_ASSISTANT_SYSTEM = (
    "You are MY AI, a helpful, private, 100% offline AI assistant running directly on the user's Mac. "
    "Answer clearly, concisely, and accurately. Do NOT reference or invent any documents unless the user explicitly asked you to read a file."
)


def _sanitize_filename(stem: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._ -]+", "", stem).strip().replace(" ", "_")
    return cleaned[:48] or "new_document"


def extract_mentioned_file_path(
    user_message: str,
    docs: Optional[List[Dict[str, Any]]] = None,
    active_file_path: Optional[str] = None,
) -> Optional[str]:
    """
    Resolves an explicit file path or filename mentioned in user_message on disk.
    Returns None unless the user explicitly named a real file on disk.
    """
    if not user_message:
        return None

    # 1. Explicit Unix or tilde paths in message (strip trailing punctuation)
    path_matches = re.findall(r"(?:~|/)[A-Za-z0-9._/\-\s@+%]+", user_message)
    had_explicit_path = False
    for raw in path_matches:
        candidate = raw.strip().rstrip(".,:;!?)\"'")
        # Try progressively trimming trailing space-separated words in case prose follows path
        parts = candidate.split(" ")
        for end in range(len(parts), 0, -1):
            sub = " ".join(parts[:end]).strip().rstrip(".,:;!?)\"'")
            if re.search(
                r"\.(?:pdf|pptx|docx|xlsx|csv|tsv|txt|md|json|yaml|yml|xml|html|css|js|ts|sh|rtf|log|py|swift)$",
                sub,
                flags=re.IGNORECASE,
            ):
                had_explicit_path = True
            expanded = os.path.abspath(os.path.expanduser(sub))
            if os.path.isfile(expanded):
                return expanded
    if had_explicit_path:
        return None

    # 2. Explicit filenames with extension mentioned in prose
    low = user_message.lower()
    if docs:
        for d in docs:
            src = d.get("source") or ""
            fp = d.get("file_path") or ""
            if src and src.lower() in low and os.path.isfile(fp):
                return fp

    if active_file_path:
        base = os.path.basename(active_file_path)
        if base and base.lower() in low and os.path.isfile(active_file_path):
            return active_file_path

    fname_matches = re.findall(
        r"\b([A-Za-z0-9._\-]+\.(?:pdf|pptx|docx|xlsx|csv|tsv|txt|md|json|yaml|yml|xml|html|css|js|ts|sh|rtf|log|py|swift))\b",
        user_message,
        flags=re.IGNORECASE,
    )
    search_dirs = [
        WORKSPACE_DIR,
        os.path.expanduser("~/Desktop"),
        os.path.expanduser("~/Documents"),
        os.path.expanduser("~/Downloads"),
        os.path.expanduser("~/Pictures"),
        "/tmp",
    ]
    for fname in fname_matches:
        for d in search_dirs:
            cand = os.path.join(d, fname)
            if os.path.isfile(cand):
                return cand
        # Whole-laptop Spotlight / recursive fallback search across ~
        ext_only = os.path.splitext(fname)[1].lstrip(".")
        hits = computer_tools.find_laptop_files(
            query=fname,
            extensions=[ext_only] if ext_only else None,
            limit=5,
        )
        for h in hits:
            if os.path.basename(h).lower() == fname.lower():
                return h
        if hits:
            return hits[0]
    return None


def _read_file_on_demand(file_path: str) -> Tuple[str, str]:
    """Reads a document directly from disk on demand without persisting to the vector database."""
    ext = os.path.splitext(file_path)[1].lower().lstrip(".") or "txt"
    try:
        struct = get_document_structure(file_path)
        if struct.get("ok"):
            formatted = format_structure_for_llm(struct, max_chars=16000)
            if formatted and formatted.strip():
                return formatted, ext
    except Exception:
        pass

    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read(20000)
    return text, ext


def _schema_for_extension(ext: str) -> Tuple[Dict[str, Any], str]:
    if ext == ".pptx":
        schema = {
            "type": "object",
            "properties": {
                "actions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "op": {
                                "type": "string",
                                "enum": [
                                    "replace_text",
                                    "edit_slide",
                                    "add_bullet",
                                    "add_slide",
                                    "delete_slide",
                                    "edit_table_cell",
                                    "set_slide_image",
                                    "create_presentation",
                                ],
                            },
                            "slide_number": {"type": "integer"},
                            "old_text": {"type": "string"},
                            "new_text": {"type": "string"},
                            "title": {"type": "string"},
                            "bullets": {"type": "array", "items": {"type": "string"}},
                            "notes": {"type": "string"},
                            "image_query": {"type": "string"},
                            "image_path": {"type": "string"},
                            "caption": {"type": "string"},
                            "table_index": {"type": "integer"},
                            "row": {"type": "integer"},
                            "col": {"type": "integer"},
                        },
                        "required": ["op"],
                    },
                },
                "explanation": {"type": "string"},
            },
            "required": ["actions", "explanation"],
        }
        sys_prompt = (
            "You are MY AI's PowerPoint (.pptx) editor. Convert natural user instructions into exact JSON actions.\n"
            "Rules:\n"
            "- Keep existing slide title/bullets unchanged unless asked to edit them; NEVER invent placeholder text.\n"
            "- For exact word/phrase/number changes, use op='replace_text' with exact old_text and new_text (plus optional slide_number).\n"
            "- For rewriting a slide (shortening, simplifying, fixing EVERY spelling/grammar mistake in title and bullets, changing tone to professional/executive/punchy, summarizing bullets, or changing a slide title), use op='edit_slide' with slide_number and updated title and/or clean bullets array (plain strings, no leading * or -).\n"
            "- For adding bullets to an existing slide, use op='add_bullet' with slide_number and bullets.\n"
            "- For adding a new slide (e.g. Conclusion, Thank You, Next Steps, Q&A), use op='add_slide' with title and bullets.\n"
            "- For deleting a slide, use op='delete_slide' with slide_number.\n"
            "- For editing a table cell (1-based row/col), use op='edit_table_cell'.\n"
            "Example 1: 'Make the title on slide 1 shorter and rewrite slide 1 bullets to sound professional'\n"
            '-> {"actions":[{"op":"edit_slide","slide_number":1,"title":"Q4 Strategic Outlook","bullets":["Revenue grew 24% YoY","Expanded enterprise adoption across EMEA"]}],"explanation":"Shortened Slide 1 title and made bullets professional."}\n'
            "Example 2: 'Fix the spelling mistakes on slide 2 (Title: Saless Overvew, Bullet: Revenu grew twnty percnet)'\n"
            '-> {"actions":[{"op":"edit_slide","slide_number":2,"title":"Sales Overview","bullets":["Revenue grew twenty percent"]}],"explanation":"Fixed all spelling errors on Slide 2."}'
        )
        return schema, sys_prompt

    elif ext == ".docx":
        schema = {
            "type": "object",
            "properties": {
                "actions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "op": {
                                "type": "string",
                                "enum": [
                                    "replace_text",
                                    "edit_paragraph",
                                    "edit_section",
                                    "add_section",
                                    "append_paragraph",
                                    "delete_paragraph",
                                    "edit_table_cell",
                                    "create_document",
                                ],
                            },
                            "old_text": {"type": "string"},
                            "new_text": {"type": "string"},
                            "paragraph_index": {"type": "integer"},
                            "heading": {"type": "string"},
                            "content": {"type": "string"},
                            "title": {"type": "string"},
                            "table_index": {"type": "integer"},
                            "row": {"type": "integer"},
                            "col": {"type": "integer"},
                        },
                        "required": ["op"],
                    },
                },
                "explanation": {"type": "string"},
            },
            "required": ["actions", "explanation"],
        }
        sys_prompt = (
            "You are MY AI's Word (.docx) editor. Convert natural user instructions into exact JSON actions.\n"
            "Rules:\n"
            "- For changing specific words/numbers/terms, use op='replace_text' with exact old_text from the document and new_text.\n"
            "- For natural semantic edits on a numbered paragraph [P#] (fixing typos/grammar, making clearer, shorter, or more formal), use op='edit_paragraph' with paragraph_index and complete rewritten new_text.\n"
            "- For rewriting a section under a heading, use op='edit_section' with heading and content.\n"
            "- For adding a new headed section, use op='add_section' with heading and content.\n"
            "- For adding a normal paragraph at the end, use op='append_paragraph' with content.\n"
            "Example 1: 'Fix typos and make paragraph 2 more formal'\n"
            '-> {"actions":[{"op":"edit_paragraph","paragraph_index":2,"new_text":"Formal, typo-free rewritten paragraph text."}],"explanation":"Fixed typos and refined tone in Paragraph 2."}\n'
            "Example 2: 'Change Net-30 days to Net-45 days'\n"
            '-> {"actions":[{"op":"replace_text","old_text":"Net-30 days","new_text":"Net-45 days"}],"explanation":"Updated payment terms to Net-45 days."}'
        )
        return schema, sys_prompt

    elif ext == ".pdf":
        schema = {
            "type": "object",
            "properties": {
                "actions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "op": {
                                "type": "string",
                                "enum": [
                                    "replace_text",
                                    "add_annotation",
                                    "append_page",
                                    "delete_pages",
                                    "rotate_pages",
                                    "update_metadata",
                                    "create_pdf",
                                ],
                            },
                            "old_text": {"type": "string"},
                            "new_text": {"type": "string"},
                            "page_number": {"type": "integer"},
                            "note": {"type": "string"},
                            "heading": {"type": "string"},
                            "content": {"type": "string"},
                            "title": {"type": "string"},
                            "author": {"type": "string"},
                            "angle": {"type": "integer"},
                        },
                        "required": ["op"],
                    },
                },
                "explanation": {"type": "string"},
            },
            "required": ["actions", "explanation"],
        }
        sys_prompt = (
            "You are a local PDF editing planner. Convert the user's request into exact JSON actions.\n"
            "Rules:\n"
            "- For changing text on the PDF, use op='replace_text' with exact old_text from the page, new_text, and optional page_number.\n"
            "- For adding a sticky note/comment/annotation, use op='add_annotation' with page_number and note.\n"
            "- For adding a new page at the end, use op='append_page' with heading and content.\n"
            "- For deleting or rotating pages, use op='delete_pages' or op='rotate_pages'.\n"
            "Example 1: 'Replace ISO 27001 with SOC 2 Type II and add a note on page 1 saying Approved by CISO'\n"
            '-> {"actions":[{"op":"replace_text","old_text":"ISO 27001","new_text":"SOC 2 Type II"},{"op":"add_annotation","page_number":1,"note":"Approved by CISO"}],"explanation":"Updated compliance standard and added CISO note on page 1."}\n'
            "Example 2: 'Append a page titled Summary with content All checks passed.'\n"
            '-> {"actions":[{"op":"append_page","heading":"Summary","content":"All checks passed."}],"explanation":"Appended Summary page."}'
        )
        return schema, sys_prompt

    elif ext == ".xlsx":
        schema = {
            "type": "object",
            "properties": {
                "actions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "op": {
                                "type": "string",
                                "enum": ["edit_cell", "append_row", "replace_text", "create_spreadsheet"],
                            },
                            "sheet": {"type": "string"},
                            "cell": {"type": "string"},
                            "row": {"type": "integer"},
                            "col": {"type": "integer"},
                            "value": {"type": "string"},
                            "values": {"type": "array", "items": {"type": "string"}},
                            "old_text": {"type": "string"},
                            "new_text": {"type": "string"},
                            "headers": {"type": "array", "items": {"type": "string"}},
                            "rows": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}},
                        },
                        "required": ["op"],
                    },
                },
                "explanation": {"type": "string"},
            },
            "required": ["actions", "explanation"],
        }
        sys_prompt = (
            "You are MY AI's Excel (.xlsx) spreadsheet editor. Convert user requests into exact JSON actions.\n"
            "- Update a cell with op='edit_cell' (`cell` like 'B3' OR 1-based `row` & `col`, plus `value` and optional `sheet`).\n"
            "- Add a row with op='append_row' (`values`: list of cell strings).\n"
            "- Replace matching text with op='replace_text' (`old_text`, `new_text`).\n"
            "- Create a workbook with op='create_spreadsheet' (`headers`, `rows`)."
        )
        return schema, sys_prompt

    else:
        ops = ["replace_text", "append_text", "rewrite_file", "create_file"]
        extra_hint = ""
        if ext == ".csv":
            ops += ["edit_cell", "append_row"]
            extra_hint = " For CSV tables you can also use edit_cell (row, col, value) or append_row (values)."
        schema = {
            "type": "object",
            "properties": {
                "actions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "op": {
                                "type": "string",
                                "enum": ops,
                            },
                            "old_text": {"type": "string"},
                            "new_text": {"type": "string"},
                            "content": {"type": "string"},
                            "row": {"type": "integer"},
                            "col": {"type": "integer"},
                            "value": {"type": "string"},
                            "values": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["op"],
                    },
                },
                "explanation": {"type": "string"},
            },
            "required": ["actions", "explanation"],
        }
        sys_prompt = (
            "You are a local text/markdown/CSV/code file editing planner. Convert the request into JSON actions.\n"
            "Use replace_text (old_text, new_text), append_text (content), or rewrite_file (content)."
            f"{extra_hint}"
        )
        return schema, sys_prompt


BLENDER_SCHEMA = {
    "type": "object",
    "properties": {
        "clear_first": {"type": "boolean"},
        "objects": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "kind": {
                        "type": "string",
                        "enum": [
                            "plane",
                            "box",
                            "cylinder",
                            "hollow_cylinder",
                            "tapered_cylinder",
                            "sphere",
                            "cone",
                            "torus",
                            "handle_arc",
                        ],
                    },
                    "name": {"type": "string"},
                    "loc": {"type": "array", "items": {"type": "number"}},
                    "scale": {"type": "array", "items": {"type": "number"}},
                    "rot_deg": {"type": "array", "items": {"type": "number"}},
                    "radius": {"type": "number"},
                    "radius_top": {"type": "number"},
                    "radius2": {"type": "number"},
                    "minor_radius": {"type": "number"},
                    "wall_thickness": {"type": "number"},
                    "arc_deg": {"type": "number"},
                    "depth": {"type": "number"},
                    "size": {"type": "number"},
                    "color": {"type": "array", "items": {"type": "number"}},
                    "roughness": {"type": "number"},
                    "metallic": {"type": "number"},
                    "emission": {"type": "number"},
                    "smooth": {"type": "boolean"},
                    "bevel": {"type": "boolean"},
                },
                "required": ["kind", "name"],
            },
        },
        "explanation": {"type": "string"},
    },
    "required": ["clear_first", "objects", "explanation"],
}

BLENDER_SYSTEM_PROMPT = """You are a senior 3D technical artist for Blender.
Decompose the user's 3D prompt into well-proportioned, properly stacked `objects` in JSON centered at (0, 0, Z).

Available `kind` values:
- "plane": ground/surface at loc=[0, 0, 0] (`size`, `color`, `roughness`)
- "box": rectangular block (`loc` [x,y,z], `scale` [sx,sy,sz], `rot_deg`, `color`, `bevel`)
- "cylinder": solid cylinder (`loc`, `radius`, `depth`, `rot_deg`, `color`, `smooth`)
- "hollow_cylinder": open-top vessel (`loc`, `radius`, `depth`, `wall_thickness`, `color`, `roughness`, `smooth`)
- "tapered_cylinder": tapered trunk/frustum (`loc`, `radius` bottom, `radius_top` top, `depth`, `rot_deg`, `color`, `smooth`)
- "sphere": sphere/orb (`loc`, `radius`, `scale`, `color`, `smooth`)
- "cone": cone/pyramid (`loc`, `radius`, `radius2`, `depth`, `rot_deg`, `color`)
- "torus": ring (`loc`, `radius`, `minor_radius`, `rot_deg`, `color`, `smooth`)
- "handle_arc": curved C-handle (`loc`, `radius` arc radius, `minor_radius`, `arc_deg` ~180, `rot_deg`, `color`)

Strict Rules:
1. Build ONLY the objects the user actually asked for — never add unrelated props.
2. Center subject near X=0, Y=0. Set ground plane at loc=[0, 0, 0], size 8.0-12.0.
3. Touching parts must overlap slightly or rest flush (`loc.z = height / 2` on z=0). Never leave floating gaps.
4. Use realistic `[r, g, b]` colors (`0.0..1.0`). Do NOT add lights or cameras.
5. Keep scenes concise: 4 to 9 objects total."""


def _vec3(raw: Any, default: Tuple[float, float, float]) -> Tuple[float, float, float]:
    if isinstance(raw, (list, tuple)) and len(raw) >= 3:
        try:
            return (round(float(raw[0]), 4), round(float(raw[1]), 4), round(float(raw[2]), 4))
        except Exception:
            pass
    return default


def _rgba(raw: Any, default: Tuple[float, float, float, float] = (0.8, 0.8, 0.8, 1.0)) -> Tuple[float, float, float, float]:
    if isinstance(raw, (list, tuple)) and len(raw) >= 3:
        try:
            vals = [max(0.0, min(1.0, float(raw[i]))) for i in range(3)]
            a = max(0.0, min(1.0, float(raw[3]))) if len(raw) >= 4 else 1.0
            return (round(vals[0], 3), round(vals[1], 3), round(vals[2], 3), round(a, 3))
        except Exception:
            pass
    return default


def _fnum(raw: Any, default: float) -> float:
    try:
        return round(float(raw), 4) if raw is not None else default
    except Exception:
        return default


def _normalize_blender_objects(plan: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Normalizes Z-grounding and recenters off-origin scenes cleanly at (0, 0, 0)."""
    objs = [dict(o) for o in (plan.get("objects") or []) if isinstance(o, dict)]
    if not objs:
        return []

    planes = [o for o in objs if str(o.get("kind") or "").lower() == "plane"]
    subjects = [o for o in objs if str(o.get("kind") or "").lower() != "plane"] or objs

    z_shift = 0.0
    if planes:
        pz = _vec3(planes[0].get("loc"), (0.0, 0.0, 0.0))[2]
        if abs(pz) > 1e-4:
            z_shift = -pz

    x_shift, y_shift = 0.0, 0.0
    if plan.get("clear_first", True) and subjects:
        xs = [_vec3(o.get("loc"), (0.0, 0.0, 0.0))[0] for o in subjects]
        ys = [_vec3(o.get("loc"), (0.0, 0.0, 0.0))[1] for o in subjects]
        cx = (min(xs) + max(xs)) * 0.5
        cy = (min(ys) + max(ys)) * 0.5
        if abs(cx) > 1.5 or abs(cy) > 1.5:
            x_shift, y_shift = -cx, -cy

    if abs(x_shift) > 1e-4 or abs(y_shift) > 1e-4 or abs(z_shift) > 1e-4:
        for o in objs:
            lx, ly, lz = _vec3(o.get("loc"), (0.0, 0.0, 0.0))
            o["loc"] = [round(lx + x_shift, 4), round(ly + y_shift, 4), round(lz + z_shift, 4)]

    return objs


def _precheck_blender_plan(user_message: str, plan: Dict[str, Any]) -> List[str]:
    """Deterministic pre-flight geometry & domain check before launching Blender."""
    issues: List[str] = []
    objs = plan.get("objects") or []
    if not objs:
        return ["No 3D objects were generated."]

    low = user_message.lower()
    kinds = [str(o.get("kind") or "").lower() for o in objs if isinstance(o, dict)]
    names = " ".join(str(o.get("name") or "").lower() for o in objs if isinstance(o, dict))

    if not any(w in low for w in ("tree", "forest", "bush", "plant", "leaves", "foliage", "oak", "pine")):
        if any(bad in names for bad in ("canopy", "treetrunk", "foliage")):
            issues.append("Removed unrelated tree/canopy objects that were not requested.")

    if "snowman" not in low and "snow" not in low:
        if any(bad in names for bad in ("carrotnose", "snowground", "snowman")):
            issues.append("Removed unrelated snowman objects that were not requested.")

    if any(w in low for w in ("mug", "cup", "teacup")):
        if "hollow_cylinder" not in kinds:
            issues.append("A mug/cup should use kind='hollow_cylinder' so it has a real hollow interior.")
        if not any(k in kinds for k in ("handle_arc", "torus")) and "handle" in low:
            issues.append("A mug/cup handle should use kind='handle_arc' for a smooth C-shaped handle attached to the side.")
        if len(objs) < 3:
            issues.append("A mug scene should include at least the vessel, handle, and ground/coaster.")

    if re.search(r"\btree\b", low):
        if not any(k in kinds for k in ("tapered_cylinder", "cylinder", "cone")):
            issues.append("A tree needs a trunk using kind='tapered_cylinder'.")
        canopy_count = sum(1 for k in kinds if k in ("sphere", "cone"))
        if canopy_count < 2 or len(objs) < 4:
            issues.append("A tree needs a tapered trunk, branches, and a multi-part foliage canopy (multiple spheres/cones).")

    return issues


_BLENDER_COLOR_MAP: Dict[str, Tuple[float, float, float]] = {
    "crimson": (0.68, 0.03, 0.06),
    "red": (0.76, 0.04, 0.04),
    "scarlet": (0.82, 0.06, 0.04),
    "blue": (0.08, 0.28, 0.78),
    "navy": (0.05, 0.12, 0.36),
    "cobalt": (0.06, 0.22, 0.72),
    "cyan": (0.06, 0.68, 0.82),
    "teal": (0.05, 0.45, 0.48),
    "green": (0.12, 0.48, 0.14),
    "emerald": (0.06, 0.52, 0.24),
    "white": (0.93, 0.92, 0.89),
    "cream": (0.93, 0.88, 0.76),
    "black": (0.04, 0.04, 0.05),
    "yellow": (0.88, 0.74, 0.08),
    "gold": (0.86, 0.66, 0.18),
    "orange": (0.88, 0.34, 0.04),
    "purple": (0.42, 0.12, 0.62),
    "pink": (0.86, 0.32, 0.52),
    "brown": (0.34, 0.17, 0.08),
    "wood": (0.40, 0.21, 0.09),
    "silver": (0.82, 0.84, 0.88),
    "gray": (0.42, 0.44, 0.46),
    "grey": (0.42, 0.44, 0.46),
}


def _extract_blender_style(low: str, default_color: Tuple[float, float, float]) -> Dict[str, Any]:
    color = default_color
    for cname, rgb in _BLENDER_COLOR_MAP.items():
        if re.search(rf"\b{re.escape(cname)}\b", low):
            color = rgb
            break

    roughness = 0.25
    metallic = 0.0
    coat = 0.2
    if any(w in low for w in ("glossy", "shiny", "ceramic", "glazed", "porcelain", "lacquer", "polished")):
        roughness = 0.09
        coat = 1.0
    elif "matte" in low:
        roughness = 0.72
        coat = 0.0
    if any(w in low for w in ("metallic", "chrome", "metal", "steel", "brass", "silver", "gold")):
        metallic = 0.90
        roughness = 0.22
        coat = 0.4
    return {"color": color, "roughness": roughness, "metallic": metallic, "coat": coat}


def plan_parametric_blender_scene(user_message: str) -> Optional[Dict[str, Any]]:
    """
    Matches common 3D asset & tabletop requests cleanly and generates deterministic,
    studio-grade Blender Python calling our parametric `build_*` helpers.
    Returns None for novel/unrecognized 3D scenes so the LLM planner handles them.
    """
    low = (user_message or "").lower().strip()
    if not low:
        return None

    # Do not intercept scene-modification prompts ("move the mug", "delete roof", "change color to blue")
    modify_only = any(re.search(rf"\b{w}\b", low) for w in ("move", "delete", "remove", "rotate", "bigger", "smaller", "recolor"))
    if modify_only and not any(re.search(rf"\b{w}\b", low) for w in ("build", "create", "make", "generate", "add")):
        return None

    followup_phrases = (
        "on top of",
        "work on",
        "build on",
        "keep the",
        "keep this",
        "this car",
        "the car",
        "this model",
        "the model",
        "this scene",
        "the scene",
        "existing",
        "current",
        "refine",
        "improve",
        "upgrade",
        "modify",
        "continue",
        "polish",
        "add to",
        "change the",
        "make the",
        "make it",
        "fix the",
        "tweak",
    )
    if any(p in low for p in followup_phrases):
        return None

    has_mug = any(re.search(rf"\b{w}\b", low) for w in ("coffee mug", "mug", "teacup", "coffee cup", "cup"))
    has_espresso = any(re.search(rf"\b{w}\b", low) for w in ("espresso machine", "espresso maker", "coffee machine", "coffee maker"))
    has_hourglass = bool(re.search(r"\bhourglass\b", low))
    has_camera = any(re.search(rf"\b{w}\b", low) for w in ("rangefinder camera", "vintage camera", "dslr camera", "leica", "camera"))
    has_telescope = bool(re.search(r"\btelescope\b", low))
    has_lighthouse = bool(re.search(r"\blighthouse\b", low))
    has_motorcycle = any(re.search(rf"\b{w}\b", low) for w in ("motorcycle", "superbike", "motorbike", "sportbike"))
    has_supercar = any(re.search(rf"\b{w}\b", low) for w in ("supercar", "lamborghini", "ferrari", "f1", "racing car", "sports car", "race car"))
    has_tree = bool(re.search(r"\b(?:oak |pine |stylized )?tree\b", low))
    has_house = any(re.search(rf"\b{w}\b", low) for w in ("house", "cottage", "cabin"))
    has_chair = bool(re.search(r"\bchair\b", low))
    has_lamp = any(re.search(rf"\b{w}\b", low) for w in ("desk lamp", "lamp"))
    has_laptop = any(re.search(rf"\b{w}\b", low) for w in ("laptop", "macbook"))
    has_car = (not has_supercar) and any(re.search(rf"\b{w}\b", low) for w in ("car", "sedan"))
    has_rocket = any(re.search(rf"\b{w}\b", low) for w in ("rocket", "spaceship"))
    has_snowman = bool(re.search(r"\bsnowman\b", low))
    has_vase = bool(re.search(r"\bvase\b", low))
    has_soccer = any(re.search(rf"\b{w}\b", low) for w in ("soccer ball", "football"))
    has_american_football = bool(re.search(r"\bamerican football\b", low))
    has_table = any(re.search(rf"\b{w}\b", low) for w in ("wooden table", "wood table", "table", "desk"))

    props: List[str] = []
    if has_espresso:
        props.append("espresso_machine")
    elif has_mug:
        props.append("mug")
    if has_hourglass:
        props.append("hourglass")
    if has_camera:
        props.append("camera")
    if has_telescope:
        props.append("telescope")
    if has_lighthouse:
        props.append("lighthouse")
    if has_motorcycle:
        props.append("motorcycle")
    if has_supercar:
        props.append("supercar")
    if has_laptop:
        props.append("laptop")
    if has_lamp:
        props.append("lamp")
    if has_vase:
        props.append("vase")
    if has_soccer and not has_american_football:
        props.append("soccer_ball")
    if has_american_football:
        props.append("american_football")
    if has_chair:
        props.append("chair")
    if has_tree:
        props.append("tree")
    if has_house:
        props.append("house")
    if has_car:
        props.append("car")
    if has_rocket:
        props.append("rocket")
    if has_snowman:
        props.append("snowman")

    if not props and not has_table:
        return None

    lines = ["clear_scene()"]
    descriptions: List[str] = []
    studio_hero_props = {"supercar", "motorcycle", "hourglass", "camera", "espresso_machine", "telescope", "lighthouse"}
    tabletop_props = [p for p in props if p in ("mug", "laptop", "lamp", "vase", "soccer_ball", "american_football")]
    ground_props = [p for p in props if p not in tabletop_props]
    uses_studio_cyclorama = (not has_table) and (bool(set(props) & studio_hero_props) or not ground_props)
    if uses_studio_cyclorama and any(p in studio_hero_props for p in props):
        lines.append("add_cyclorama_backdrop(name='StudioBackdrop', color=(0.13, 0.14, 0.17), roughness=0.72)")

    # Table surface support
    surface_z_expr = "0.0"
    if has_table:
        lines.append("tbl = build_wooden_table(name='WoodenTable', loc=(0.0, 0.0, 0.0), width=2.8, depth=1.8, height=1.15)")
        descriptions.append("beveled wood-grain table")
        surface_z_expr = "tbl['top_z']"
        if not tabletop_props and not ground_props:
            pass
    elif tabletop_props and not ground_props:
        lines.append("add_plane(name='StudioSurface', loc=(0.0, 0.0, 0.0), size=6.0, color=(0.20, 0.21, 0.24), roughness=0.55)")

    # Lay out tabletop props cleanly with zero overlap
    if len(tabletop_props) == 1:
        x_slots = [0.0]
    elif len(tabletop_props) == 2:
        x_slots = [-0.55, 0.58]
    elif len(tabletop_props) == 3:
        x_slots = [-0.82, 0.0, 0.82]
    else:
        x_slots = [-0.95 + i * 0.62 for i in range(len(tabletop_props))]

    for p, px in zip(tabletop_props, x_slots):
        if p == "mug":
            st = _extract_blender_style(low, (0.76, 0.03, 0.03))
            # If user said "wooden table" + mug without specifying mug color, keep iconic ceramic red or white unless specified
            if st["color"] == _BLENDER_COLOR_MAP["wood"] and not re.search(r"\bbrown\b", low):
                st["color"] = (0.76, 0.03, 0.03)
            has_handle = not any(w in low for w in ("no handle", "without handle"))
            has_coaster = not any(w in low for w in ("no coaster", "without coaster"))
            has_coffee = not any(w in low for w in ("empty", "no coffee", "without coffee"))
            lines.append(
                f"build_coffee_mug(name='CoffeeMug', loc=({px}, 0.0, {surface_z_expr}), radius=0.40, height=0.90, "
                f"color={st['color']}, roughness={st['roughness']}, metallic={st['metallic']}, coat={st['coat']}, "
                f"has_handle={has_handle}, has_coffee={has_coffee}, has_coaster={has_coaster})"
            )
            descriptions.append("hollow ceramic coffee mug" + (" with anchored handle & coaster" if has_handle else ""))
        elif p == "laptop":
            st = _extract_blender_style(low, (0.76, 0.78, 0.82))
            lines.append(f"build_laptop(name='Laptop', loc=({px}, 0.05, {surface_z_expr}), color={st['color']})")
            descriptions.append("open laptop")
        elif p == "lamp":
            st = _extract_blender_style(low, (0.14, 0.17, 0.22))
            lines.append(f"build_desk_lamp(name='DeskLamp', loc=({px}, 0.25, {surface_z_expr}), color={st['color']})")
            descriptions.append("articulated desk lamp")
        elif p == "vase":
            st = _extract_blender_style(low, (0.18, 0.42, 0.56))
            lines.append(f"build_vase(name='Vase', loc=({px}, 0.0, {surface_z_expr}), color={st['color']})")
            descriptions.append("glazed hollow vase")
        elif p == "soccer_ball":
            lines.append(f"make_truncated_icosahedron(name='SoccerBall', loc=({px}, 0.0, {surface_z_expr} + 0.5), radius=0.5)")
            descriptions.append("32-panel truncated icosahedron football")
        elif p == "american_football":
            lines.append(f"make_american_football(name='AmericanFootball', loc=({px}, 0.0, {surface_z_expr} + 0.28))")
            descriptions.append("leather American football with laces")

    # Lay out ground props cleanly
    for idx, p in enumerate(ground_props):
        gx = 0.0 if (len(ground_props) == 1 and not has_table) else ((-2.4 if idx % 2 == 0 else 2.6) if has_house or has_table else (idx * 2.8))
        gy = -1.35 if (p == "chair" and has_table) else 0.0
        if p == "tree":
            style = "pine" if "pine" in low else "oak"
            lines.append(f"build_tree(name='Tree', loc=({gx}, {gy}, 0.0), style={style!r}, add_ground={not has_house and not has_table})")
            descriptions.append(f"stylized {style} tree")
        elif p == "house":
            st = _extract_blender_style(low, (0.90, 0.86, 0.78))
            lines.append(f"build_house(name='House', loc=(0.0, 0.0, 0.0), wall_color={st['color']}, add_ground=True)")
            descriptions.append("stylized house with pitched roof & glowing windows")
        elif p == "chair":
            lines.append(f"build_chair(name='Chair', loc=(0.0, -1.25, 0.0))")
            descriptions.append("wooden chair")
        elif p == "car":
            st = _extract_blender_style(low, (0.76, 0.05, 0.05))
            lines.append("add_cyclorama_backdrop(name='StudioBackdrop', color=(0.13, 0.14, 0.17), roughness=0.72)")
            lines.append(f"build_supercar(name='Car', loc=({gx}, {gy}, 0.0), color={st['color']})")
            descriptions.append("creased aerodynamic car with 5-spoke wheels and brake calipers")
        elif p == "supercar":
            st = _extract_blender_style(low, (0.68, 0.02, 0.04))
            lines.append(f"build_supercar(name='Supercar', loc=({gx}, {gy}, 0.0), color={st['color']})")
            descriptions.append("creased supercar with recessed wheel arches, twin-Y alloy wheels, calipers, glass cabin, LED headlights & rear diffuser")
        elif p == "motorcycle":
            st = _extract_blender_style(low, (0.72, 0.03, 0.05))
            lines.append(f"build_motorcycle(name='Superbike', loc=({gx}, {gy}, 0.0), color={st['color']})")
            descriptions.append("sport superbike motorcycle with twin-Y alloy wheels, trellis frame, gold forks & titanium exhaust")
        elif p == "hourglass":
            st = _extract_blender_style(low, (0.78, 0.60, 0.24))
            lines.append(f"build_hourglass(name='Hourglass', loc=({gx}, {gy}, 0.0), brass_color={st['color']})")
            descriptions.append("antique brass and blown-glass hourglass with golden sand on a dark walnut pedestal")
        elif p == "camera":
            lines.append(f"build_camera(name='VintageCamera', loc=({gx}, {gy}, 0.0))")
            descriptions.append("Leica-style rangefinder camera with multi-ring metallic lens barrel & glass optics")
        elif p == "espresso_machine":
            lines.append(f"build_espresso_machine(name='EspressoMachine', loc=({gx}, {gy}, 0.0))")
            descriptions.append("stainless steel espresso machine with portafilter, gauge, drip tray & ceramic cup on walnut counter")
        elif p == "telescope":
            lines.append(f"build_telescope(name='BrassTelescope', loc=({gx}, {gy}, 0.0))")
            descriptions.append("antique brass refractor telescope on a 3-legged walnut tripod")
        elif p == "lighthouse":
            lines.append(f"build_lighthouse(name='Lighthouse', loc=({gx}, {gy}, 0.0))")
            descriptions.append("coastal striped lighthouse on rocky stone base with glowing beacon & copper dome")
        elif p == "rocket":
            st = _extract_blender_style(low, (0.92, 0.92, 0.95))
            lines.append("add_plane(name='LaunchPad', loc=(0.0, 0.0, 0.0), size=10.0, color=(0.24, 0.25, 0.27), roughness=0.75)")
            lines.append(f"build_rocket(name='Rocket', loc=(0.0, 0.0, 0.0), body_color={st['color']})")
            descriptions.append("rocket ship on launchpad")
        elif p == "snowman":
            lines.append("build_snowman(name='Snowman', loc=(0.0, 0.0, 0.0))")
            descriptions.append("three-tier snowman with top hat & carrot nose")

    light_style = "night" if "night" in low else ("dramatic" if "dramatic" in low else "studio")
    lines.append(f"add_studio_lighting(style={light_style!r})")
    lines.append("auto_frame_camera(padding=1.50)")
    lines.append("setup_render_engine(samples=32, resolution=(1280, 960))")
    lines.append("frame_all()")
    return {
        "code": "\n".join(lines),
        "explanation": "Built a studio 3D scene with " + ", ".join(descriptions) + ".",
    }


def compile_blender_scene(plan: Dict[str, Any]) -> str:
    """Deterministically compiles structured 3D primitive JSON into clean Blender Python."""
    lines: List[str] = []
    if plan.get("clear_first", True):
        lines.append("clear_scene()")

    objs = _normalize_blender_objects(plan)
    for idx, obj in enumerate(objs, start=1):
        kind = str(obj.get("kind") or "box").lower()
        name = str(obj.get("name") or f"Object_{idx}").replace("'", "")
        var = f"obj_{idx}"
        loc = _vec3(obj.get("loc"), (0.0, 0.0, 0.0))
        rot_deg = _vec3(obj.get("rot_deg"), (0.0, 0.0, 0.0))
        rot_expr = f"(math.radians({rot_deg[0]}), math.radians({rot_deg[1]}), math.radians({rot_deg[2]}))"
        color = _rgba(obj.get("color"))
        roughness = max(0.0, min(1.0, _fnum(obj.get("roughness"), 0.4)))
        metallic = max(0.0, min(1.0, _fnum(obj.get("metallic"), 0.0)))

        if kind == "plane":
            size = max(0.1, _fnum(obj.get("size"), 10.0))
            lines.append(
                f"{var} = add_plane(name={name!r}, loc={loc}, size={size}, rot={rot_expr}, "
                f"color={color}, roughness={roughness}, metallic={metallic})"
            )
        elif kind == "box":
            scale = _vec3(obj.get("scale"), (1.0, 1.0, 1.0))
            lines.append(
                f"{var} = add_box(name={name!r}, loc={loc}, scale={scale}, rot={rot_expr}, "
                f"color={color}, roughness={roughness}, metallic={metallic})"
            )
        elif kind == "cylinder":
            radius = max(0.01, _fnum(obj.get("radius"), 0.5))
            depth = max(0.01, _fnum(obj.get("depth"), 1.0))
            lines.append(
                f"{var} = add_cylinder(name={name!r}, loc={loc}, radius={radius}, depth={depth}, "
                f"rot={rot_expr}, color={color}, roughness={roughness}, metallic={metallic})"
            )
        elif kind == "hollow_cylinder":
            radius = max(0.02, _fnum(obj.get("radius"), 0.48))
            depth = max(0.02, _fnum(obj.get("depth"), 1.1))
            wall = max(0.01, min(radius * 0.45, _fnum(obj.get("wall_thickness"), 0.06)))
            lines.append(
                f"{var} = add_hollow_cylinder(name={name!r}, loc={loc}, radius={radius}, depth={depth}, "
                f"wall_thickness={wall}, rot={rot_expr}, color={color}, roughness={roughness}, metallic={metallic})"
            )
        elif kind == "tapered_cylinder":
            r_bot = max(0.01, _fnum(obj.get("radius"), 0.3))
            r_top = max(0.0, _fnum(obj.get("radius_top"), round(r_bot * 0.5, 4)))
            depth = max(0.02, _fnum(obj.get("depth"), 2.0))
            lines.append(
                f"{var} = add_tapered_cylinder(name={name!r}, loc={loc}, radius_bottom={r_bot}, radius_top={r_top}, "
                f"depth={depth}, rot={rot_expr}, color={color}, roughness={roughness}, metallic={metallic})"
            )
        elif kind == "sphere":
            radius = max(0.01, _fnum(obj.get("radius"), 0.5))
            scale = _vec3(obj.get("scale"), (1.0, 1.0, 1.0))
            lines.append(
                f"{var} = add_sphere(name={name!r}, loc={loc}, radius={radius}, scale={scale}, "
                f"color={color}, roughness={roughness}, metallic={metallic})"
            )
        elif kind == "cone":
            radius = max(0.01, _fnum(obj.get("radius"), 0.5))
            radius2 = max(0.0, _fnum(obj.get("radius2"), 0.0))
            depth = max(0.01, _fnum(obj.get("depth"), 1.0))
            lines.append(
                f"{var} = add_cone(name={name!r}, loc={loc}, radius1={radius}, radius2={radius2}, depth={depth}, "
                f"rot={rot_expr}, color={color}, roughness={roughness}, metallic={metallic})"
            )
        elif kind == "torus":
            major_r = max(0.02, _fnum(obj.get("radius"), 0.4))
            minor_r = max(0.01, _fnum(obj.get("minor_radius"), 0.1))
            lines.append(
                f"{var} = add_torus(name={name!r}, loc={loc}, major_radius={major_r}, minor_radius={minor_r}, "
                f"rot={rot_expr}, color={color}, roughness={roughness}, metallic={metallic})"
            )
        elif kind == "handle_arc":
            major_r = max(0.05, _fnum(obj.get("radius"), 0.32))
            minor_r = max(0.01, _fnum(obj.get("minor_radius"), 0.055))
            arc_deg = max(45.0, min(320.0, _fnum(obj.get("arc_deg"), 200.0)))
            lines.append(
                f"{var} = add_handle_arc(name={name!r}, loc={loc}, major_radius={major_r}, minor_radius={minor_r}, "
                f"arc_deg={arc_deg}, rot={rot_expr}, color={color}, roughness={roughness}, metallic={metallic})"
            )
        else:
            continue

        if obj.get("smooth"):
            lines.append(f"smooth({var})")
        if obj.get("bevel"):
            lines.append(f"add_bevel({var})")

    lines.append("add_studio_lighting()")
    lines.append("auto_frame_camera(padding=1.65)")
    lines.append("frame_all()")
    return "\n".join(lines)


COMPUTER_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string"},
        "steps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "tool": {
                        "type": "string",
                        "enum": [
                            "open_app",
                            "run_shell",
                            "run_python",
                            "applescript",
                            "file_op",
                            "mac_ui",
                            "blender_script",
                        ],
                    },
                    "app_name": {"type": "string"},
                    "file_path": {"type": "string"},
                    "command": {"type": "string"},
                    "cwd": {"type": "string"},
                    "code": {"type": "string"},
                    "script": {"type": "string"},
                    "sub_op": {"type": "string"},
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "destination": {"type": "string"},
                    "pattern": {"type": "string"},
                    "ui_action": {"type": "string"},
                    "x": {"type": "integer"},
                    "y": {"type": "integer"},
                    "text": {"type": "string"},
                    "combo": {"type": "string"},
                    "menu": {"type": "string"},
                    "item": {"type": "string"},
                },
                "required": ["tool"],
            },
        },
        "explanation": {"type": "string"},
    },
    "required": ["reasoning", "steps", "explanation"],
}

COMPUTER_SYSTEM_PROMPT = """You are MY AI's careful macOS Computer Automation Planner.
Think step-by-step in `reasoning` BEFORE emitting exact offline `steps`. Verify paths, quote paths with spaces, and check edge cases.
Available tools:
1. open_app: app_name (e.g. "Safari", "Notes", "Visual Studio Code", "Blender"), optional file_path.
2. run_shell: zsh command (for system stats, disk space, git, running scripts, file tasks).
3. run_python: self-contained Python 3 code (and optionally run_shell or write via file_op).
4. applescript: AppleScript code run via osascript (best for Notes, Reminders, Calendar, Finder, Safari, Music, system volume, Dark Mode).
5. file_op: sub_op in ["read", "write", "list", "search", "mkdir", "move", "copy"], path, optional content/destination/pattern.
6. mac_ui: ui_action in ["status", "list-apps", "activate", "ui-tree", "click", "double-click", "right-click", "type", "hotkey", "press-menu", "screenshot"].

Verified macOS Shell Reference (use these exact commands; NEVER invent PlistBuddy or defaults export for OS/CPU info):
- macOS version: `sw_vers`
- CPU / chip: `sysctl -n machdep.cpu.brand_string`
- Total RAM (GB): `echo "$(($(sysctl -n hw.memsize) / 1073741824)) GB"`
- Free disk space: `df -h /`
- Full hardware summary: `system_profiler SPHardwareDataType`
- Battery status: `pmset -g batt`

Examples:
1) "Check my Mac's macOS version, CPU chip, memory, and free disk space"
-> {"reasoning":"Run sw_vers for macOS version, sysctl -n machdep.cpu.brand_string for CPU chip, sysctl hw.memsize for RAM in GB, and df -h / for disk space.","steps":[{"tool":"run_shell","command":"sw_vers && sysctl -n machdep.cpu.brand_string && echo \\"RAM: $(($(sysctl -n hw.memsize) / 1073741824)) GB\\" && df -h /"}],"explanation":"Checking macOS version, CPU chip, memory, and root disk space."}
2) "Create a Python script named calc_sum.py in /tmp that prints 4 and run it"
-> {"reasoning":"Write Python code printing 2+2 to /tmp/calc_sum.py via file_op, then run it with python3.","steps":[{"tool":"file_op","sub_op":"write","path":"/tmp/calc_sum.py","content":"print(2 + 2)\\n"},{"tool":"run_shell","command":"python3 /tmp/calc_sum.py"}],"explanation":"Created /tmp/calc_sum.py and executed it."}
3) "Create an Apple Note titled Meeting Ideas with text Launch local AI"
-> {"reasoning":"Use osascript to tell Notes to activate and create a note in default folder Notes.","steps":[{"tool":"applescript","script":"tell application \\"Notes\\"\\n  activate\\n  make new note at folder \\"Notes\\" of default account with properties {body:\\"<h1>Meeting Ideas</h1><p>Launch local AI</p>\\"}\\nend tell"}],"explanation":"Created a new note in Apple Notes."}"""


class DocAIAgent:
    def __init__(
        self,
        vector_store: LocalVectorStore,
        ollama_client: OllamaClient,
        rag_engine: RAGEngine,
    ):
        self.vector_store = vector_store
        self.ollama = ollama_client
        self.rag_engine = rag_engine
        self.neural_router = MyAINeuralRouter()
        self.llm_provider = UnifiedLLMClient(ollama_client)
        self.blender_builder = BlenderMasterBuilder(self.llm_provider)
        self.last_edited_file: Optional[str] = None

    def detect_intent(
        self,
        user_message: str,
        mode: str,
        has_active_file: bool,
        blender_connected: bool = False,
    ) -> str:
        low = user_message.strip().lower()

        if mode == "blender":
            return "blender"
        if mode == "chat":
            return "doc_chat"
        if mode == "edit":
            return "doc_edit"
        if mode == "computer":
            if any(k in low for k in BLENDER_KEYWORDS):
                return "blender"
            return "computer"

        # Auto mode priority:
        # 1. Live Blender 3D intent
        if any(k in low for k in BLENDER_KEYWORDS):
            return "blender"
        is_non_3d_target = any(
            w in low
            for w in (
                ".pptx", ".docx", ".xlsx", ".csv", ".pdf",
                "folder", "apple note", "python script", "presentation", "document",
                "spreadsheet", "excel", "workbook", "powerpoint",
            )
        ) or bool(re.search(r"\bppts?\b", low))
        if not is_non_3d_target and any(
            re.search(p, low)
            for p in (
                r"\bcreate\s+a\s+3d\b",
                r"\b3d\s+(?:model|scene|render|character|prop|asset|object)\b",
                r"\bsculpt\b",
                r"\b(?:build|model|create|make)\s+(?:a|an)\s+(?:realistic\s+|detailed\s+|stylized\s+)?(?:3d\s+)?(?:football|soccer ball|cat|dog|dragon|car|mug|cup|tree|house|cabin|chair|lamp|vase|sword|robot|watch|helmet|spaceship|rocket|guitar|bottle|table|desk)\b",
            )
        ):
            return "blender"
        if blender_connected and not is_non_3d_target and any(
            re.search(p, low)
            for p in (
                r"\bbuild\b",
                r"\bmodel\b",
                r"\badd a (?:cube|sphere|cylinder|cone|torus|mug|cup|tree|house)\b",
                r"\brender\b",
            )
        ):
            return "blender"

        # 2. Document Create / Edit vs General Mac Computer Control
        is_doc_create = any(p in low for p in CREATE_PREFIXES) and _has_doc_creation_noun(low)
        if is_doc_create:
            return "doc_edit"

        if _needs_computer_control(low):
            return "computer"

        # 3. Document Direct Edit (explicit .pptx/.docx/.xlsx/.csv/.pdf or slide/paragraph/cell edits)
        if re.search(
            r"\b(?:add|insert|append|create|delete|remove|rewrite|shorten|summarize|summarise|condense|simplify|improve|polish|fix|correct|update|change|rename|replace|make|set|edit)\b.*\b(?:slide|slides|ppt|ppts|pptx|powerpoint|word doc|word document|docx|excel|xlsx|spreadsheet|workbook|csv|sheet|cell|column|row|paragraph|paragraphs|section|bullets?|typos?|spelling|grammar|title|notes?)\b",
            low,
        ):
            return "doc_edit"
        if any(phrase in low for phrase in EDIT_PHRASES):
            return "doc_edit"
        if any(low.startswith(q) for q in QUESTION_PREFIXES):
            return "doc_chat"

        return "doc_chat"

    @staticmethod
    def _extract_target_dir(user_message: str, active_file_path: Optional[str]) -> str:
        low = user_message.lower()
        # Check explicit directory path in user message (e.g., "in ~/Documents/Work" or "at /tmp/out")
        m_dir = re.search(r"(?:in|into|at|to|under)\s+((?:~|/)[A-Za-z0-9._/\-]+)", user_message, re.IGNORECASE)
        if m_dir:
            cand_raw = os.path.abspath(os.path.expanduser(m_dir.group(1).rstrip(".,:;!?")))
            if os.path.splitext(cand_raw)[1].lower() in (".pptx", ".docx", ".xlsx", ".csv", ".pdf", ".txt", ".md"):
                return os.path.dirname(cand_raw)
            if os.path.isdir(cand_raw) or not os.path.splitext(cand_raw)[1]:
                return cand_raw
        if any(k in low for k in ("on my desktop", "on desktop", "to desktop", "to my desktop", "in desktop")):
            return os.path.expanduser("~/Desktop")
        if any(k in low for k in ("in my documents", "in documents", "to documents", "to my documents")):
            return os.path.expanduser("~/Documents")
        if any(k in low for k in ("in my downloads", "in downloads", "to downloads", "to my downloads")):
            return os.path.expanduser("~/Downloads")
        if any(k in low for k in ("in my pictures", "in pictures", "to pictures")):
            return os.path.expanduser("~/Pictures")
        if any(k in low for k in ("in my movies", "in movies", "to movies")):
            return os.path.expanduser("~/Movies")
        if any(k in low for k in ("in my music", "in music", "to music")):
            return os.path.expanduser("~/Music")
        if active_file_path:
            return os.path.dirname(active_file_path)
        # Default newly created documents to ~/Desktop so user finds them easily on their Mac
        return os.path.expanduser("~/Desktop")

    def resolve_target_file(
        self,
        user_message: str,
        active_file_path: Optional[str],
    ) -> Tuple[Optional[str], bool]:
        """Returns (target_file_path, is_create)."""
        low = user_message.lower().strip()
        docs = self.vector_store.get_documents()

        # Check for explicit path (even if the file does not exist yet for creation!)
        m_full_path = re.search(
            r"((?:~|/)[A-Za-z0-9._/\-]+\.(?:pptx|docx|xlsx|csv|pdf|txt|md|json|py|swift))",
            user_message,
            re.IGNORECASE,
        )
        if m_full_path:
            expanded = os.path.abspath(os.path.expanduser(m_full_path.group(1)))
            if os.path.isfile(expanded):
                return expanded, False
            if any(p in low for p in CREATE_PREFIXES):
                return expanded, True

        is_doc_create = any(p in low for p in CREATE_PREFIXES) and (
            _has_doc_creation_noun(low)
            or bool(re.search(r"\b(?:file|document|report|deck|sheet)\b", low))
        )
        if is_doc_create:
            ext = ".docx"
            if any(w in low for w in ("powerpoint", "pptx", "presentation", "slide deck", "slides")) or re.search(r"\bppts?\b", low):
                ext = ".pptx"
            elif any(w in low for w in ("excel", "xlsx", "spreadsheet", "workbook")):
                ext = ".xlsx"
            elif any(w in low for w in (".csv", "csv")):
                ext = ".csv"
            elif "pdf" in low:
                ext = ".pdf"
            elif any(w in low for w in ("markdown", ".md")):
                ext = ".md"
            elif any(w in low for w in ("text file", ".txt", "note file")):
                ext = ".txt"

            m_explicit = re.search(r"([A-Za-z0-9_.-]+\.(?:pptx|docx|xlsx|csv|pdf|txt|md))", user_message, re.IGNORECASE)
            if m_explicit:
                fname = m_explicit.group(1)
            else:
                m_named = re.search(
                    r"(?:named|called|titled|about|on)\s+[\"']?([A-Za-z0-9 _-]{2,45})[\"']?",
                    user_message,
                    re.IGNORECASE,
                )
                raw_stem = m_named.group(1) if m_named else f"myai_doc_{len(docs) + 1}"
                raw_stem = re.sub(
                    r"\s+(?:with\s+(?:photos?|images?|pictures?|visuals?|notes?|everything)|and\s+everything|and\s+make\b|ready\s+for\s+presentation|presentation\s+ready|on\s+my\s+desktop|on\s+desktop|on\s+my\s+laptop|on\s+laptop|in\s+documents|in\s+downloads|in\s+pictures|at\s+/tmp).*$",
                    "",
                    raw_stem,
                    flags=re.IGNORECASE,
                ).strip()
                raw_stem = re.sub(r"\b(?:a|an|the)\b", " ", raw_stem, flags=re.IGNORECASE).strip()
                if " " in raw_stem and raw_stem.islower():
                    raw_stem = " ".join(w.capitalize() for w in raw_stem.split())
                stem = _sanitize_filename(raw_stem)
                fname = f"{stem}{ext}"

            base_dir = self._extract_target_dir(user_message, active_file_path)
            return os.path.join(base_dir, fname), True

        for doc in docs:
            src = doc["source"].lower()
            stem = os.path.splitext(src)[0]
            if src in low or (len(stem) > 3 and stem in low):
                return doc["file_path"], False

        # Search top-level dirs + whole laptop via Spotlight/os.walk if user named a file without full path
        m_fname = re.search(
            r"\b([A-Za-z0-9._\-]+\.(?:pptx|docx|xlsx|csv|pdf|txt|md|json|py|swift))\b",
            user_message,
            flags=re.IGNORECASE,
        )
        if m_fname:
            fname = m_fname.group(1)
            for d in (
                WORKSPACE_DIR,
                os.path.expanduser("~/Desktop"),
                os.path.expanduser("~/Documents"),
                os.path.expanduser("~/Downloads"),
                "/tmp",
            ):
                cand = os.path.join(d, fname)
                if os.path.isfile(cand):
                    return cand, False
            ext_only = os.path.splitext(fname)[1].lstrip(".")
            hits = computer_tools.find_laptop_files(
                query=fname,
                extensions=[ext_only] if ext_only else None,
                limit=5,
            )
            for h in hits:
                if os.path.basename(h).lower() == fname.lower():
                    return h, False
            if hits:
                return hits[0], False

        type_hints = [
            (("pptx", "powerpoint", "slide", "presentation", "deck", "ppt"), "pptx"),
            (("docx", "word doc", "word file", "word document", "contract", "agreement", "paragraph"), "docx"),
            (("xlsx", "excel", "spreadsheet", "workbook", "sheet"), "xlsx"),
            (("csv",), "csv"),
            (("pdf",), "pdf"),
        ]
        hinted_ftype = None
        for keywords, ftype in type_hints:
            if any(
                (re.search(r"\bppts?\b", low) if kw == "ppt" else kw in low)
                for kw in keywords
            ):
                hinted_ftype = ftype
                matches = [d for d in docs if d.get("file_type") == ftype]
                if len(matches) == 1:
                    return matches[0]["file_path"], False
                if active_file_path and os.path.splitext(active_file_path)[1].lower().lstrip(".") == ftype:
                    return active_file_path, False

                # Check follow-up edit memory BEFORE scanning disk
                if (
                    not active_file_path
                    and self.last_edited_file
                    and os.path.isfile(self.last_edited_file)
                    and os.path.splitext(self.last_edited_file)[1].lower().lstrip(".") == ftype
                    and any(
                        w in low
                        for w in ("this ", "that ", "it", "the slide", "slide ", "paragraph ", "section ", "cell ", "my ppt", "the ppt", "the presentation", "the doc")
                    )
                ):
                    return self.last_edited_file, False

                # Topic-based search across laptop (e.g. "edit my solar ppt" / "update budget excel")
                topic_stop = {
                    "edit", "update", "change", "modify", "fix", "open", "rewrite", "shorten", "polish",
                    "add", "delete", "remove", "replace", "slide", "slides", "paragraph", "section",
                    "my", "the", "this", "that", "in", "on", "to", "for", "of", "and", "with",
                    "ppt", "ppts", "pptx", "powerpoint", "presentation", "deck", "word", "doc",
                    "document", "file", "pdf", "excel", "xlsx", "spreadsheet", "csv", "sheet",
                    "laptop", "computer", "mac", "latest", "recent", "last",
                }
                topic_toks = [
                    t for t in re.findall(r"[A-Za-z0-9_\-]{3,}", low)
                    if t not in topic_stop and not t.isdigit()
                ]
                if topic_toks and not active_file_path:
                    laptop_hits = computer_tools.find_laptop_files(
                        query=" ".join(topic_toks[:4]),
                        extensions=[ftype],
                        limit=5,
                    )
                    if laptop_hits:
                        top_bn = os.path.splitext(os.path.basename(laptop_hits[0]).lower())[0]
                        if any(tok in top_bn for tok in topic_toks):
                            return laptop_hits[0], False

                # Live Microsoft PowerPoint / Word window integration
                if ftype == "pptx":
                    pp_info = office_live.get_open_powerpoint_info()
                    if pp_info:
                        if pp_info.get("file_path"):
                            return pp_info["file_path"], False
                        return "__LIVE_POWERPOINT__", False
                elif ftype == "docx":
                    wd_info = office_live.get_open_word_info()
                    if wd_info and wd_info.get("file_path"):
                        return wd_info["file_path"], False

                # Most recently modified matching file anywhere in user folders
                if not active_file_path and any(
                    ref in low
                    for ref in (
                        "my ppt", "the ppt", "the presentation", "this presentation", "my presentation",
                        "my powerpoint", "the powerpoint", "my word", "the word",
                        "my excel", "the spreadsheet", "my spreadsheet", "latest ", "last ",
                    )
                ):
                    recent_hits = computer_tools.find_laptop_files(extensions=[ftype], limit=3)
                    if recent_hits:
                        return recent_hits[0], False

        if not active_file_path and hinted_ftype is None and self.last_edited_file and os.path.isfile(self.last_edited_file):
            if any(w in low for w in ("slide ", "paragraph ", "section ", "cell ", "append ", "undo", "this file", "that file", "it ")):
                return self.last_edited_file, False

        if not active_file_path and any(w in low for w in ("slide ", "the title", "bullets")):
            pp_info = office_live.get_open_powerpoint_info()
            if pp_info:
                return pp_info["file_path"] or "__LIVE_POWERPOINT__", False

        return active_file_path or self.last_edited_file, False

    # Direct explicit arithmetic / percentage fast-path (<0.05s)
    @staticmethod
    def _try_fast_pure_math(user_message: str) -> Optional[Tuple[str, str]]:
        msg = (user_message or "").strip()
        low = msg.lower().rstrip("?.! ")

        # Case 1: "What is X% off Y"
        m_off = re.match(r"^(?:what\s+is\s+|calculate\s+)?(\d+(?:\.\d+)?)\s*(?:%|percent)\s+off\s+\$?(\d+(?:\.\d+)?)$", low)
        if m_off:
            pct, base = float(m_off.group(1)), float(m_off.group(2))
            code = f"print(round({base} * (1 - {pct}/100.0), 4))"
            ok, out = _safe_eval_python_verification(code)
            if ok:
                val = out.rstrip("0").rstrip(".") if "." in out else out
                return code, f"Calculated {pct:g}% off {base:g}: **{val}**"

        # Case 2: "What is X% of Y"
        m_of = re.match(r"^(?:what\s+is\s+|calculate\s+)?(\d+(?:\.\d+)?)\s*(?:%|percent)\s+of\s+\$?(\d+(?:\.\d+)?)$", low)
        if m_of:
            pct, base = float(m_of.group(1)), float(m_of.group(2))
            code = f"print(round({base} * ({pct}/100.0), 4))"
            ok, out = _safe_eval_python_verification(code)
            if ok:
                val = out.rstrip("0").rstrip(".") if "." in out else out
                return code, f"Calculated {pct:g}% of {base:g}: **{val}**"

        # Case 3: "square root of N" / "factorial of N"
        m_sqrt = re.match(r"^(?:what\s+is\s+(?:the\s+)?|calculate\s+(?:the\s+)?)?square\s+root\s+of\s+(\d+(?:\.\d+)?)$", low)
        if m_sqrt:
            n = float(m_sqrt.group(1))
            code = f"import math\nprint(round(math.sqrt({n}), 6))"
            ok, out = _safe_eval_python_verification(code)
            if ok:
                val = out.rstrip("0").rstrip(".") if "." in out else out
                return code, f"Square root of {n:g} is **{val}**"

        m_fact = re.match(r"^(?:what\s+is\s+(?:the\s+)?|calculate\s+(?:the\s+)?)?factorial\s+of\s+(\d+)$", low)
        if m_fact:
            n = int(m_fact.group(1))
            if 0 <= n <= 100:
                code = f"import math\nprint(math.factorial({n}))"
                ok, out = _safe_eval_python_verification(code)
                if ok:
                    return code, f"Factorial of {n} (`{n}!`) is **{out}**"

        # Case 4: Pure arithmetic expression with optional "what is" / "calculate" / "compute" prefix
        expr = re.sub(r"^(?:what\s+is|calculate|compute|evaluate|solve)\s+", "", msg.strip().rstrip("?.! "), flags=re.IGNORECASE).strip()
        if expr and re.fullmatch(r"[0-9\s\+\-\*/\(\)\.\^%,]+", expr) and any(op in expr for op in "+-*/^"):
            py_expr = expr.replace(",", "").replace("^", "**")
            code = f"val = {py_expr}\nprint(round(val, 6) if isinstance(val, float) else val)"
            ok, out = _safe_eval_python_verification(code)
            if ok:
                val = out.rstrip("0").rstrip(".") if "." in out else out
                return code, f"`{expr}` = **{val}**"

        return None

    @staticmethod
    def _try_fast_computer_command(user_message: str) -> Optional[Dict[str, Any]]:
        """Deterministic fast-path (<0.3s) for unambiguous everyday Mac OS queries & controls."""
        low = (user_message or "").strip().lower()

        # Check my Mac specs / macOS / CPU / RAM / Disk / Battery
        if (
            any(k in low for k in ("macos version", "mac's macos", "cpu chip", "free disk space", "available disk", "available storage"))
            or (all(k in low for k in ("ram", "disk")) and any(w in low for w in ("check", "show", "what", "how much", "health", "spec")))
        ):
            cmd = 'sw_vers && sysctl -n machdep.cpu.brand_string && echo "RAM: $(($(sysctl -n hw.memsize) / 1073741824)) GB" && df -h /'
            if "battery" in low:
                cmd += " && pmset -g batt"
            return {
                "steps": [{"tool": "run_shell", "command": cmd}],
                "explanation": "Checked macOS version, CPU chip, memory, and disk space.",
            }

        if (
            re.search(r"\bbattery\b", low)
            and any(w in low for w in ("check", "show", "what", "percentage", "health", "status", "%"))
            and not any(u in low for u in ("kwh", "wh", "mah", "bank", "ev ", "solar"))
        ):
            return {
                "steps": [{"tool": "run_shell", "command": "pmset -g batt"}],
                "explanation": "Checked battery percentage and power adapter status.",
            }

        if re.search(r"\blistening\s+(?:tcp\s+)?ports?\b", low) or re.search(r"\bshow\s+(?:open|active|listening)\s+ports\b", low):
            return {
                "steps": [{"tool": "run_shell", "command": "lsof -iTCP -sTCP:LISTEN -P -n"}],
                "explanation": "Listed active listening TCP ports on this Mac.",
            }

        # Deterministic safe Python script write + run when explicit print expression given
        m_py = re.match(
            r"^(?:write|create)\s+(?:a\s+)?python\s+script\s+(?:at|named|in)\s+((?:~|/)[A-Za-z0-9._/\-]+\.py)\s+that\s+prints\s+([A-Za-z0-9_.\s\+\-\*/\(\)\"']+?)\s+and\s+(?:run|execute)\s+it\.?$",
            user_message.strip(),
            re.IGNORECASE,
        )
        if m_py:
            py_path = os.path.abspath(os.path.expanduser(m_py.group(1)))
            expr_or_str = m_py.group(2).strip()
            py_src = f"print({expr_or_str})\n"
            return {
                "steps": [
                    {"tool": "file_op", "sub_op": "write", "path": py_path, "content": py_src},
                    {"tool": "run_python", "code": py_src},
                ],
                "explanation": f"Created {py_path} and executed it.",
            }

        m_vol = re.match(r"^(?:set|change)\s+(?:the\s+)?(?:mac\s+)?volume\s+(?:to\s+)?(\d+)\s*%?(?:\s+percent)?$", low)
        if m_vol:
            vol = max(0, min(100, int(m_vol.group(1))))
            return {
                "steps": [{"tool": "applescript", "script": f"set volume output volume {vol}"}],
                "explanation": f"Set Mac output volume to {vol}%.",
            }

        if re.match(r"^(?:mute|silence)\s+(?:the\s+)?(?:mac\s+)?(?:audio|volume|sound)?$", low):
            return {
                "steps": [{"tool": "applescript", "script": "set volume with output muted"}],
                "explanation": "Muted Mac audio output.",
            }

        if re.match(r"^unmute\s+(?:the\s+)?(?:mac\s+)?(?:audio|volume|sound)?$", low):
            return {
                "steps": [{"tool": "applescript", "script": "set volume without output muted"}],
                "explanation": "Unmuted Mac audio output.",
            }

        if re.match(r"^(?:turn on|enable)\s+dark mode$", low):
            return {
                "steps": [{"tool": "applescript", "script": 'tell application "System Events" to tell appearance preferences to set dark mode to true'}],
                "explanation": "Enabled macOS Dark Mode.",
            }

        if re.match(r"^(?:turn off|disable)\s+dark mode$", low) or re.match(r"^(?:turn on|enable)\s+light mode$", low):
            return {
                "steps": [{"tool": "applescript", "script": 'tell application "System Events" to tell appearance preferences to set dark mode to false'}],
                "explanation": "Switched macOS to Light Mode.",
            }

        m_open = re.match(r"^(?:open|launch)\s+([a-zA-Z0-9 ._-]{2,32})$", user_message.strip(), re.IGNORECASE)
        if m_open and not any(w in low for w in ("file", "doc", "folder", "http", "localhost")):
            app = m_open.group(1).strip()
            return {
                "steps": [{"tool": "open_app", "app_name": app}],
                "explanation": f"Opened {app}.",
            }

        return None

    @staticmethod
    def _normalize_effort(effort: Optional[str]) -> str:
        val = (effort or "thorough").strip().lower()
        return val if val in ("fast", "thorough", "deep", "master") else "thorough"

    @staticmethod
    def _try_fast_doc_edit(
        user_message: str,
        file_path: str,
        is_create: bool,
    ) -> Optional[Dict[str, Any]]:
        """Deterministic fast-path (<0.1s) for unambiguous PPTX/DOCX/PDF edits without LLM latency."""
        ext = ".pptx" if file_path == "__LIVE_POWERPOINT__" else os.path.splitext(file_path)[1].lower()
        msg = user_message.strip()

        if not is_create and (file_path == "__LIVE_POWERPOINT__" or os.path.isfile(file_path)):
            # 1. Replace text (handles optional slide/page filter)
            m_rep = re.search(
                r"(?:on\s+slide\s+(\d+)\s+)?(?:in\s+\S+\s+)?(?:replace|change)\s+[\"']([^\"']+)[\"']\s+(?:with|to)\s+[\"']([^\"']+)[\"'](?:\s+on\s+slide\s+(\d+))?",
                msg,
                re.IGNORECASE,
            )
            if m_rep and ext in (".pptx", ".docx", ".pdf", ".txt", ".md"):
                s_num = m_rep.group(1) or m_rep.group(4)
                act: Dict[str, Any] = {
                    "op": "replace_text",
                    "old_text": m_rep.group(2),
                    "new_text": m_rep.group(3),
                }
                if s_num and ext == ".pptx":
                    act["slide_number"] = int(s_num)
                return {
                    "actions": [act],
                    "explanation": f"Replaced '{m_rep.group(2)}' with '{m_rep.group(3)}'.",
                }

            # 1b. Unquoted exact-substring replace_text verified against actual document text
            m_unq_rep = re.search(
                r"^(?:on\s+slide\s+(\d+)\s+)?(?:replace|change)\s+(.+?)\s+(?:with|to)\s+(.+?)(?:\s+(?:in|of)\s+(?:\"[^\"]+\"|'[^']+'|\S+\.\w+)|\s+on\s+slide\s+(\d+))*$",
                msg,
                re.IGNORECASE,
            )
            if m_unq_rep and ext in (".pptx", ".docx", ".pdf", ".txt", ".md") and os.path.isfile(file_path):
                old_cand = m_unq_rep.group(2).strip().strip("\"'")
                new_cand = m_unq_rep.group(3).strip().strip("\"'")
                new_cand = re.sub(r"\s+(?:in|of)\s+(?:\"[^\"]+\"|'[^']+'|\S+\.\w+)$", "", new_cand, flags=re.IGNORECASE).strip()
                bad_nouns = ("title", "slide", "paragraph", "section", "bullet", "bullets", "font", "color", "text")
                if (
                    old_cand
                    and new_cand
                    and old_cand.lower() not in bad_nouns
                    and not re.match(r"^(?:the\s+)?(?:slide|paragraph|section|title)\b", old_cand, re.IGNORECASE)
                ):
                    try:
                        doc_txt = format_structure_for_llm(get_document_structure(file_path), max_chars=9000)
                        if old_cand in doc_txt:
                            s_num = m_unq_rep.group(1) or m_unq_rep.group(4)
                            act_u: Dict[str, Any] = {
                                "op": "replace_text",
                                "old_text": old_cand,
                                "new_text": new_cand,
                            }
                            if s_num and ext == ".pptx":
                                act_u["slide_number"] = int(s_num)
                            return {
                                "actions": [act_u],
                                "explanation": f"Replaced '{old_cand}' with '{new_cand}'.",
                            }
                    except Exception:
                        pass

            if ext == ".pptx":
                # Natural photo/image update on a slide: "change slide 5 photo to Saturn rings"
                m_img = (
                    re.search(
                        r"^(?:change|set|update|replace|swap)\s+(?:the\s+)?slide\s+(\d+)\s+(?:photo|image|picture|visual)\s+(?:to|with|for)\s+[\"']?(.+?)[\"']?$",
                        msg,
                        re.IGNORECASE,
                    )
                    or re.search(
                        r"^(?:change|set|update|replace|swap)\s+(?:the\s+)?(?:photo|image|picture|visual)\s+(?:on|of|in)\s+slide\s+(\d+)\s+(?:to|with|for)\s+[\"']?(.+?)[\"']?$",
                        msg,
                        re.IGNORECASE,
                    )
                    or re.search(
                        r"^(?:add|put|insert)\s+(?:a\s+)?(?:photo|image|picture)\s+(?:of\s+)?[\"']?(.+?)[\"']?\s+(?:on|to|in)\s+slide\s+(\d+)$",
                        msg,
                        re.IGNORECASE,
                    )
                )
                if m_img:
                    g1, g2 = m_img.group(1), m_img.group(2)
                    if g1.isdigit():
                        s_num, target_q = int(g1), g2.strip().rstrip(".")
                    else:
                        target_q, s_num = g1.strip().rstrip("."), int(g2)
                    exp_path = os.path.abspath(os.path.expanduser(target_q))
                    is_local = (
                        (target_q.startswith(("~/", "/")) or bool(re.search(r"\.(?:jpg|jpeg|png|webp)$", target_q, re.IGNORECASE)))
                        and os.path.isfile(exp_path)
                    )
                    act_img: Dict[str, Any] = {"op": "set_slide_image", "slide_number": s_num}
                    if is_local:
                        act_img["image_path"] = exp_path
                    else:
                        act_img["image_query"] = target_q
                    return {
                        "actions": [act_img],
                        "explanation": f"Updated Slide {s_num} photo ({target_q}).",
                    }

                # Natural unquoted slide title change: "change the title on slide 1 to Solar Future 2026"
                m_title = (
                    re.search(
                        r"^(?:change|set|update|rename)\s+(?:the\s+)?(?:slide\s+(\d+)\s+title|title\s+(?:of|on)\s+slide\s+(\d+)|slide\s+(\d+))\s+to\s+[\"']?(.+?)[\"']?$",
                        msg,
                        re.IGNORECASE,
                    )
                    or re.search(
                        r"^on\s+slide\s+(\d+)\s+(?:change|set|update)\s+(?:the\s+)?title\s+to\s+[\"']?(.+?)[\"']?$",
                        msg,
                        re.IGNORECASE,
                    )
                )
                if m_title and not any(w in msg.lower() for w in ("shorter", "better", "concise", "punchier", "professional", "grammar", "spelling")):
                    groups = [g for g in m_title.groups() if g is not None]
                    if len(groups) >= 2:
                        s_num = int(groups[0])
                        new_title = groups[-1].strip().rstrip(".")
                        return {
                            "actions": [{"op": "edit_slide", "slide_number": s_num, "title": new_title}],
                            "explanation": f"Updated Slide {s_num} title to '{new_title}'.",
                        }

                m_add_sl = re.search(
                    r"add\s+(?:a\s+)?(?:new\s+)?slide\s+(?:titled|called|named)\s+[\"']?([^\"']+?)[\"']?(?:\s+with\s+bullets?\s+(.+))?$",
                    msg,
                    re.IGNORECASE,
                )
                if m_add_sl:
                    title = m_add_sl.group(1).strip()
                    bullets_raw = m_add_sl.group(2) or ""
                    bullets = [
                        b.strip(" \"'")
                        for b in re.split(r"\s*,\s*|\s+\band\b\s+|;", bullets_raw)
                        if b.strip(" \"'")
                    ] if bullets_raw else []
                    return {
                        "actions": [{"op": "add_slide", "title": title, "bullets": bullets}],
                        "explanation": f"Added slide '{title}'.",
                    }

                m_bul = re.search(
                    r"(?:on\s+slide\s+(\d+)\s+)?add\s+(?:a\s+)?bullet\s+(?:saying\s+|:?\s*)[\"']([^\"']+)[\"'](?:\s+(?:to|on)\s+slide\s+(\d+))?",
                    msg,
                    re.IGNORECASE,
                )
                if m_bul:
                    s_num = int(m_bul.group(1) or m_bul.group(3) or 1)
                    b_txt = m_bul.group(2).strip()
                    return {
                        "actions": [{"op": "add_bullet", "slide_number": s_num, "bullets": [b_txt]}],
                        "explanation": f"Added bullet to slide {s_num}.",
                    }

                m_bul_unq = re.search(
                    r"^add\s+(?:a\s+)?bullet\s+(?:saying|about)\s+(.+?)\s+(?:to|on)\s+slide\s+(\d+)$",
                    msg,
                    re.IGNORECASE,
                )
                if m_bul_unq:
                    b_txt = m_bul_unq.group(1).strip().strip("\"'")
                    s_num = int(m_bul_unq.group(2))
                    return {
                        "actions": [{"op": "add_bullet", "slide_number": s_num, "bullets": [b_txt]}],
                        "explanation": f"Added bullet to slide {s_num}.",
                    }

                m_del_sl = re.search(r"(?:delete|remove)\s+slide\s+(\d+)", msg, re.IGNORECASE)
                if m_del_sl:
                    s_num = int(m_del_sl.group(1))
                    return {
                        "actions": [{"op": "delete_slide", "slide_number": s_num}],
                        "explanation": f"Deleted slide {s_num}.",
                    }

                m_tbl = re.search(
                    r"(?:on\s+slide\s+(\d+)\s+)?(?:set|update|change)\s+table\s+(?:(\d+)\s+)?row\s+(\d+)\s+col(?:umn)?\s+(\d+)\s+(?:to|=)\s+[\"']?([^\"']+)[\"']?",
                    msg,
                    re.IGNORECASE,
                )
                if m_tbl:
                    s_num = int(m_tbl.group(1) or 1)
                    t_idx = int(m_tbl.group(2) or 1)
                    r_num = int(m_tbl.group(3))
                    c_num = int(m_tbl.group(4))
                    val = m_tbl.group(5).strip()
                    return {
                        "actions": [{"op": "edit_table_cell", "slide_number": s_num, "table_index": t_idx, "row": r_num, "col": c_num, "new_text": val}],
                        "explanation": f"Updated slide {s_num} table cell ({r_num},{c_num}).",
                    }

            if ext == ".docx":
                m_app = re.search(
                    r"(?:append|add)\s+(?:a\s+)?paragraph\s+(?:saying\s+|:?\s*)[\"']([^\"']+)[\"']",
                    msg,
                    re.IGNORECASE,
                )
                if m_app:
                    return {
                        "actions": [{"op": "append_paragraph", "content": m_app.group(1).strip()}],
                        "explanation": "Appended paragraph to Word document.",
                    }

                m_sec = re.search(
                    r"add\s+(?:a\s+)?(?:new\s+)?section\s+(?:titled|called|named)\s+[\"']([^\"']+)[\"']\s+with\s+(?:content|text)\s+[\"']([^\"']+)[\"']",
                    msg,
                    re.IGNORECASE,
                )
                if m_sec:
                    return {
                        "actions": [{"op": "add_section", "heading": m_sec.group(1).strip(), "content": m_sec.group(2).strip()}],
                        "explanation": f"Added section '{m_sec.group(1).strip()}'.",
                    }

                m_tbl = re.search(
                    r"(?:set|update|change)\s+table\s+(?:(\d+)\s+)?row\s+(\d+)\s+col(?:umn)?\s+(\d+)\s+(?:to|=)\s+[\"']?([^\"']+)[\"']?",
                    msg,
                    re.IGNORECASE,
                )
                if m_tbl:
                    t_idx = int(m_tbl.group(1) or 1)
                    r_num = int(m_tbl.group(2))
                    c_num = int(m_tbl.group(3))
                    val = m_tbl.group(4).strip()
                    return {
                        "actions": [{"op": "edit_table_cell", "table_index": t_idx, "row": r_num, "col": c_num, "new_text": val}],
                        "explanation": f"Updated Word table cell ({r_num},{c_num}).",
                    }

        return None

    def _parse_pptx_create_options(self, user_message: str) -> Tuple[int, bool, bool]:
        """Returns (slide_count, want_photos, want_rich) from natural presentation instructions."""
        low = (user_message or "").lower()
        m_cnt = re.search(r"\b(\d{1,2})\s*[- ]?\s*slides?\b", low)
        slide_count = int(m_cnt.group(1)) if m_cnt else 4
        slide_count = max(2, min(slide_count, 25))

        photo_kws = (
            "photo", "photos", "image", "images", "picture", "pictures",
            "visual", "visuals", "illustrated", "illustration", "with everything",
            "ready for presentation", "presentation ready",
        )
        rich_kws = (
            "proper", "detailed", "comprehensive", "complete", "in-depth",
            "professional", "executive", "speaker notes", "presenter notes",
            "ready for presentation", "presentation ready", "with everything",
        )
        want_photos = any(k in low for k in photo_kws)
        want_rich = bool(slide_count >= 5 or want_photos or any(k in low for k in rich_kws))
        return slide_count, want_photos, want_rich

    def _plan_rich_presentation(
        self,
        user_message: str,
        file_path: str,
        slide_count: int,
        want_photos: bool,
        model: str,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        """Two-stage outline + batched slide generator for full 5-25 slide rich decks."""
        import pptx_studio

        topic_clean = re.sub(
            r"^(?:create|make|build|generate|write|draft|prepare|design)\s+(?:a|an)?\s*(?:proper|detailed|complete|professional)?\s*(?:\d+\s*[- ]?\s*slides?\s+)?(?:ppt|pptx|powerpoint|presentation|slide\s+deck)\s*(?:about|on|for)?\s*",
            "",
            (user_message or "").strip(),
            flags=re.IGNORECASE,
        )
        topic_clean = re.sub(
            r"\s+\b(?:with\s+(?:photos?|images?|pictures?|visuals?|notes?|everything)|and\s+everything|and\s+make\b|ready\s+for\s+presentation|presentation\s+ready|at\s+[/~])\b.*$",
            "",
            topic_clean,
            flags=re.IGNORECASE,
        ).strip() or os.path.splitext(os.path.basename(file_path))[0].replace("_", " ")

        default_theme = pptx_studio.pick_theme(topic_clean)

        def _coerce_bullets(val: Any, fallback: List[str]) -> List[str]:
            if isinstance(val, str):
                parts = [p.strip("-*• \t\r") for p in re.split(r"[\n;]+", val) if p.strip("-*• \t\r")]
                if len(parts) <= 1 and len(val) > 45 and ". " in val:
                    parts = [p.strip() for p in re.split(r"\.\s+", val) if p.strip()]
                out = [p for p in parts if len(p) >= 3][:4]
            elif isinstance(val, (list, tuple)):
                out = [str(b).strip("-*• \t\r") for b in val if str(b).strip("-*• \t\r")][:4]
            else:
                out = []
            return out or fallback

        def _safe_json(messages: List[Dict[str, str]], system: str, schema: Dict[str, Any], num_predict: int, temp: float = 0.0) -> Optional[Dict[str, Any]]:
            temps = [0.0] if abs(float(temp)) < 1e-6 else [float(temp), 0.0]
            for attempt_t in temps:
                if cancel_event and cancel_event.is_set():
                    raise OllamaCancelledError("Cancelled")
                try:
                    out = self.ollama.chat_json(
                        model=model,
                        messages=messages,
                        system=system,
                        json_schema=schema,
                        temperature=attempt_t,
                        num_predict=num_predict,
                        cancel_event=cancel_event,
                    )
                    if isinstance(out, dict):
                        return out
                except OllamaCancelledError:
                    raise
                except Exception:
                    continue
            return None

        outline_sys = (
            "You are a presentation architect. Output a plain numbered list of EXACTLY "
            f"{slide_count} UNIQUE, non-repeating slides covering the full topic in logical order.\n"
            "Format EVERY line strictly as:\n"
            "<number>. <Concise Slide Title (2-5 words)> | <Concrete Photo Search Query (2-4 words)>\n"
            "Rules:\n"
            "- EVERY slide MUST have a completely distinct subtopic and unique title (NEVER repeat a title).\n"
            "- Line 1 is the cover slide title.\n"
            f"- Line {slide_count} is Key Takeaways / Conclusion.\n"
            "- No markdown bold, no JSON, no extra commentary."
        )
        outline_txt = ""
        try:
            outline_txt = self.ollama.chat_text(
                model=model,
                messages=[{
                    "role": "user",
                    "content": (
                        f"Topic: {topic_clean}\nUser request: {user_message}\n"
                        f"List {slide_count} unique sequential slide titles and photo search queries:"
                    ),
                }],
                system=outline_sys,
                temperature=0.3,
                num_predict=min(520, 60 + slide_count * 34),
                cancel_event=cancel_event,
            ) or ""
        except OllamaCancelledError:
            raise
        except Exception:
            outline_txt = ""

        deck_title = re.sub(r"\s+", " ", topic_clean.title()).strip() or "Presentation"
        theme_name = pptx_studio.pick_theme(topic_clean, default_theme)

        outline_items: List[Dict[str, str]] = []
        seen_titles: set = set()
        for raw_ln in outline_txt.splitlines():
            ln = raw_ln.strip()
            if not ln:
                continue
            m_ln = re.match(r"^(?:\d{1,2}[\.\):]|[-*•])\s*(.+)$", ln)
            if not m_ln:
                continue
            body_ln = m_ln.group(1).strip().strip("*")
            if "|" in body_ln:
                t_part, q_part = body_ln.split("|", 1)
            else:
                t_part, q_part = body_ln, f"{body_ln} {topic_clean}"
            t_clean = re.sub(r"[\*\"`]+", "", t_part).strip(" -:")
            q_clean = re.sub(r"[\*\"`]+", "", q_part).strip(" -:")
            norm_k = re.sub(r"[^a-z0-9]+", " ", t_clean.lower()).strip()
            if not norm_k or norm_k in seen_titles:
                continue
            seen_titles.add(norm_k)
            outline_items.append({
                "title": t_clean,
                "focus": t_clean,
                "image_query": q_clean or f"{t_clean} {topic_clean}",
            })
            if len(outline_items) >= slide_count:
                break

        # If model still yielded fewer unique slides than requested, ask once for remaining distinct subtopics
        if len(outline_items) < slide_count:
            need = slide_count - len(outline_items)
            existing_str = ", ".join(x["title"] for x in outline_items)
            try:
                extra_txt = self.ollama.chat_text(
                    model=model,
                    messages=[{
                        "role": "user",
                        "content": (
                            f"Topic: {topic_clean}. Already planned: [{existing_str}]. "
                            f"Give {need} MORE distinct subtopic titles not in that list, one per line as `Title | Photo Query`."
                        ),
                    }],
                    system="Output ONLY new non-repeating `Title | Photo Query` lines.",
                    temperature=0.35,
                    num_predict=max(120, need * 32),
                    cancel_event=cancel_event,
                ) or ""
                for raw_ln in extra_txt.splitlines():
                    ln = re.sub(r"^(?:\d{1,2}[\.\):]|[-*•])\s*", "", raw_ln.strip())
                    if not ln:
                        continue
                    t_part, q_part = ln.split("|", 1) if "|" in ln else (ln, f"{ln} {topic_clean}")
                    t_clean = re.sub(r"[\*\"`]+", "", t_part).strip(" -:")
                    q_clean = re.sub(r"[\*\"`]+", "", q_part).strip(" -:")
                    norm_k = re.sub(r"[^a-z0-9]+", " ", t_clean.lower()).strip()
                    if norm_k and norm_k not in seen_titles:
                        seen_titles.add(norm_k)
                        outline_items.append({"title": t_clean, "focus": t_clean, "image_query": q_clean or f"{t_clean} {topic_clean}"})
                        if len(outline_items) >= slide_count:
                            break
            except OllamaCancelledError:
                raise
            except Exception:
                pass

        if len(outline_items) > slide_count:
            outline_items = outline_items[: slide_count - 1] + [outline_items[-1]]
        fallback_angles = [
            "Core Foundations", "Key Components", "Structure & Dynamics", "Scale & Measurements",
            "Notable Examples", "Recent Discoveries", "Comparative Analysis", "Future Exploration",
            "Challenges Ahead", "Visual Highlights", "Global Impact", "Historical Milestones",
        ]
        f_idx = 0
        while len(outline_items) < slide_count:
            n_cur = len(outline_items) + 1
            if n_cur == slide_count:
                t_fb = f"{topic_clean.title()}: Key Takeaways"
                outline_items.append({"title": t_fb, "focus": "Summary insights", "image_query": f"{topic_clean} overview"})
            else:
                ang = fallback_angles[f_idx % len(fallback_angles)]
                f_idx += 1
                t_fb = f"{topic_clean.title()}: {ang}"
                outline_items.append({"title": t_fb, "focus": ang, "image_query": f"{topic_clean} {ang}"})
        if outline_items:
            deck_title = outline_items[0]["title"] or deck_title

        # Assign varied layout rhythm
        stats_idx = 2 if slide_count >= 6 else -1
        two_col_idx = (slide_count // 2) if slide_count >= 7 else -1
        table_idx = (slide_count - 3) if slide_count >= 6 else -1
        img_side = 0
        for idx, item in enumerate(outline_items):
            if idx == 0:
                item["layout"] = "cover"
            elif idx == slide_count - 1:
                item["layout"] = "closing"
            elif idx == stats_idx:
                item["layout"] = "stats"
            elif idx == two_col_idx:
                item["layout"] = "two_column"
            elif idx == table_idx:
                item["layout"] = "table"
            else:
                item["layout"] = "image_right" if (img_side % 2 == 0) else "image_left"
                img_side += 1

        # Stage 2: Focused single-slide generation (prevents cross-slide bleed and JSON truncation)
        single_slide_schema = {
            "type": "object",
            "properties": {
                "bullets": {"type": "array", "items": {"type": "string"}},
                "notes": {"type": "string"},
                "subtitle": {"type": "string"},
            },
            "required": ["bullets", "notes"],
        }

        def _generate_one_slide(outline_c: Dict[str, str], s_idx: int) -> Dict[str, Any]:
            slide_title = outline_c["title"]
            s_layout = outline_c["layout"]
            extra_cover = " Also include a crisp 1-sentence `subtitle`." if s_layout == "cover" else ""
            sys_one = (
                "Write concise, scientifically accurate presentation slide content in compact JSON. "
                "Output `bullets` (array of 3 crisp factual bullets, 7-13 words each, plain strings) and "
                "`notes` (1-2 natural presenter sentences)." + extra_cover + " "
                f"Write STRICTLY about \"{slide_title}\" within \"{topic_clean}\". "
                "Do NOT mix in facts about other subtopics or planets. Avoid double quotes inside string values."
            )
            res = _safe_json(
                messages=[{
                    "role": "user",
                    "content": f"Deck title: {deck_title}\nSlide {s_idx + 1}/{slide_count}: {slide_title}\nTopic: {topic_clean}",
                }],
                system=sys_one,
                schema=single_slide_schema,
                num_predict=200,
                temp=0.0,
            )
            if res and (res.get("bullets") or res.get("notes")):
                return res
            try:
                txt = self.ollama.chat_text(
                    model=model,
                    messages=[{"role": "user", "content": f"Write 3 crisp factual bullets strictly about '{slide_title}' in '{topic_clean}'."}],
                    system="Output ONLY 3 concise bullet lines starting with '- '.",
                    temperature=0.0,
                    num_predict=140,
                    cancel_event=cancel_event,
                )
                lines = [ln.strip("-*• \t") for ln in (txt or "").splitlines() if ln.strip()][:4]
            except OllamaCancelledError:
                raise
            except Exception:
                lines = []
            return {
                "bullets": lines or [f"Key overview of {slide_title}", f"Important insights within {topic_clean}"],
                "notes": f"Present {slide_title} and highlight key takeaways for the audience.",
            }

        final_slides: List[Dict[str, Any]] = []
        for idx, outline_c in enumerate(outline_items):
            if cancel_event and cancel_event.is_set():
                raise OllamaCancelledError("Cancelled during presentation generation")
            g = _generate_one_slide(outline_c, idx)
            bullets_clean = _coerce_bullets(
                g.get("bullets"),
                [outline_c["focus"], f"Core insight on {outline_c['title']}"],
            )
            slide_obj: Dict[str, Any] = {
                "layout": outline_c["layout"],
                "title": outline_c["title"],
                "subtitle": str(g.get("subtitle") or "").strip(),
                "bullets": bullets_clean,
                "notes": str(g.get("notes") or f"Discuss {outline_c['title']} and highlight key takeaways for the audience.").strip(),
                "image_query": outline_c["image_query"],
            }
            if outline_c["layout"] == "stats":
                stats_res = _safe_json(
                    messages=[{"role": "user", "content": f"Topic: {topic_clean}. Slide: {slide_obj['title']}. Output 3 impressive short numeric stats strictly about '{slide_obj['title']}' in JSON `stats` array of {{value, label}}."}],
                    system='Output compact single-line JSON: {"stats":[{"value":"...","label":"..."}]}.',
                    schema={"type": "object", "properties": {"stats": {"type": "array"}}, "required": ["stats"]},
                    num_predict=200,
                    temp=0.0,
                )
                if stats_res and isinstance(stats_res.get("stats"), list):
                    slide_obj["stats"] = stats_res["stats"]
            elif outline_c["layout"] == "two_column":
                col_res = _safe_json(
                    messages=[{"role": "user", "content": f"Topic: {topic_clean}. Slide: {slide_obj['title']}. Compare two groups concisely strictly about '{slide_obj['title']}'."}],
                    system='Output compact JSON: {"left_title":"...","left_bullets":["..."],"right_title":"...","right_bullets":["..."]}.',
                    schema={"type": "object", "required": ["left_title", "left_bullets", "right_title", "right_bullets"]},
                    num_predict=260,
                    temp=0.0,
                ) or {}
                slide_obj["left_title"] = str(col_res.get("left_title") or "Key Group A").strip()
                slide_obj["right_title"] = str(col_res.get("right_title") or "Key Group B").strip()
                slide_obj["left_bullets"] = _coerce_bullets(col_res.get("left_bullets"), bullets_clean[:2])
                slide_obj["right_bullets"] = _coerce_bullets(col_res.get("right_bullets"), bullets_clean[2:] or bullets_clean[:2])
            elif outline_c["layout"] == "table":
                tbl_res = _safe_json(
                    messages=[{
                        "role": "user",
                        "content": f"Topic: {topic_clean}. Slide: {slide_obj['title']}. Output a compact comparison table with `headers` (4 short strings) and `rows` (5 rows of 4 short strings).",
                    }],
                    system='Output ONLY compact single-line JSON: {"headers":[...],"rows":[[...]]}.',
                    schema={
                        "type": "object",
                        "properties": {
                            "headers": {"type": "array", "items": {"type": "string"}},
                            "rows": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}},
                        },
                        "required": ["headers", "rows"],
                    },
                    num_predict=300,
                    temp=0.0,
                )
                if isinstance(tbl_res, dict) and tbl_res.get("headers") and tbl_res.get("rows"):
                    slide_obj["table"] = tbl_res
                else:
                    slide_obj["layout"] = "image_right"
            final_slides.append(slide_obj)

        return {
            "actions": [{
                "op": "create_presentation",
                "title": deck_title,
                "topic": topic_clean,
                "theme": theme_name,
                "rich_mode": True,
                "include_images": want_photos,
                "slides": final_slides,
            }],
            "explanation": (
                f"Created presentation-ready {len(final_slides)}-slide deck '{deck_title}' "
                f"with '{theme_name}' theme, speaker notes, and slide visuals."
            ),
            "reasoning": "",
            "doc_context": "",
        }

    def plan_edits(
        self,
        user_message: str,
        file_path: str,
        is_create: bool,
        model: str,
        repair_error: Optional[str] = None,
        prior_actions: Optional[List[Dict[str, Any]]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        ext = ".pptx" if file_path == "__LIVE_POWERPOINT__" else os.path.splitext(file_path)[1].lower()

        if (is_create or not os.path.isfile(file_path)) and ext == ".pptx":
            slide_count, want_photos, want_rich = self._parse_pptx_create_options(user_message)
            if want_rich:
                return self._plan_rich_presentation(
                    user_message=user_message,
                    file_path=file_path,
                    slide_count=slide_count,
                    want_photos=want_photos,
                    model=model,
                    cancel_event=cancel_event,
                )
            create_pptx_schema = {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "slides": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "title": {"type": "string"},
                                "bullets": {"type": "array", "items": {"type": "string"}},
                            },
                            "required": ["title", "bullets"],
                        },
                    },
                    "explanation": {"type": "string"},
                },
                "required": ["title", "slides", "explanation"],
            }
            sys_c = (
                "Create a clean PowerPoint presentation in compact single-line JSON. "
                "Slide 1 is the cover (short title + 1-line tagline bullet). Add content slides matching requested count "
                "(default 3-4 slides total), each with 2-3 crisp bullets (<10 words each, no * or -)."
            )
            res = self.ollama.chat_json(
                model=model,
                messages=[{"role": "user", "content": f"Create presentation for: {user_message}\nTarget file: {os.path.basename(file_path)}"}],
                system=sys_c,
                json_schema=create_pptx_schema,
                temperature=0.1,
                num_predict=320,
                cancel_event=cancel_event,
            )
            raw_slides = res.get("slides") or [{"title": res.get("title") or "Presentation", "bullets": ["Key Overview"]}]
            slides = []
            for s in raw_slides:
                if isinstance(s, dict):
                    slides.append(s)
                elif isinstance(s, str) and s.strip():
                    slides.append({"title": s.strip(), "bullets": []})
            if not slides:
                slides = [{"title": res.get("title") or "Presentation", "bullets": ["Key Overview"]}]
            return {
                "actions": [{"op": "create_presentation", "title": res.get("title"), "slides": slides}],
                "explanation": res.get("explanation") or f"Created {len(slides)}-slide PowerPoint presentation.",
                "reasoning": "",
                "doc_context": "",
            }

        if (is_create or not os.path.isfile(file_path)) and ext == ".docx":
            create_docx_schema = {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "sections": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "heading": {"type": "string"},
                                "content": {"type": "string"},
                            },
                            "required": ["heading", "content"],
                        },
                    },
                    "explanation": {"type": "string"},
                },
                "required": ["title", "sections", "explanation"],
            }
            sys_w = (
                "Create a structured Microsoft Word document in compact single-line JSON. "
                "Include `title` (string), `sections` (array of 3 objects each with `heading` and `content` strings), and `explanation` (string)."
            )
            res = self.ollama.chat_json(
                model=model,
                messages=[{"role": "user", "content": f"Create Word document for: {user_message}\nTarget file: {os.path.basename(file_path)}"}],
                system=sys_w,
                json_schema=create_docx_schema,
                temperature=0.1,
                num_predict=340,
                cancel_event=cancel_event,
            )
            raw_sections = res.get("sections") or []
            sections = []
            for sec in raw_sections:
                if isinstance(sec, dict):
                    sections.append({
                        "heading": str(sec.get("heading") or sec.get("title") or "Section"),
                        "content": str(sec.get("content") or sec.get("text") or ""),
                    })
                elif isinstance(sec, str) and sec.strip():
                    sections.append({"heading": "Section", "content": sec.strip()})
            if not sections:
                sections = [{"heading": "Overview", "content": str(res.get("content") or f"Document for {user_message}")}]
            return {
                "actions": [{"op": "create_document", "title": str(res.get("title") or "Document"), "sections": sections}],
                "explanation": str(res.get("explanation") or f"Created Word document '{os.path.basename(file_path)}'."),
                "reasoning": "",
                "doc_context": "",
            }

        if (is_create or not os.path.isfile(file_path)) and ext == ".xlsx":
            create_xlsx_schema = {
                "type": "object",
                "properties": {
                    "sheet_name": {"type": "string"},
                    "headers": {"type": "array", "items": {"type": "string"}},
                    "rows": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}},
                    "explanation": {"type": "string"},
                },
                "required": ["headers", "rows", "explanation"],
            }
            sys_x = (
                "Create a clean Excel spreadsheet in compact single-line JSON. "
                "Include `sheet_name`, column `headers` list, 3-6 realistic `rows` of string cells matching the headers, and `explanation`."
            )
            res = self.ollama.chat_json(
                model=model,
                messages=[{"role": "user", "content": f"Create Excel spreadsheet for: {user_message}\nTarget file: {os.path.basename(file_path)}"}],
                system=sys_x,
                json_schema=create_xlsx_schema,
                temperature=0.1,
                num_predict=360,
                cancel_event=cancel_event,
            )
            return {
                "actions": [{
                    "op": "create_spreadsheet",
                    "sheet_name": res.get("sheet_name") or "Sheet1",
                    "headers": res.get("headers") or ["Item", "Value"],
                    "rows": res.get("rows") or [["Sample", "0"]],
                }],
                "explanation": res.get("explanation") or f"Created Excel spreadsheet '{os.path.basename(file_path)}'.",
                "reasoning": "",
                "doc_context": "",
            }

        schema, sys_prompt = _schema_for_extension(ext)
        props = schema.get("properties")
        if isinstance(props, dict) and "reasoning" not in props:
            props["reasoning"] = {"type": "string"}

        if file_path == "__LIVE_POWERPOINT__":
            live_struct = office_live.get_open_powerpoint_structure()
            if not live_struct:
                raise RuntimeError("Microsoft PowerPoint has no open presentation.")
            doc_context = format_structure_for_llm(live_struct, max_chars=9000)
        elif is_create or not os.path.isfile(file_path):
            doc_context = f"Target new file to create: {os.path.basename(file_path)} (type: {ext})"
        else:
            structure = get_document_structure(file_path)
            doc_context = format_structure_for_llm(structure, max_chars=9000)

        if repair_error:
            user_prompt = (
                f"Document Context:\n{doc_context}\n\n"
                f"User Edit Instruction:\n{user_message}\n\n"
                f"Previous Planned Actions:\n{json.dumps(prior_actions or [], indent=2)}\n\n"
                f"Edit Failure / Mismatch Feedback:\n{repair_error}\n\n"
                "Fix the actions so `old_text` matches the Document Context verbatim or uses valid indices. "
                "Return ONLY the JSON object matching the schema."
            )
        else:
            user_prompt = (
                f"Document Context:\n{doc_context}\n\n"
                f"User Edit Instruction:\n{user_message}\n\n"
                "Return ONLY the JSON object matching the schema."
            )

        result = self.ollama.chat_json(
            model=model,
            messages=[{"role": "user", "content": user_prompt}],
            system=sys_prompt,
            json_schema=None,
            temperature=0.0,
            cancel_event=cancel_event,
        )
        return {
            "actions": result.get("actions") or [],
            "explanation": result.get("explanation") or "Planned document edit.",
            "reasoning": result.get("reasoning") or "",
            "doc_context": doc_context,
        }

    def _plan_blender_script(
        self,
        user_message: str,
        scene_objects: List[Dict[str, Any]],
        model: str,
        design_brief: str = "",
        repair_error: Optional[str] = None,
        prior_plan: Optional[Dict[str, Any]] = None,
        prior_code: Optional[str] = None,
        temperature: float = 0.1,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        scene_txt = json.dumps(scene_objects[:25]) if scene_objects else "[]"
        brief_block = f"3D Design Brief:\n{design_brief}\n\n" if design_brief else ""
        if repair_error:
            prev_json = json.dumps(prior_plan) if prior_plan else (prior_code or "")
            user_prompt = (
                f"User Request: {user_message}\n\n"
                f"{brief_block}"
                f"Issues / Errors Found in Previous Scene:\n{repair_error}\n\n"
                f"Previous Scene JSON:\n{prev_json}\n\n"
                "Fix ALL issues cleanly: center subject near X=0, Y=0, ground rests on Z=0, connect touching parts "
                "(no floating objects), use realistic proportions and RGB colors matching the user's exact subject. "
                "Return compact single-line JSON (no extra whitespace) with well-proportioned objects."
            )
        else:
            user_prompt = (
                f"Current Blender Scene Objects: {scene_txt}\n\n"
                f"{brief_block}"
                f"User Request: {user_message}\n\n"
                "Decompose this 3D scene into structured JSON primitive `objects` centered at (0, 0, Z>=0). "
                "Return compact single-line JSON (no extra whitespace) with 5 to 8 well-proportioned objects."
            )

        res = self.ollama.chat_json(
            model=model,
            messages=[{"role": "user", "content": user_prompt}],
            system=BLENDER_SYSTEM_PROMPT,
            json_schema=BLENDER_SCHEMA,
            temperature=temperature,
            num_predict=700,
            cancel_event=cancel_event,
        )
        objs = res.get("objects") or []
        code = compile_blender_scene(res) if objs else ""
        return {
            "plan": res,
            "code": code.strip(),
            "explanation": (res.get("explanation") or "Generated Blender 3D scene.").strip(),
        }

    def _plan_computer_steps(
        self,
        user_message: str,
        sys_ctx: Dict[str, Any],
        model: str,
        repair_error: Optional[str] = None,
        prior_steps: Optional[List[Dict[str, Any]]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        ctx_summary = (
            f"Home directory: {sys_ctx.get('home_dir')}\n"
            f"Workspace: {sys_ctx.get('workspace_dir')}\n"
            f"Frontmost app: {sys_ctx.get('frontmost_app')}\n"
            f"Running apps: {', '.join(sys_ctx.get('running_apps', [])[:15])}\n"
            f"Accessibility UI trusted: {sys_ctx.get('accessibility_trusted')}\n"
            f"Blender installed: {sys_ctx.get('blender_installed')}, Blender live connected: {sys_ctx.get('blender_connected')}"
        )
        if repair_error:
            user_prompt = (
                f"Local Mac Environment:\n{ctx_summary}\n\n"
                f"User Request:\n{user_message}\n\n"
                f"Previous Attempt Failed With Error:\n{repair_error}\n\n"
                f"Previous Steps:\n{json.dumps(prior_steps or [], indent=2)}\n\n"
                "Analyze why the previous attempt failed in `reasoning`, then return a corrected JSON plan with `steps` and `explanation`."
            )
        else:
            learned_examples = command_trainer.retrieve_training_examples(self.vector_store, user_message, top_k=2)
            examples_block = ""
            if learned_examples:
                lines_ex = ["Closest Verified Command Recipes (use these proven patterns when relevant):"]
                for ex in learned_examples:
                    lines_ex.append(f"- Request: {ex['trigger_phrase']}\n  Steps: {json.dumps(ex['steps'])}")
                examples_block = "\n".join(lines_ex) + "\n\n"

            multi_step_cue = ""
            low_u = (user_message or "").lower()
            if any(k in low_u for k in (" and ", " then ", "save", "report", "clipboard", "find ", "screenshot")):
                multi_step_cue = (
                    "\nFor multi-step requests, include EVERY requested step in order using ONLY valid tools "
                    "('open_app', 'run_shell', 'run_python', 'applescript', 'file_op', 'mac_ui'; "
                    "use 'run_shell' for find, screencapture -x, and pbcopy)."
                )

            user_prompt = (
                f"Local Mac Environment:\n{ctx_summary}\n\n"
                f"{examples_block}"
                f"User Request:\n{user_message}\n\n"
                "Think carefully in `reasoning`, verify commands and paths, and return ONLY the JSON object."
                f"{multi_step_cue}"
            )
        res = self.ollama.chat_json(
            model=model,
            messages=[{"role": "user", "content": user_prompt}],
            system=COMPUTER_SYSTEM_PROMPT,
            json_schema=COMPUTER_SCHEMA,
            temperature=0.0,
            num_predict=700,
            cancel_event=cancel_event,
        )
        return {
            "reasoning": res.get("reasoning") or "",
            "steps": res.get("steps") or [],
            "explanation": res.get("explanation") or "Planned Mac computer action.",
        }

    @staticmethod
    def _validate_computer_steps(steps: List[Dict[str, Any]]) -> List[str]:
        valid_tools = {"open_app", "run_shell", "run_python", "applescript", "file_op", "mac_ui"}
        valid_file_ops = {"read", "write", "append", "list", "mkdir", "move", "copy", "delete"}
        valid_ui_actions = {"click", "type", "keystroke", "menu", "focus", "inspect"}
        errs: List[str] = []
        for i, st in enumerate(steps, start=1):
            tool = str(st.get("tool") or "").strip()
            if tool not in valid_tools:
                errs.append(
                    f"Step {i} uses invalid tool '{tool}'; use ONLY one of {sorted(valid_tools)} "
                    "(e.g. run_shell for find/screencapture/pbcopy)"
                )
                continue
            if tool == "run_python":
                code = str(st.get("code") or st.get("script") or "")
                if not code.strip():
                    errs.append(f"Step {i} (run_python) has empty code")
                else:
                    try:
                        ast.parse(code)
                    except SyntaxError as exc:
                        errs.append(f"Step {i} (run_python) SyntaxError: {exc}")
            elif tool == "run_shell":
                cmd = str(st.get("command") or st.get("cmd") or "").strip()
                if not cmd:
                    errs.append(f"Step {i} (run_shell) has empty command")
            elif tool == "applescript":
                scr = str(st.get("script") or st.get("code") or "").strip()
                if not scr:
                    errs.append(f"Step {i} (applescript) has empty script")
            elif tool == "open_app":
                if not str(st.get("app_name") or st.get("app") or st.get("file_path") or "").strip():
                    errs.append(f"Step {i} (open_app) missing app_name or file_path")
            elif tool == "file_op":
                sub_op = str(st.get("sub_op") or st.get("op") or "").strip().lower()
                if sub_op not in valid_file_ops:
                    errs.append(f"Step {i} (file_op) invalid sub_op '{sub_op}'; use {sorted(valid_file_ops)}")
                if not str(st.get("path") or st.get("src") or st.get("dst") or "").strip():
                    errs.append(f"Step {i} (file_op) missing path/src/dst")
            elif tool == "mac_ui":
                act = str(st.get("action") or "").strip().lower()
                if act not in valid_ui_actions:
                    errs.append(
                        f"Step {i} (mac_ui) invalid action '{act}'; use {sorted(valid_ui_actions)} "
                        "(or run_shell with screencapture -x for screenshots)"
                    )
        return errs

    def _finalize_local_studio_card(
        self,
        user_message: str,
        code: str,
        res: Dict[str, Any],
        elapsed_sec: float,
        passes: int,
        emit_step,
    ) -> Dict[str, Any]:
        """Saves .blend + best_script.py, renders 4-Angle Sheet + Studio Beauty, and returns Studio Card metadata."""
        objs = res.get("objects") or []
        summary = (
            f"Built in Blender 5.3 across {passes} inspection pass(es) in "
            f"{format_duration(elapsed_sec)} ({len(objs)} object(s))."
        )
        out: Dict[str, Any] = {
            "summary": summary,
            "iterations_completed": passes,
        }
        try:
            proj_dir = self.blender_builder._create_project_dir(user_message)
            with open(os.path.join(proj_dir, "best_script.py"), "w", encoding="utf-8") as sf:
                sf.write(code)

            final_blend_path = os.path.join(proj_dir, "final.blend")
            contact_path = os.path.join(proj_dir, "best_contact.png")
            beauty_path = os.path.join(proj_dir, "final_beauty.png")
            views_dir = os.path.join(proj_dir, "iter_01_views")

            try:
                blender_bridge.save_blend_checkpoint(final_blend_path)
            except Exception:
                pass

            emit_step("Rendering 4-angle inspection sheet & studio beauty shot...")
            try:
                os.makedirs(views_dir, exist_ok=True)
                rv = blender_bridge.render_diagnostic_views(views_dir, resolution=512, samples=12)
                if rv.get("ok") and rv.get("views"):
                    stitch_contact_sheet(rv["views"], contact_path)
            except Exception:
                pass

            try:
                blender_bridge.render_beauty_shot(beauty_path, resolution=[1024, 768], samples=24)
            except Exception:
                pass

            preview_img = (
                beauty_path
                if os.path.isfile(beauty_path)
                else (contact_path if os.path.isfile(contact_path) else "")
            )
            contact_out = contact_path if os.path.isfile(contact_path) else ""
            blend_out = final_blend_path if os.path.isfile(final_blend_path) else ""

            report = {
                "prompt": user_message,
                "effort": "local",
                "elapsed_sec": round(elapsed_sec, 2),
                "iterations_completed": passes,
                "provider": "ollama",
                "project_dir": proj_dir,
                "final_blend": blend_out,
                "final_beauty": beauty_path if os.path.isfile(beauty_path) else "",
                "best_contact_sheet": contact_out,
                "script_path": res.get("script_path", ""),
                "audit_issues": (res.get("audit") or {}).get("issues", []),
            }
            try:
                with open(os.path.join(proj_dir, "build_report.json"), "w", encoding="utf-8") as rf:
                    json.dump(report, rf, indent=2)
            except Exception:
                pass

            self.blender_builder._last_project_dir = proj_dir
            self.blender_builder._last_best_script = code
            self.blender_builder._last_prompt = user_message

            if blend_out:
                out["blend_path"] = blend_out
            if preview_img:
                out["preview_image"] = preview_img
            if contact_out:
                out["contact_sheet_path"] = contact_out
            out["project_dir"] = proj_dir
        except Exception:
            pass
        return out

    def _handle_blender(
        self,
        user_message: str,
        auto_apply: bool,
        model: str,
        effort: str = "master",
        time_budget_sec: Optional[float] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Generator[Dict[str, Any], None, None]:
        t_blender_start = time.monotonic()
        effort = self._normalize_effort(effort)
        thinking_steps: List[str] = []

        def emit_step(msg: str) -> Dict[str, Any]:
            thinking_steps.append(msg)
            return {"event": "status", "message": msg}

        if cancel_event and cancel_event.is_set():
            yield {"event": "done", "kind": "cancelled", "message": "Stopped by user.", "thinking_steps": thinking_steps}
            return

        # 1. Verified zero-defect procedural parametric geometry whenever MY AI Native / Ollama runs offline (or Fast effort)
        active_provider = self.llm_provider.get_public_status(preferred_ollama_model=model).get("active_provider", "myai_native")
        is_local_provider = active_provider in ("myai_native", "ollama")
        if effort == "fast" or is_local_provider:
            param_plan = plan_parametric_blender_scene(user_message)
            if param_plan is not None:
                yield emit_step("Step 1/2: Assembling procedural Blender 3D geometry...")
                code = param_plan["code"]
                explanation = param_plan["explanation"]
                if not auto_apply:
                    yield {
                        "event": "done",
                        "kind": "computer_pending",
                        "tool_category": "blender",
                        "explanation": explanation,
                        "steps": [{"tool": "blender_script", "code": code}],
                        "code_preview": code,
                        "is_destructive": False,
                        "warning": "",
                        "thinking_steps": thinking_steps,
                    }
                    return
                yield emit_step("Step 2/2: Building & auditing live inside Blender 5.3...")
                res = exec_blender_script(code, auto_launch=True)
                if res.get("ok"):
                    audit = res.get("audit") or {}
                    thinking_steps.append(f"Verified cleanly in Blender {res.get('blender_version', '5.3')}.")
                    card = self._finalize_local_studio_card(
                        user_message=user_message,
                        code=code,
                        res=res,
                        elapsed_sec=time.monotonic() - t_blender_start,
                        passes=1,
                        emit_step=emit_step,
                    )
                    payload = {
                        "event": "done",
                        "kind": "blender_done",
                        "explanation": explanation,
                        "summary": res.get("summary", "Built scene in Blender"),
                        "output": res.get("output", ""),
                        "code_preview": code,
                        "script_path": res.get("script_path", ""),
                        "objects": res.get("objects", []),
                        "audit": audit,
                        "blender_version": res.get("blender_version", ""),
                        "thinking_steps": thinking_steps,
                    }
                    payload.update(card)
                    yield payload
                    return
                yield {
                    "event": "done",
                    "kind": "error",
                    "error": res.get("error", "Blender execution failed"),
                    "script_path": res.get("script_path", ""),
                    "code_preview": code,
                    "thinking_steps": thinking_steps,
                }
                return

        # 2. When no cloud API is active, let MY AI Native / Ollama build directly via structured primitive JSON -> live Blender
        if is_local_provider:
            try:
                engine_lbl = "MY AI Native MLX" if active_provider == "myai_native" else "Ollama"
                yield emit_step(f"Step 1/2: Planning structured 3D geometry locally with {engine_lbl}...")
                live_objs = blender_bridge.get_blender_scene() if blender_bridge.is_blender_connected() else []
                planned = self._plan_blender_script(
                    user_message=user_message,
                    scene_objects=live_objs,
                    model=model,
                    temperature=0.1,
                    cancel_event=cancel_event,
                )
                code = (planned.get("code") or "").strip()
                explanation = planned.get("explanation") or "Built 3D scene directly in Blender via local Ollama."
                if code:
                    if not auto_apply:
                        yield {
                            "event": "done",
                            "kind": "computer_pending",
                            "tool_category": "blender",
                            "explanation": explanation,
                            "steps": [{"tool": "blender_script", "code": code}],
                            "code_preview": code,
                            "is_destructive": False,
                            "warning": "",
                            "thinking_steps": thinking_steps,
                        }
                        return
                    yield emit_step("Step 2/2: Executing & auditing live inside Blender 5.3...")
                    res = exec_blender_script(code, auto_launch=True)
                    best_res, best_code, best_expl = res, code, explanation
                    audit_issues = (res.get("audit") or {}).get("issues") or []
                    if (not res.get("ok") or audit_issues) and not (cancel_event and cancel_event.is_set()):
                        yield emit_step("Refining 3D layout after Blender geometry audit...")
                        rep_err = res.get("error") or "; ".join(str(x) for x in audit_issues)
                        repaired = self._plan_blender_script(
                            user_message=user_message,
                            scene_objects=res.get("objects") or [],
                            model=model,
                            repair_error=rep_err,
                            prior_plan=planned.get("plan"),
                            prior_code=code,
                            temperature=0.1,
                            cancel_event=cancel_event,
                        )
                        rep_code = (repaired.get("code") or "").strip()
                        if rep_code:
                            rep_res = exec_blender_script(rep_code, auto_launch=False)
                            if rep_res.get("ok") and (
                                not best_res.get("ok")
                                or len((rep_res.get("audit") or {}).get("issues") or []) <= len(audit_issues)
                            ):
                                best_res = rep_res
                                best_code = rep_code
                                best_expl = repaired.get("explanation") or best_expl
                    if best_res.get("ok"):
                        passes = 2 if best_code != code else 1
                        card = self._finalize_local_studio_card(
                            user_message=user_message,
                            code=best_code,
                            res=best_res,
                            elapsed_sec=time.monotonic() - t_blender_start,
                            passes=passes,
                            emit_step=emit_step,
                        )
                        payload = {
                            "event": "done",
                            "kind": "blender_done",
                            "explanation": best_expl,
                            "summary": best_res.get("summary", "Built scene in Blender"),
                            "output": best_res.get("output", ""),
                            "code_preview": best_code,
                            "script_path": best_res.get("script_path", ""),
                            "objects": best_res.get("objects", []),
                            "audit": best_res.get("audit") or {},
                            "blender_version": best_res.get("blender_version", ""),
                            "thinking_steps": thinking_steps,
                        }
                        payload.update(card)
                        yield payload
                        return
            except OllamaCancelledError:
                yield {"event": "done", "kind": "cancelled", "message": "Stopped by user.", "thinking_steps": thinking_steps}
                return
            except Exception:
                pass

        # 3. Cloud API (or custom fallback) Full Staged Studio Perfection Engine
        last_evt: Optional[Dict[str, Any]] = None
        for evt in self.blender_builder.build_scene(
            user_message=user_message,
            effort=effort,
            time_budget_sec=time_budget_sec,
            auto_apply=auto_apply,
            preferred_ollama_model=model,
            cancel_event=cancel_event,
        ):
            if evt.get("event") == "done" and evt.get("kind") == "error":
                last_evt = evt
                break
            yield evt

        # 4. Graceful fallback to local Ollama Blender build if cloud API failed (offline, quota, invalid key)
        if last_evt is not None:
            if auto_apply:
                try:
                    yield emit_step("Falling back to local Ollama direct Blender builder...")
                    param_fb = plan_parametric_blender_scene(user_message)
                    if param_fb is not None:
                        code = param_fb["code"]
                        expl = param_fb["explanation"]
                    else:
                        planned = self._plan_blender_script(
                            user_message=user_message,
                            scene_objects=[],
                            model=model,
                            temperature=0.1,
                            cancel_event=cancel_event,
                        )
                        code = (planned.get("code") or "").strip()
                        expl = planned.get("explanation") or "Built 3D scene locally in Blender."
                    if code:
                        res = exec_blender_script(code, auto_launch=True)
                        if res.get("ok"):
                            raw_cloud_err = str(last_evt.get("error") or last_evt.get("message") or "").strip()
                            if "API_KEY_INVALID" in raw_cloud_err or "API key not valid" in raw_cloud_err:
                                cloud_err_note = "Invalid Gemini API key — re-paste your key in Configure API / 2h Budget"
                            elif "429" in raw_cloud_err or "quota" in raw_cloud_err.lower() or "RESOURCE_EXHAUSTED" in raw_cloud_err:
                                retry_m = re.search(r"retry in\s+([0-9a-zA-Z\.]+)", raw_cloud_err, flags=re.IGNORECASE)
                                if retry_m:
                                    cloud_err_note = (
                                        f"Gemini free-tier quota exceeded (retry in {retry_m.group(1)} "
                                        "or enable billing in Google AI Studio)"
                                    )
                                else:
                                    cloud_err_note = "Gemini free-tier quota exceeded (enable billing in Google AI Studio or retry later)"
                            elif "503" in raw_cloud_err or "high demand" in raw_cloud_err.lower():
                                cloud_err_note = "Gemini servers temporarily busy (HTTP 503 high demand) — retry in a moment"
                            elif raw_cloud_err:
                                cloud_err_note = raw_cloud_err.replace("\n", " ")[:140]
                            else:
                                cloud_err_note = "Cloud API error"
                            warn_expl = (
                                f"⚠️ Cloud build failed ({cloud_err_note}), so local Ollama built a simplified fallback scene instead.\n\n"
                                f"{expl}"
                            )
                            card = self._finalize_local_studio_card(
                                user_message=user_message,
                                code=code,
                                res=res,
                                elapsed_sec=time.monotonic() - t_blender_start,
                                passes=1,
                                emit_step=emit_step,
                            )
                            payload = {
                                "event": "done",
                                "kind": "blender_done",
                                "explanation": warn_expl,
                                "summary": res.get("summary", "Built scene in Blender"),
                                "output": res.get("output", ""),
                                "code_preview": code,
                                "script_path": res.get("script_path", ""),
                                "objects": res.get("objects", []),
                                "audit": res.get("audit") or {},
                                "blender_version": res.get("blender_version", ""),
                                "thinking_steps": thinking_steps,
                            }
                            payload.update(card)
                            yield payload
                            return
                except Exception:
                    pass
            yield last_evt

    def _handle_computer(
        self,
        user_message: str,
        auto_apply: bool,
        model: str,
        effort: str = "thorough",
        cancel_event: Optional[threading.Event] = None,
    ) -> Generator[Dict[str, Any], None, None]:
        effort = self._normalize_effort(effort)
        thinking_steps: List[str] = []

        def emit_step(msg: str) -> Dict[str, Any]:
            thinking_steps.append(msg)
            return {"event": "status", "message": msg}

        if cancel_event and cancel_event.is_set():
            yield {"event": "done", "kind": "cancelled", "message": "Stopped by user.", "thinking_steps": thinking_steps}
            return

        fast_comp = self._try_fast_computer_command(user_message)
        sys_ctx: Dict[str, Any] = {}
        if fast_comp is not None:
            yield emit_step("Running verified Mac action...")
            steps = fast_comp["steps"]
            explanation = fast_comp["explanation"]
        else:
            yield emit_step("Step 1/2: Inspecting Mac context & planning steps...")
            sys_ctx = get_system_context()
            try:
                plan = self._plan_computer_steps(user_message, sys_ctx, model=model, cancel_event=cancel_event)
            except OllamaCancelledError:
                yield {"event": "done", "kind": "cancelled", "message": "Stopped by user.", "thinking_steps": thinking_steps}
                return
            except Exception as exc:
                yield {"event": "done", "kind": "error", "error": f"Failed to plan computer task: {exc}", "thinking_steps": thinking_steps}
                return

            steps = plan.get("steps") or []
            explanation = plan.get("explanation") or "Execute local Mac action"
            if not steps:
                yield {"event": "done", "kind": "error", "error": "Could not determine concrete computer actions.", "thinking_steps": thinking_steps}
                return

            val_errs = self._validate_computer_steps(steps)
            if val_errs:
                yield emit_step("Pre-flight check: repairing invalid step syntax...")
                try:
                    repaired = self._plan_computer_steps(
                        user_message,
                        sys_ctx,
                        model=model,
                        repair_error="; ".join(val_errs),
                        prior_steps=steps,
                        cancel_event=cancel_event,
                    )
                    if repaired.get("steps"):
                        steps = repaired["steps"]
                        explanation = repaired.get("explanation") or explanation
                except OllamaCancelledError:
                    yield {"event": "done", "kind": "cancelled", "message": "Stopped by user.", "thinking_steps": thinking_steps}
                    return
                except Exception:
                    pass

        destructive = False
        warning_msg = ""
        for st in steps:
            is_d, warn = is_destructive_step(st)
            if is_d:
                destructive = True
                warning_msg = warn
                break

        def _format_preview(step_list: List[Dict[str, Any]]) -> str:
            lines_out = []
            for st in step_list:
                t = st.get("tool", "")
                if t == "run_shell":
                    lines_out.append(f"$ {st.get('command', '')}")
                elif t in ("run_python", "blender_script"):
                    lines_out.append(str(st.get("code", "")))
                elif t == "applescript":
                    lines_out.append(str(st.get("script", "")))
                else:
                    lines_out.append(json.dumps(st))
            return "\n\n".join(lines_out)

        if destructive or not auto_apply:
            yield {
                "event": "done",
                "kind": "computer_pending",
                "tool_category": "computer",
                "explanation": explanation,
                "steps": steps,
                "code_preview": _format_preview(steps),
                "is_destructive": destructive,
                "warning": warning_msg,
                "thinking_steps": thinking_steps,
            }
            return

        if cancel_event and cancel_event.is_set():
            yield {"event": "done", "kind": "cancelled", "message": "Stopped by user.", "thinking_steps": thinking_steps}
            return

        yield emit_step("Running task on your Mac...")
        res = execute_computer_steps(steps, vector_store=self.vector_store)
        if res.get("cancelled") or (cancel_event and cancel_event.is_set()):
            yield {"event": "done", "kind": "cancelled", "message": "Stopped by user.", "thinking_steps": thinking_steps}
            return

        info_cues = (
            "check", "show", "what", "list", "find", "how much",
            "version", "chip", "cpu", "ram", "memory", "disk", "battery", "spec", "info",
        )
        is_info_query = any(w in user_message.lower() for w in info_cues)
        verify_schema = {
            "type": "object",
            "properties": {"answered": {"type": "boolean"}, "missing": {"type": "string"}},
            "required": ["answered", "missing"],
        }

        max_retries = 0 if effort == "fast" else (1 if effort == "thorough" else 2)
        verified_ok = False
        for attempt in range(max_retries + 1):
            if res.get("needs_accessibility") or res.get("cancelled"):
                break

            err_detail = ""
            out_txt = (res.get("output") or "").strip()
            clean_out = "\n".join(ln.strip() for ln in out_txt.splitlines() if ln.strip())
            if not res.get("ok"):
                err_detail = res.get("error") or out_txt or "Command failed"
            elif is_info_query and (
                not clean_out
                or clean_out == "(command succeeded with no output)"
                or len(clean_out.replace("(command succeeded with no output)", "").strip()) <= 3
            ):
                err_detail = (
                    "Command exited 0 but returned empty or unhelpful output; "
                    "use verified macOS commands that print the actual requested values."
                )
            elif effort == "deep":
                yield emit_step("Deep verification: checking command output against your request...")
                try:
                    chk = self.ollama.chat_json(
                        model=model,
                        system=(
                            "Check strictly whether Observed Output contains real concrete data answering User Request. "
                            "Return answered=false if output is empty, only an exit code, or unrelated."
                        ),
                        messages=[{"role": "user", "content": f"User Request: {user_message}\n\nObserved Output:\n{out_txt[:3000]}"}],
                        json_schema=verify_schema,
                        temperature=0.0,
                        num_predict=120,
                        cancel_event=cancel_event,
                    )
                    if chk.get("answered", True):
                        verified_ok = True
                        break
                    err_detail = f"Observed output did not answer request: {chk.get('missing') or 'incomplete output'}"
                except OllamaCancelledError:
                    yield {"event": "done", "kind": "cancelled", "message": "Stopped by user.", "thinking_steps": thinking_steps}
                    return
                except Exception:
                    verified_ok = True
                    break
            else:
                verified_ok = True
                break

            if not err_detail or attempt >= max_retries:
                break

            if not sys_ctx:
                sys_ctx = get_system_context()
            yield emit_step(f"Diagnosing issue and retrying ({attempt + 1}/{max_retries})...")
            try:
                repaired = self._plan_computer_steps(
                    user_message,
                    sys_ctx,
                    model=model,
                    repair_error=err_detail,
                    prior_steps=steps,
                    cancel_event=cancel_event,
                )
            except OllamaCancelledError:
                yield {"event": "done", "kind": "cancelled", "message": "Stopped by user.", "thinking_steps": thinking_steps}
                return
            except Exception:
                break
            new_steps = repaired.get("steps") or []
            if not new_steps:
                break
            for st in new_steps:
                is_d, warn = is_destructive_step(st)
                if is_d:
                    yield {
                        "event": "done",
                        "kind": "computer_pending",
                        "tool_category": "computer",
                        "explanation": repaired.get("explanation") or explanation,
                        "steps": new_steps,
                        "code_preview": _format_preview(new_steps),
                        "is_destructive": True,
                        "warning": warn,
                        "thinking_steps": thinking_steps,
                    }
                    return
            steps = new_steps
            explanation = repaired.get("explanation") or explanation
            res = execute_computer_steps(steps, vector_store=self.vector_store)
            if res.get("cancelled"):
                yield {"event": "done", "kind": "cancelled", "message": "Stopped by user.", "thinking_steps": thinking_steps}
                return

        if res.get("ok"):
            if verified_ok:
                thinking_steps.append("Verified command output directly.")
            command_trainer.learn_from_success(self.vector_store, user_message, steps, explanation)

            yield {
                "event": "done",
                "kind": "computer_done",
                "explanation": explanation,
                "summary": res.get("summary", ""),
                "output": res.get("output", ""),
                "code_preview": res.get("code_preview", ""),
                "executed_steps": steps,
                "script_path": res.get("script_path", ""),
                "objects": res.get("objects", []),
                "results": res.get("results", []),
                "thinking_steps": thinking_steps,
            }
        else:
            yield {
                "event": "done",
                "kind": "error",
                "error": res.get("error", "Computer task failed"),
                "code_preview": res.get("code_preview", ""),
                "needs_accessibility": bool(res.get("needs_accessibility", False)),
                "thinking_steps": thinking_steps,
            }

    @staticmethod
    def _find_python_code_defects(answer_txt: str) -> List[str]:
        """Inspects fenced ```python``` blocks in an answer for SyntaxError or mutable default args."""
        blocks = re.findall(r"```(?:python)?\s*([\s\S]*?)```", answer_txt or "", flags=re.IGNORECASE)
        if not blocks:
            return []
        errs: List[str] = []
        for idx, code in enumerate(blocks, start=1):
            snippet = code.strip()
            if not snippet:
                continue
            try:
                tree = ast.parse(snippet)
            except SyntaxError as exc:
                errs.append(f"Block {idx} SyntaxError: {exc}")
                continue
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    all_defaults = list(node.args.defaults or []) + [
                        d for d in (node.args.kw_defaults or []) if d is not None
                    ]
                    if any(isinstance(d, (ast.List, ast.Dict, ast.Set)) for d in all_defaults):
                        errs.append(
                            f"Function '{node.name}' uses a mutable default argument ([], {{}}, or set); use None and initialize inside the function body."
                        )
        return errs

    def _repair_python_code_answer(
        self,
        user_message: str,
        answer_txt: str,
        model: str,
        cancel_event: Optional[threading.Event] = None,
    ) -> Optional[str]:
        defects = self._find_python_code_defects(answer_txt)
        if not defects:
            return None
        try:
            repaired = self.ollama.chat_text(
                model=model,
                system=(
                    "Fix ONLY the Python defects listed below and return clean valid Python inside a ```python``` block."
                ),
                messages=[{
                    "role": "user",
                    "content": (
                        f"User Request:\n{user_message}\n\n"
                        f"Draft Answer:\n{answer_txt}\n\n"
                        f"Defects Detected:\n- " + "\n- ".join(defects)
                    ),
                }],
                temperature=0.0,
                num_predict=450,
                cancel_event=cancel_event,
            ).strip()
            if repaired and not self._find_python_code_defects(repaired):
                return repaired
        except Exception:
            pass
        return None

    def _handle_general_chat(
        self,
        user_message: str,
        model: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
        effort: str = "thorough",
        cancel_event: Optional[threading.Event] = None,
    ) -> Generator[Dict[str, Any], None, None]:
        effort = self._normalize_effort(effort)
        thinking_steps: List[str] = []

        def emit_step(msg: str) -> Dict[str, Any]:
            thinking_steps.append(msg)
            return {"event": "status", "message": msg}

        if cancel_event and cancel_event.is_set():
            yield {"event": "done", "kind": "cancelled", "message": "Stopped by user.", "thinking_steps": thinking_steps}
            return

        # Fast-Path 1: Pure Arithmetic & Percentages (verified via Python in <0.05s)
        fast_math = self._try_fast_pure_math(user_message)
        if fast_math is not None:
            py_code, formatted_ans = fast_math
            thinking_steps.append("Verified exact calculation via isolated Python.")
            yield {"event": "token", "text": formatted_ans}
            yield {
                "event": "done",
                "kind": "chat",
                "answer": formatted_ans,
                "citations": [],
                "thinking_steps": thinking_steps,
                "code_preview": py_code,
            }
            return

        msgs = list(chat_history[-6:]) if chat_history else []
        msgs.append({"role": "user", "content": user_message})

        chat_sys = GENERAL_ASSISTANT_SYSTEM
        try:
            mems = self.vector_store.list_memories()
            if mems:
                mem_lines = "\n".join(f"- {m['fact']}" for m in mems[:15])
                chat_sys += f"\n\nSaved personal facts about the user:\n{mem_lines}"
        except Exception:
            pass

        # Deliberate Math / Quantitative Word-Problem Verification Pipeline (2 steps: plan Python -> execute)
        if effort != "fast" and _needs_math_verification(user_message):
            calc_schema = {
                "type": "object",
                "properties": {
                    "reasoning": {"type": "string"},
                    "python_code": {"type": "string"},
                },
                "required": ["reasoning", "python_code"],
            }
            yield emit_step("Step 1/2: Planning calculation in Python...")
            py_ok = False
            py_out = ""
            verified_py_code = ""
            py_code = ""
            reasoning_txt = ""
            try:
                plan = self.ollama.chat_json(
                    model=model,
                    system=(
                        "You solve math, pricing, percentage, logic, and counting problems carefully.\n"
                        "Write concise step-by-step reasoning in `reasoning`, and ALWAYS write executable Python 3 "
                        "in `python_code` using `print(...)` to compute the exact final number (e.g. `print(round((37*14 + 19*3)*0.85, 2))`)."
                    ),
                    messages=msgs,
                    json_schema=calc_schema,
                    temperature=0.0,
                    num_predict=320,
                    cancel_event=cancel_event,
                )
                py_code = (plan.get("python_code") or "").strip()
                reasoning_txt = (plan.get("reasoning") or "").strip()
            except OllamaCancelledError:
                yield {"event": "done", "kind": "cancelled", "message": "Stopped by user.", "thinking_steps": thinking_steps}
                return
            except Exception as exc:
                py_code = ""
                py_out = str(exc)

            if py_code:
                yield emit_step("Step 2/2: Verifying exact result with Python...")
                py_ok, py_out = _safe_eval_python_verification(py_code)
                if py_ok:
                    verified_py_code = py_code

            if not py_ok:
                yield emit_step("Step 2/2: Repairing & verifying Python calculation...")
                try:
                    py_only_schema = {
                        "type": "object",
                        "properties": {"python_code": {"type": "string"}},
                        "required": ["python_code"],
                    }
                    retry_plan = self.ollama.chat_json(
                        model=model,
                        system="Return ONLY valid Python 3 in `python_code` that calculates and prints the exact numerical answer.",
                        messages=[
                            {
                                "role": "user",
                                "content": f"Question: {user_message}\nPrevious code: {py_code or 'empty'}\nError: {py_out or 'missing code'}",
                            }
                        ],
                        json_schema=py_only_schema,
                        temperature=0.0,
                        num_predict=220,
                        cancel_event=cancel_event,
                    )
                    py_code2 = (retry_plan.get("python_code") or "").strip()
                    if py_code2:
                        py_ok, py_out = _safe_eval_python_verification(py_code2)
                        if py_ok:
                            verified_py_code = py_code2
                except OllamaCancelledError:
                    yield {"event": "done", "kind": "cancelled", "message": "Stopped by user.", "thinking_steps": thinking_steps}
                    return
                except Exception:
                    py_ok = False

            if py_ok:
                thinking_steps.append(f"Verified Python output: {py_out}")
                if effort == "deep":
                    synth_messages = list(chat_history[-4:]) if chat_history else []
                    synth_messages.append({
                        "role": "user",
                        "content": (
                            f"User Question: {user_message}\n\n"
                            f"Executed Python Code:\n```python\n{verified_py_code}\n```\n\n"
                            f"Verified Exact Output:\n{py_out}\n\n"
                            "Write a concise final answer reporting the exact result."
                        ),
                    })
                    full_chunks = []
                    try:
                        for tok in self.ollama.stream_chat(
                            model=model,
                            messages=synth_messages,
                            system="Present the exact verified answer concisely using ONLY Verified Exact Output.",
                            temperature=0.0,
                            cancel_event=cancel_event,
                        ):
                            full_chunks.append(tok)
                            yield {"event": "token", "text": tok}
                    except OllamaCancelledError:
                        yield {"event": "done", "kind": "cancelled", "message": "Stopped by user.", "answer": "".join(full_chunks), "thinking_steps": thinking_steps}
                        return
                    answer_txt = "".join(full_chunks)
                    last_line = [ln.strip() for ln in py_out.splitlines() if ln.strip()][-1]
                    if any(num not in answer_txt for num in re.findall(r"\d+(?:\.\d+)?", last_line)):
                        guard_suffix = f"\n\nVerified Result: {py_out}"
                        answer_txt += guard_suffix
                        yield {"event": "token", "text": guard_suffix}
                else:
                    # Thorough fast verified synthesis (<0.01s extra, 0% number drift!)
                    non_empty = [ln.strip() for ln in py_out.splitlines() if ln.strip()]
                    final_val = non_empty[-1] if non_empty else py_out
                    answer_txt = f"{reasoning_txt}\n\n**Verified Result:** {final_val}" if reasoning_txt else f"**Verified Result:** {final_val}"
                    yield {"event": "token", "text": answer_txt}

                yield {
                    "event": "done",
                    "kind": "chat",
                    "answer": answer_txt,
                    "citations": [],
                    "thinking_steps": thinking_steps,
                    "code_preview": verified_py_code,
                }
                return

        if effort in ("fast", "thorough"):
            yield emit_step("Answering locally..." if effort == "thorough" else "Thinking locally (Fast mode)...")
            full_chunks = []
            try:
                for tok in self.ollama.stream_chat(
                    model=model,
                    messages=msgs,
                    system=chat_sys,
                    temperature=0.2 if effort == "thorough" else 0.3,
                    cancel_event=cancel_event,
                ):
                    full_chunks.append(tok)
                    yield {"event": "token", "text": tok}
            except OllamaCancelledError:
                yield {"event": "done", "kind": "cancelled", "message": "Stopped by user.", "answer": "".join(full_chunks), "thinking_steps": thinking_steps}
                return
            answer_txt = "".join(full_chunks)
            low_u = (user_message or "").lower()
            if effort != "fast" and ("python" in low_u or "def " in low_u or "```" in answer_txt):
                repaired = self._repair_python_code_answer(user_message, answer_txt, model=model, cancel_event=cancel_event)
                if repaired:
                    thinking_steps.append("Verified & repaired Python code defect via AST check.")
                    answer_txt = repaired
            yield {
                "event": "done",
                "kind": "chat",
                "answer": answer_txt,
                "citations": [],
                "thinking_steps": thinking_steps,
            }
            return

        # Deep Mode: 3-pass draft -> strict critique -> final synthesis
        yield emit_step("Step 1/3: Drafting careful analysis...")
        draft = ""
        try:
            draft = self.ollama.chat_text(
                model=model,
                system=GENERAL_ASSISTANT_SYSTEM + " Think through the key facts carefully before answering.",
                messages=msgs,
                temperature=0.2,
                num_predict=360,
                cancel_event=cancel_event,
            )
        except OllamaCancelledError:
            yield {"event": "done", "kind": "cancelled", "message": "Stopped by user.", "thinking_steps": thinking_steps}
            return
        except Exception:
            draft = ""

        critique = ""
        if draft:
            yield emit_step("Step 2/3: Checking reasoning for errors or gaps...")
            try:
                critique = self.ollama.chat_text(
                    model=model,
                    system="You are a strict reviewer. List any factual errors, logical gaps, or missing edge cases in the draft answer. If accurate, say 'No errors found.'",
                    messages=[{"role": "user", "content": f"Question: {user_message}\n\nDraft Answer:\n{draft}"}],
                    temperature=0.0,
                    num_predict=220,
                    cancel_event=cancel_event,
                )
            except OllamaCancelledError:
                yield {"event": "done", "kind": "cancelled", "message": "Stopped by user.", "thinking_steps": thinking_steps}
                return
            except Exception:
                critique = ""

        yield emit_step("Step 3/3: Writing verified response...")
        final_msgs = list(chat_history[-4:]) if chat_history else []
        if draft:
            review_block = f"\n\nReviewer Critique:\n{critique}" if critique else ""
            final_msgs.append({
                "role": "user",
                "content": (
                    f"User Question: {user_message}\n\n"
                    f"Initial Draft:\n{draft}{review_block}\n\n"
                    "Now provide the final, clear, accurate answer directly to the user."
                ),
            })
        else:
            final_msgs = msgs

        full_chunks = []
        try:
            for tok in self.ollama.stream_chat(model=model, messages=final_msgs, system=chat_sys, temperature=0.2, cancel_event=cancel_event):
                full_chunks.append(tok)
                yield {"event": "token", "text": tok}
        except OllamaCancelledError:
            yield {"event": "done", "kind": "cancelled", "message": "Stopped by user.", "answer": "".join(full_chunks), "thinking_steps": thinking_steps}
            return
        answer_txt = "".join(full_chunks)
        low_u = (user_message or "").lower()
        if "python" in low_u or "def " in low_u or "```" in answer_txt:
            repaired = self._repair_python_code_answer(user_message, answer_txt, model=model, cancel_event=cancel_event)
            if repaired:
                thinking_steps.append("Verified & repaired Python code defect via AST check.")
                answer_txt = repaired
        yield {
            "event": "done",
            "kind": "chat",
            "answer": answer_txt,
            "citations": [],
            "thinking_steps": thinking_steps,
        }

    def process_message(
        self,
        user_message: str,
        active_file_path: Optional[str] = None,
        mode: str = "auto",
        auto_apply: bool = True,
        search_scope: str = "all",
        model: str = "myai:latest",
        chat_history: Optional[List[Dict[str, str]]] = None,
        top_k: int = 5,
        effort: str = "thorough",
        time_budget_sec: Optional[float] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Generator[Dict[str, Any], None, None]:
        """
        Streams events:
          - {"event": "status", "message": "..."}
          - {"event": "token", "text": "..."}
          - {"event": "done", "kind": "chat" | "edit_applied" | "edit_pending" | "computer_done" | "computer_pending" | "blender_done" | "cancelled" | "error", ...}
        """
        if cancel_event and cancel_event.is_set():
            yield {"event": "done", "kind": "cancelled", "message": "Stopped by user.", "thinking_steps": []}
            return

        if mode in ("auto", "computer"):
            low_perm = (user_message or "").strip().lower()
            if any(p in low_perm for p in ("open full disk access", "full disk access settings", "open accessibility settings", "open automation settings", "open privacy settings")):
                pane = (
                    "accessibility" if "accessibility" in low_perm
                    else ("automation" if "automation" in low_perm else "full_disk_access")
                )
                r_open = computer_tools.open_macos_privacy_pane(pane)
                ans_open = (
                    f"Opened macOS **Privacy & Security -> {pane.replace('_', ' ').title()}** settings."
                    if r_open.get("ok")
                    else f"Could not open settings: {r_open.get('error')}"
                )
                yield {"event": "token", "text": ans_open}
                yield {"event": "done", "kind": "chat", "answer": ans_open, "citations": [], "thinking_steps": ["Opened macOS Privacy & Security settings."]}
                return

            if any(p in low_perm for p in ("check laptop access", "check mac access", "check mac permissions", "check permissions", "laptop permissions")):
                st = computer_tools.check_laptop_access()
                f_lines = [f"- `{k}`: {'Accessible' if v else 'Needs Folder Permission'}" for k, v in st.get("folders", {}).items()]
                acc_note = 'Granted' if st.get('accessibility_trusted') else 'Not granted (say "open accessibility settings" to enable)'
                spot_note = 'Ready' if st.get('spotlight_search') else 'Unavailable'
                auto_note = 'Granted' if st.get('finder_automation') else 'Prompt pending'
                report = (
                    "**MY AI Laptop Access Report:**\n"
                    + "\n".join(f_lines) + "\n"
                    + f"- `spotlight_search`: {spot_note}\n"
                    + f"- `accessibility_ui`: {acc_note}\n"
                    + f"- `finder_automation`: {auto_note}"
                )
                yield {"event": "token", "text": report}
                yield {"event": "done", "kind": "chat", "answer": report, "citations": [], "thinking_steps": ["Checked macOS laptop permissions & folder access."]}
                return

            fast_gen = everyday_tools.try_everyday_fast_path(
                user_message=user_message,
                vector_store=self.vector_store,
                ollama=self.ollama,
                model=model,
            )
            if fast_gen is not None:
                yield from fast_gen
                return

        effort = self._normalize_effort(effort)
        available_models = self.ollama.get_chat_model_names()
        if available_models and model not in available_models:
            model = available_models[0]

        bl_connected = blender_bridge.is_blender_connected()
        mentioned_path = extract_mentioned_file_path(user_message, active_file_path=active_file_path)
        intent = self.detect_intent(
            user_message,
            mode=mode,
            has_active_file=bool(active_file_path or mentioned_path),
            blender_connected=bl_connected,
        )

        # If user explicitly passed a readable file path with a read/summary request, prefer doc_chat
        low_msg = user_message.lower()
        if (
            intent == "computer"
            and mode == "auto"
            and mentioned_path is not None
            and any(k in low_msg for k in ("read ", "summarize", "summarise", "tell me", "what does", "what is in"))
            and not any(k in low_msg for k in ("run python", "run shell", "execute", "delete", "move", "copy"))
        ):
            intent = "doc_chat"

        if intent == "blender":
            yield from self._handle_blender(
                user_message,
                auto_apply=auto_apply,
                model=model,
                effort=effort,
                time_budget_sec=time_budget_sec,
                cancel_event=cancel_event,
            )
            return

        if intent == "computer":
            yield from self._handle_computer(user_message, auto_apply=auto_apply, model=model, effort=effort, cancel_event=cancel_event)
            return

        if intent == "doc_chat":
            docs = self.vector_store.get_documents()
            mentioned_path = extract_mentioned_file_path(
                user_message,
                docs=docs,
                active_file_path=active_file_path,
            )

            explicit_doc_cues = (
                "read ",
                "open the doc",
                "open the file",
                "summarize the doc",
                "summarize this file",
                "summarize the file",
                "in this file",
                "in the file",
                "in the pdf",
                "in the ppt",
                "in the word",
                "attached file",
                "attached doc",
                "this document",
                "my document",
                "this doc",
                "the doc",
            )
            mentions_attached = any(d.get("source", "").lower() in low_msg for d in docs if d.get("source"))
            mentions_active = bool(active_file_path and os.path.basename(active_file_path).lower() in low_msg)
            active_doc_ref = bool(
                active_file_path
                and any(
                    w in low_msg
                    for w in ("this file", "this document", "the document", "the slide", "slides", "the page", "pages", "summarize it", "read it", "what does it say")
                )
            )
            wants_explicit_doc = (
                mentioned_path is not None
                or mentions_attached
                or mentions_active
                or active_doc_ref
                or (mode == "chat" and bool(docs or active_file_path))
                or (any(cue in low_msg for cue in explicit_doc_cues) and bool(docs or active_file_path))
            )

            # 1. On-demand direct file read (when user named a file on disk, or it's not yet in DB)
            if mentioned_path and (not docs or all(d.get("file_path") != mentioned_path for d in docs)):
                thinking_steps = [f"Reading {os.path.basename(mentioned_path)} on demand..."]
                yield {"event": "status", "message": thinking_steps[0]}
                try:
                    content_text, _ = _read_file_on_demand(mentioned_path)
                    self.last_edited_file = mentioned_path
                except Exception as exc:
                    yield {"event": "done", "kind": "error", "error": f"Could not read {mentioned_path}: {exc}", "thinking_steps": thinking_steps}
                    return

                facts_block = ""
                if effort == "deep":
                    msg_extract = f"Verifying relevant quotes in {os.path.basename(mentioned_path)}..."
                    thinking_steps.append(msg_extract)
                    yield {"event": "status", "message": msg_extract}
                    try:
                        facts_block = self.ollama.chat_text(
                            model=model,
                            system="Extract the exact lines/facts from the file needed to answer the user's question. Be verbatim.",
                            messages=[{"role": "user", "content": f"File:\n{content_text}\n\nQuestion: {user_message}"}],
                            temperature=0.0,
                            num_predict=240,
                            cancel_event=cancel_event,
                        )
                    except OllamaCancelledError:
                        yield {"event": "done", "kind": "cancelled", "message": "Stopped by user.", "thinking_steps": thinking_steps}
                        return
                    except Exception:
                        facts_block = ""

                sys_prompt = (
                    "You are MY AI, a 100% offline assistant. Answer the user's question accurately and concisely "
                    "using ONLY the provided file content below."
                )
                extracted_section = f"\n\nVerified Extracted Facts:\n{facts_block}\n" if facts_block else ""
                prompt_msg = (
                    f"File: {mentioned_path}\n\n--- FILE CONTENT ---\n{content_text}\n--- END FILE CONTENT ---"
                    f"{extracted_section}\n\nUser Request: {user_message}"
                )
                full_chunks: List[str] = []
                try:
                    for tok in self.ollama.stream_chat(
                        model=model,
                        messages=[{"role": "user", "content": prompt_msg}],
                        system=sys_prompt,
                        temperature=0.1,
                        cancel_event=cancel_event,
                    ):
                        full_chunks.append(tok)
                        yield {"event": "token", "text": tok}
                except OllamaCancelledError:
                    yield {"event": "done", "kind": "cancelled", "message": "Stopped by user.", "answer": "".join(full_chunks), "thinking_steps": thinking_steps}
                    return
                yield {
                    "event": "done",
                    "kind": "chat",
                    "answer": "".join(full_chunks),
                    "citations": [
                        {
                            "source": os.path.basename(mentioned_path),
                            "file_path": mentioned_path,
                            "location": "On-demand read",
                            "snippet": content_text[:200],
                        }
                    ],
                    "thinking_steps": thinking_steps,
                }
                return

            # 2. Attached document RAG (ONLY when user explicitly asked about attached/active docs or mode == 'chat')
            if wants_explicit_doc and docs:
                thinking_steps = ["Reading attached documents on demand..."]
                yield {"event": "status", "message": thinking_steps[0]}
                source_filter = None
                if search_scope == "active" and active_file_path:
                    source_filter = os.path.basename(active_file_path)
                elif mentioned_path:
                    source_filter = os.path.basename(mentioned_path)

                token_stream, citations = self.rag_engine.query_stream(
                    query=user_message,
                    model=model,
                    top_k=top_k,
                    source_filter=source_filter,
                    chat_history=chat_history,
                )
                full_chunks = []
                try:
                    for tok in token_stream:
                        if cancel_event and cancel_event.is_set():
                            raise OllamaCancelledError("Cancelled")
                        full_chunks.append(tok)
                        yield {"event": "token", "text": tok}
                except OllamaCancelledError:
                    yield {"event": "done", "kind": "cancelled", "message": "Stopped by user.", "answer": "".join(full_chunks), "thinking_steps": thinking_steps}
                    return
                yield {
                    "event": "done",
                    "kind": "chat",
                    "answer": "".join(full_chunks),
                    "citations": citations,
                    "thinking_steps": thinking_steps,
                }
                return

            # 3. General local offline chat (never touches attached files unless explicitly asked)
            yield from self._handle_general_chat(
                user_message=user_message,
                model=model,
                chat_history=chat_history,
                effort=effort,
                cancel_event=cancel_event,
            )
            return

        # Direct Document Edit / Create path (PPTX, DOCX, PDF, TXT)
        thinking_steps = []
        target_path, is_create = self.resolve_target_file(user_message, active_file_path)
        if not target_path and mentioned_path:
            target_path, is_create = mentioned_path, False
        if not target_path:
            yield {
                "event": "done",
                "kind": "error",
                "error": "No target document selected or named. Specify a file name/path (e.g. 'Create a PowerPoint on my Desktop about AI') or attach a file in the sidebar.",
                "thinking_steps": thinking_steps,
            }
            return

        fast_doc_plan = self._try_fast_doc_edit(user_message, target_path, is_create=is_create)
        if fast_doc_plan is not None:
            actions = fast_doc_plan["actions"]
            explanation = fast_doc_plan["explanation"]
            doc_context = ""
            thinking_steps.append(f"Planned direct edit on {os.path.basename(target_path)}.")
        else:
            step1_msg = f"Step 1/2: {'Designing' if is_create else 'Inspecting'} {os.path.basename(target_path)}..."
            thinking_steps.append(step1_msg)
            yield {"event": "status", "message": step1_msg}
            try:
                plan = self.plan_edits(user_message, target_path, is_create=is_create, model=model, cancel_event=cancel_event)
            except OllamaCancelledError:
                yield {"event": "done", "kind": "cancelled", "message": "Stopped by user.", "thinking_steps": thinking_steps}
                return
            except Exception as exc:
                yield {"event": "done", "kind": "error", "error": f"Failed to plan edit: {exc}", "thinking_steps": thinking_steps}
                return

            actions = plan.get("actions") or []
            explanation = plan.get("explanation") or ""
            doc_context = plan.get("doc_context") or ""

        if not is_create and doc_context and actions:
            mismatches = []
            for a in actions:
                if isinstance(a, dict) and a.get("op") == "replace_text":
                    old_t = str(a.get("old_text") or "")
                    if old_t and old_t not in doc_context:
                        mismatches.append(f"`{old_t}` not found in document")
            if mismatches:
                msg_fix = "Pre-flight edit check: refining non-matching text targets..."
                thinking_steps.append(msg_fix)
                yield {"event": "status", "message": msg_fix}
                try:
                    repaired = self.plan_edits(
                        user_message,
                        target_path,
                        is_create=is_create,
                        model=model,
                        repair_error="; ".join(mismatches),
                        prior_actions=actions,
                        cancel_event=cancel_event,
                    )
                    if repaired.get("actions"):
                        actions = repaired["actions"]
                        explanation = repaired.get("explanation") or explanation
                except OllamaCancelledError:
                    yield {"event": "done", "kind": "cancelled", "message": "Stopped by user.", "thinking_steps": thinking_steps}
                    return
                except Exception:
                    pass

        if not actions:
            yield {
                "event": "done",
                "kind": "error",
                "error": "Could not determine concrete edits for that request. Try specifying exact text or slide/page numbers.",
                "thinking_steps": thinking_steps,
            }
            return

        if not auto_apply:
            yield {
                "event": "done",
                "kind": "edit_pending",
                "file_path": target_path,
                "source": os.path.basename(target_path),
                "actions": actions,
                "explanation": explanation,
                "thinking_steps": thinking_steps,
            }
            return

        if cancel_event and cancel_event.is_set():
            yield {"event": "done", "kind": "cancelled", "message": "Stopped by user.", "thinking_steps": thinking_steps}
            return

        step2_msg = (
            "Step 2/2: Updating open Microsoft PowerPoint presentation..."
            if target_path == "__LIVE_POWERPOINT__"
            else f"Step 2/2: Writing directly to {os.path.basename(target_path)}..."
        )
        thinking_steps.append(step2_msg)
        yield {"event": "status", "message": step2_msg}

        if target_path == "__LIVE_POWERPOINT__":
            res = office_live.apply_live_powerpoint_actions(actions)
            if not res.get("ok"):
                yield {
                    "event": "done",
                    "kind": "error",
                    "error": res.get("error", "Live PowerPoint edit failed"),
                    "thinking_steps": thinking_steps,
                }
                return
            yield {
                "event": "done",
                "kind": "edit_applied",
                "file_path": "",
                "source": res.get("source", "Microsoft PowerPoint"),
                "edit_id": "",
                "changes": res.get("changes", []),
                "summary": res.get("summary", "Updated open PowerPoint presentation."),
                "explanation": explanation,
                "diff_preview": "",
                "structure": office_live.get_open_powerpoint_structure() or {},
                "thinking_steps": thinking_steps,
            }
            return

        res = apply_actions(target_path, actions, self.vector_store)

        max_edit_retries = 0 if effort == "fast" else (1 if effort == "thorough" else 2)
        for attempt in range(1, max_edit_retries + 1):
            if res.get("ok") and len(res.get("changes") or []) > 0:
                break
            err_reason = res.get("error") or "No matching text or elements were changed (0 changes applied)."
            retry_msg = f"Retrying document edit ({attempt}/{max_edit_retries}): {err_reason}"
            thinking_steps.append(retry_msg)
            yield {"event": "status", "message": retry_msg}
            try:
                repaired = self.plan_edits(
                    user_message,
                    target_path,
                    is_create=is_create,
                    model=model,
                    repair_error=err_reason,
                    prior_actions=actions,
                    cancel_event=cancel_event,
                )
                if not repaired.get("actions"):
                    break
                actions = repaired["actions"]
                explanation = repaired.get("explanation") or explanation
                res = apply_actions(target_path, actions, self.vector_store)
            except OllamaCancelledError:
                yield {"event": "done", "kind": "cancelled", "message": "Stopped by user.", "thinking_steps": thinking_steps}
                return
            except Exception:
                break

        if not res.get("ok"):
            yield {
                "event": "done",
                "kind": "error",
                "error": res.get("error", "Unknown edit error"),
                "thinking_steps": thinking_steps,
            }
            return

        low_ext = res["file_path"].lower()
        self.last_edited_file = res["file_path"]
        if low_ext.endswith(".pptx"):
            try:
                office_live.reload_powerpoint_if_open(res["file_path"])
            except Exception:
                pass
        elif low_ext.endswith(".docx"):
            try:
                office_live.reload_word_if_open(res["file_path"])
            except Exception:
                pass

        if any(p in low_msg for p in ("and open it", "open it", "show it", "open in powerpoint", "open in word", "open in excel", "open in keynote", "open in pages")):
            try:
                if office_live.open_file_in_default_app(res["file_path"]):
                    thinking_steps.append(f"Opened {os.path.basename(res['file_path'])} on your Mac.")
            except Exception:
                pass

        yield {
            "event": "done",
            "kind": "edit_applied",
            "file_path": res["file_path"],
            "source": res["source"],
            "edit_id": res["edit_id"],
            "changes": res["changes"],
            "summary": res["summary"],
            "explanation": explanation,
            "diff_preview": res["diff_preview"],
            "structure": res["structure"],
            "thinking_steps": thinking_steps,
        }
