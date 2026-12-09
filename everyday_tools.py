"""
Everyday Offline Mac Utilities & Fast-Path Dispatcher for MY AI.
100% offline: timers with native macOS notifications, clipboard helpers,
safe reversible folder organizer, image/PDF conversion & merge tools,
daily briefing, personal memory, to-do list, and fast deterministic routing.
"""

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import uuid
from datetime import datetime
from typing import Any, Dict, Generator, List, Optional

WORKSPACE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(WORKSPACE_DIR, "chroma_db")
BACKUP_DIR = os.path.join(WORKSPACE_DIR, ".docai_backups")
TIMERS_FILE = os.path.join(DATA_DIR, "timers.json")
ORGANIZE_MANIFEST = os.path.join(BACKUP_DIR, "last_organize_manifest.json")

_FOLDER_RULES = {
    "Images": {".png", ".jpg", ".jpeg", ".gif", ".webp", ".heic", ".svg", ".bmp", ".tiff"},
    "PDFs": {".pdf"},
    "Documents": {".doc", ".docx", ".txt", ".md", ".rtf", ".pages"},
    "Presentations": {".ppt", ".pptx", ".key"},
    "Spreadsheets": {".xls", ".xlsx", ".csv", ".numbers"},
    "Archives": {".zip", ".tar", ".gz", ".bz2", ".xz", ".7z", ".rar"},
    "Audio": {".mp3", ".wav", ".m4a", ".aac", ".flac"},
    "Video": {".mp4", ".mov", ".mkv", ".avi", ".webm"},
    "Code": {".py", ".swift", ".js", ".ts", ".json", ".yaml", ".yml", ".sh", ".html", ".css", ".sql"},
    "Installers": {".dmg", ".pkg", ".iso"},
}


def _load_timers() -> List[Dict[str, Any]]:
    if not os.path.isfile(TIMERS_FILE):
        return []
    try:
        with open(TIMERS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_timers(timers: List[Dict[str, Any]]) -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    tmp = TIMERS_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(timers, f, indent=2)
    os.replace(tmp, TIMERS_FILE)


def _pid_alive(pid: int) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def list_timers(include_completed: bool = False) -> List[Dict[str, Any]]:
    now = time.time()
    timers = _load_timers()
    changed = False
    for t in timers:
        if t.get("status") == "running":
            if float(t.get("fire_at", 0)) <= now or not _pid_alive(int(t.get("pid", 0))):
                if float(t.get("fire_at", 0)) <= now:
                    t["status"] = "completed"
                else:
                    t["status"] = "cancelled"
                changed = True
    if changed:
        _save_timers(timers)
    if include_completed:
        return timers
    return [t for t in timers if t.get("status") == "running"]


def start_timer(seconds: int, label: str = "Focus Timer", speak: bool = False) -> Dict[str, Any]:
    secs = max(1, int(seconds))
    lbl = (label or "Focus Timer").strip() or "Focus Timer"
    tid = f"tmr_{uuid.uuid4().hex[:8]}"
    now = time.time()
    fire_at = now + secs

    worker_code = f"""
import json, os, subprocess, time
timers_file = {TIMERS_FILE!r}
tid = {tid!r}
lbl = {lbl!r}
fire_at = {fire_at!r}
speak = {bool(speak)!r}
remaining = fire_at - time.time()
while remaining > 0:
    time.sleep(min(remaining, 1.0))
    remaining = fire_at - time.time()
safe_lbl = lbl.replace('"', "'")
script = f'display notification "{{safe_lbl}} finished!" with title "MY AI Timer" sound name "Glass"'
subprocess.run(["/usr/bin/osascript", "-e", script], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
if speak:
    subprocess.run(["/usr/bin/say", f"{{safe_lbl}} timer complete"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    if os.path.isfile(timers_file):
        with open(timers_file, "r", encoding="utf-8") as f:
            items = json.load(f)
        for it in items:
            if it.get("id") == tid:
                it["status"] = "completed"
        tmp = timers_file + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(items, f, indent=2)
        os.replace(tmp, timers_file)
except Exception:
    pass
"""
    proc = subprocess.Popen(
        [sys.executable, "-c", worker_code],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    entry = {
        "id": tid,
        "label": lbl,
        "seconds": secs,
        "pid": proc.pid,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "fire_at": fire_at,
        "fire_at_str": datetime.fromtimestamp(fire_at).strftime("%I:%M:%S %p"),
        "status": "running",
    }
    timers = _load_timers()
    timers.append(entry)
    _save_timers(timers[-30:])
    return {"ok": True, "timer": entry}


def cancel_timer(target: str = "") -> Dict[str, Any]:
    q = (target or "").strip().lower()
    timers = _load_timers()
    cancelled = []
    for t in timers:
        if t.get("status") != "running":
            continue
        match = (
            not q
            or q in ("all", "*")
            or q == str(t.get("id", "")).lower()
            or q in str(t.get("label", "")).lower()
        )
        if match:
            pid = int(t.get("pid", 0))
            if _pid_alive(pid):
                try:
                    os.kill(pid, signal.SIGTERM)
                except OSError:
                    pass
            t["status"] = "cancelled"
            cancelled.append(t)
    _save_timers(timers)
    return {"ok": True, "cancelled_count": len(cancelled), "cancelled": cancelled}


def get_clipboard() -> Dict[str, Any]:
    proc = subprocess.run(["/usr/bin/pbpaste"], capture_output=True, text=True, timeout=5)
    return {
        "ok": proc.returncode == 0,
        "text": proc.stdout or "",
        "error": proc.stderr.strip() if proc.returncode != 0 else None,
    }


def set_clipboard(text: str) -> Dict[str, Any]:
    proc = subprocess.run(["/usr/bin/pbcopy"], input=text, capture_output=True, text=True, timeout=5)
    return {
        "ok": proc.returncode == 0,
        "length": len(text),
        "error": proc.stderr.strip() if proc.returncode != 0 else None,
    }


def _category_for_ext(ext: str) -> str:
    low = ext.lower()
    for folder, exts in _FOLDER_RULES.items():
        if low in exts:
            return folder
    return "Other"


def organize_folder(folder_path: str, dry_run: bool = False) -> Dict[str, Any]:
    """Safely organizes loose files in a folder by type, recording a full undo manifest."""
    target = os.path.abspath(os.path.expanduser(folder_path))
    if not os.path.isdir(target):
        return {"ok": False, "error": f"Folder not found: {target}"}

    plan: List[Dict[str, str]] = []
    for entry in sorted(os.listdir(target)):
        if entry.startswith(".") or entry.endswith(".app"):
            continue
        src = os.path.join(target, entry)
        if not os.path.isfile(src):
            continue
        cat = _category_for_ext(os.path.splitext(entry)[1])
        dest_dir = os.path.join(target, cat)
        stem, ext = os.path.splitext(entry)
        dest = os.path.join(dest_dir, entry)
        counter = 1
        while os.path.exists(dest) or any(m["to"] == dest for m in plan):
            dest = os.path.join(dest_dir, f"{stem} ({counter}){ext}")
            counter += 1
        plan.append({"from": src, "to": dest, "category": cat})

    if dry_run or not plan:
        return {"ok": True, "dry_run": dry_run, "folder": target, "moved_count": len(plan), "moves": plan}

    moved: List[Dict[str, str]] = []
    for item in plan:
        os.makedirs(os.path.dirname(item["to"]), exist_ok=True)
        shutil.move(item["from"], item["to"])
        moved.append(item)

    os.makedirs(BACKUP_DIR, exist_ok=True)
    with open(ORGANIZE_MANIFEST, "w", encoding="utf-8") as f:
        json.dump({"folder": target, "timestamp": datetime.now().isoformat(timespec="seconds"), "moves": moved}, f, indent=2)

    return {"ok": True, "dry_run": False, "folder": target, "moved_count": len(moved), "moves": moved}


def undo_last_organize() -> Dict[str, Any]:
    if not os.path.isfile(ORGANIZE_MANIFEST):
        return {"ok": False, "error": "No folder organize action to undo."}
    with open(ORGANIZE_MANIFEST, "r", encoding="utf-8") as f:
        data = json.load(f)
    moves = data.get("moves") or []
    restored = 0
    touched_dirs = set()
    for m in reversed(moves):
        src_now = m.get("to", "")
        orig = m.get("from", "")
        if os.path.isfile(src_now) and orig and not os.path.exists(orig):
            os.makedirs(os.path.dirname(orig), exist_ok=True)
            shutil.move(src_now, orig)
            touched_dirs.add(os.path.dirname(src_now))
            restored += 1
    for d in touched_dirs:
        try:
            if os.path.isdir(d) and not os.listdir(d):
                os.rmdir(d)
        except OSError:
            pass
    os.remove(ORGANIZE_MANIFEST)
    return {"ok": True, "restored_count": restored, "folder": data.get("folder", "")}


def convert_or_resize_image(
    input_path: str,
    output_format: Optional[str] = None,
    max_width: Optional[int] = None,
    output_path: Optional[str] = None,
) -> Dict[str, Any]:
    from PIL import Image

    src = os.path.abspath(os.path.expanduser(input_path))
    if not os.path.isfile(src):
        return {"ok": False, "error": f"Image not found: {src}"}

    stem, orig_ext = os.path.splitext(src)
    ext = ("." + output_format.lstrip(".").lower()) if output_format else orig_ext.lower()
    if ext == ".jpg":
        pil_fmt = "JPEG"
    elif ext == ".png":
        pil_fmt = "PNG"
    elif ext == ".webp":
        pil_fmt = "WEBP"
    else:
        pil_fmt = ext.lstrip(".").upper() or "PNG"

    dst = os.path.abspath(os.path.expanduser(output_path)) if output_path else f"{stem}_edited{ext}"
    with Image.open(src) as img:
        if max_width and img.width > int(max_width):
            new_w = int(max_width)
            new_h = max(1, int(round(img.height * (new_w / float(img.width)))))
            img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
        if pil_fmt == "JPEG" and img.mode in ("RGBA", "LA", "P"):
            img = img.convert("RGB")
        os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
        img.save(dst, format=pil_fmt)
        return {"ok": True, "output_path": dst, "width": img.width, "height": img.height, "format": pil_fmt}


def merge_pdfs(input_paths: List[str], output_path: str) -> Dict[str, Any]:
    from pypdf import PdfReader, PdfWriter

    writer = PdfWriter()
    used: List[str] = []
    for raw in input_paths:
        p = os.path.abspath(os.path.expanduser(raw))
        if os.path.isfile(p):
            reader = PdfReader(p)
            for page in reader.pages:
                writer.add_page(page)
            used.append(p)
    if not used:
        return {"ok": False, "error": "No valid PDF files to merge."}
    out = os.path.abspath(os.path.expanduser(output_path))
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "wb") as f:
        writer.write(f)
    return {"ok": True, "output_path": out, "merged_files": used, "page_count": len(writer.pages)}


def images_to_pdf(image_paths: List[str], output_path: str) -> Dict[str, Any]:
    from PIL import Image

    imgs = []
    used = []
    for raw in image_paths:
        p = os.path.abspath(os.path.expanduser(raw))
        if os.path.isfile(p):
            im = Image.open(p)
            if im.mode != "RGB":
                im = im.convert("RGB")
            imgs.append(im)
            used.append(p)
    if not imgs:
        return {"ok": False, "error": "No valid image files provided."}
    out = os.path.abspath(os.path.expanduser(output_path))
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    imgs[0].save(out, format="PDF", save_all=True, append_images=imgs[1:])
    for im in imgs:
        im.close()
    return {"ok": True, "output_path": out, "page_count": len(imgs), "source_images": used}


def build_daily_briefing(vector_store: Any = None) -> Dict[str, Any]:
    now_str = datetime.now().strftime("%A, %B %d, %Y at %I:%M %p")

    batt = "Unavailable"
    try:
        p = subprocess.run(["/usr/bin/pmset", "-g", "batt"], capture_output=True, text=True, timeout=3)
        if p.returncode == 0 and p.stdout.strip():
            lines = [ln.strip() for ln in p.stdout.splitlines() if ln.strip()]
            batt = " | ".join(lines)
    except Exception:
        pass

    disk = "Unavailable"
    try:
        p = subprocess.run(["/bin/df", "-h", "/"], capture_output=True, text=True, timeout=3)
        if p.returncode == 0:
            lines = p.stdout.strip().splitlines()
            if len(lines) >= 2:
                parts = lines[1].split()
                if len(parts) >= 5:
                    disk = f"{parts[3]} free of {parts[1]} ({parts[4]} used)"
    except Exception:
        pass

    active_timers = list_timers(include_completed=False)
    open_todos = [t for t in (vector_store.list_todos(include_done=False) if vector_store else [])]
    memories = vector_store.list_memories() if vector_store else []

    cal_summary = ""
    try:
        cal_script = (
            'set startD to current date\n'
            'set hours of startD to 0\nset minutes of startD to 0\nset seconds of startD to 0\n'
            'set endD to startD + (1 * days)\n'
            'tell application "Calendar"\n'
            '  set outList to {}\n'
            '  repeat with c in calendars\n'
            '    repeat with e in (every event of c whose start date >= startD and start date < endD)\n'
            '      set end of outList to (summary of e)\n'
            '    end repeat\n'
            '  end repeat\n'
            '  return outList as string\n'
            'end tell'
        )
        p = subprocess.run(["/usr/bin/osascript", "-"], input=cal_script, capture_output=True, text=True, timeout=3.5)
        if p.returncode == 0 and p.stdout.strip():
            cal_summary = p.stdout.strip()
    except Exception:
        pass

    lines = [
        f"**Daily Briefing — {now_str}**",
        f"- **Battery:** {batt}",
        f"- **Disk Space:** {disk}",
        f"- **Active Timers:** {len(active_timers)}" + (
            " (" + ", ".join(f"{t['label']} @ {t['fire_at_str']}" for t in active_timers) + ")" if active_timers else ""
        ),
        f"- **Open To-Dos ({len(open_todos)}):** " + (
            "; ".join(t["title"] for t in open_todos[:8]) if open_todos else "All caught up!"
        ),
        f"- **Saved Memories:** {len(memories)}",
    ]
    if cal_summary:
        lines.append(f"- **Today's Calendar:** {cal_summary}")

    return {
        "ok": True,
        "text": "\n".join(lines),
        "battery": batt,
        "disk": disk,
        "timers": active_timers,
        "todos": open_todos,
        "memory_count": len(memories),
    }


def speak_text(text: str, stop: bool = False) -> Dict[str, Any]:
    if stop:
        subprocess.run(["/usr/bin/killall", "say"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return {"ok": True, "stopped": True}
    cleaned = (text or "").strip()
    if not cleaned:
        return {"ok": False, "error": "Nothing to speak"}
    subprocess.Popen(["/usr/bin/say", cleaned[:1200]], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return {"ok": True, "speaking": True}


def execute_everyday_tool(step: Dict[str, Any], vector_store: Any = None) -> Dict[str, Any]:
    action = str(step.get("action") or step.get("sub_op") or "").lower().strip()
    if action == "start_timer":
        res = start_timer(int(step.get("seconds") or 60), str(step.get("label") or "Timer"))
        if res.get("ok"):
            tm = res["timer"]
            return {"ok": True, "tool": "everyday_tool", "summary": f"Timer '{tm['label']}' set for {tm['seconds']}s (until {tm['fire_at_str']})", "output": json.dumps(tm)}
        return {"ok": False, "tool": "everyday_tool", "error": res.get("error", "Timer failed")}
    if action == "list_timers":
        tms = list_timers(include_completed=False)
        txt = "\n".join(f"- {t['label']} (until {t['fire_at_str']}, id={t['id']})" for t in tms) or "No active timers."
        return {"ok": True, "tool": "everyday_tool", "summary": f"{len(tms)} active timer(s)", "output": txt}
    if action == "cancel_timer":
        res = cancel_timer(str(step.get("target") or ""))
        return {"ok": True, "tool": "everyday_tool", "summary": f"Cancelled {res['cancelled_count']} timer(s)", "output": json.dumps(res)}
    if action == "get_clipboard":
        res = get_clipboard()
        return {"ok": bool(res.get("ok")), "tool": "everyday_tool", "summary": "Read clipboard", "output": res.get("text") or "(clipboard is empty)", "error": res.get("error")}
    if action == "set_clipboard":
        res = set_clipboard(str(step.get("text") or ""))
        return {"ok": bool(res.get("ok")), "tool": "everyday_tool", "summary": f"Copied {res.get('length', 0)} chars to clipboard", "output": "Copied to clipboard.", "error": res.get("error")}
    if action == "organize_folder":
        res = organize_folder(str(step.get("path") or os.path.expanduser("~/Downloads")), dry_run=bool(step.get("dry_run", False)))
        if res.get("ok"):
            return {"ok": True, "tool": "everyday_tool", "summary": f"Organized {res['moved_count']} file(s) in {res['folder']}", "output": json.dumps(res, indent=2)}
        return {"ok": False, "tool": "everyday_tool", "error": res.get("error", "Organize failed")}
    if action == "undo_organize":
        res = undo_last_organize()
        return {"ok": bool(res.get("ok")), "tool": "everyday_tool", "summary": f"Restored {res.get('restored_count', 0)} file(s)", "output": json.dumps(res), "error": res.get("error")}
    if action == "image_tool":
        res = convert_or_resize_image(
            str(step.get("path") or ""),
            output_format=step.get("output_format"),
            max_width=step.get("max_width"),
            output_path=step.get("destination"),
        )
        return {"ok": bool(res.get("ok")), "tool": "everyday_tool", "summary": f"Saved image {res.get('output_path', '')}", "output": json.dumps(res), "error": res.get("error")}
    if action == "pdf_merge":
        res = merge_pdfs(list(step.get("paths") or []), str(step.get("destination") or os.path.expanduser("~/Desktop/merged.pdf")))
        return {"ok": bool(res.get("ok")), "tool": "everyday_tool", "summary": f"Merged {res.get('page_count', 0)} PDF pages", "output": json.dumps(res), "error": res.get("error")}
    if action == "images_to_pdf":
        res = images_to_pdf(list(step.get("paths") or []), str(step.get("destination") or os.path.expanduser("~/Desktop/images.pdf")))
        return {"ok": bool(res.get("ok")), "tool": "everyday_tool", "summary": f"Created {res.get('page_count', 0)}-page PDF", "output": json.dumps(res), "error": res.get("error")}
    if action == "daily_briefing":
        res = build_daily_briefing(vector_store)
        return {"ok": True, "tool": "everyday_tool", "summary": "Daily Briefing", "output": res["text"]}
    if action == "speak":
        res = speak_text(str(step.get("text") or ""))
        return {"ok": bool(res.get("ok")), "tool": "everyday_tool", "summary": "Speaking offline", "output": "Started speech.", "error": res.get("error")}
    return {"ok": False, "tool": "everyday_tool", "error": f"Unknown everyday_tool action: {action}"}


def _emit_chat_done(answer: str, steps: List[str]) -> Generator[Dict[str, Any], None, None]:
    yield {"event": "token", "text": answer}
    yield {
        "event": "done",
        "kind": "chat",
        "answer": answer,
        "citations": [],
        "thinking_steps": steps,
    }


def _emit_computer_done(explanation: str, output: str, code_preview: str, steps: List[str]) -> Generator[Dict[str, Any], None, None]:
    yield {
        "event": "done",
        "kind": "computer_done",
        "explanation": explanation,
        "summary": explanation,
        "output": output,
        "code_preview": code_preview,
        "script_path": "",
        "objects": [],
        "results": [],
        "thinking_steps": steps,
    }


def try_everyday_fast_path(
    user_message: str,
    vector_store: Any,
    ollama: Any = None,
    model: str = "myai:latest",
) -> Optional[Generator[Dict[str, Any], None, None]]:
    """
    Intercepts unambiguous everyday tasks (memory, todos, timers, clipboard,
    briefing, volume/dark-mode/battery/wifi/screenshot, safe folder organize,
    and exact user-taught custom skills) for instant <1s deterministic accuracy.
    Returns None if normal AI planning should handle the message.
    """
    msg = (user_message or "").strip()
    low = msg.lower()
    if not msg:
        return None

    # 1. Exact or near-exact match for a user-taught skill
    try:
        matches = vector_store.search_trained_skills(msg, top_k=1)
        if matches:
            top = matches[0]
            trig_low = (top.get("trigger_phrase") or "").strip().lower()
            is_taught = top.get("source") == "user_taught"
            if is_taught and (trig_low == low or float(top.get("score") or 0) >= 0.90):
                def _run_taught():
                    from computer_tools import execute_computer_steps
                    trace = [f"Matched your trained command: \"{top['trigger_phrase']}\""]
                    yield {"event": "status", "message": trace[0]}
                    steps = json.loads(top["steps_json"])
                    res = execute_computer_steps(steps)
                    vector_store.record_skill_outcome(top["id"], bool(res.get("ok")))
                    if res.get("ok"):
                        trace.append("Executed trained command steps cleanly.")
                        yield from _emit_computer_done(
                            top.get("description") or f"Ran trained command '{top['trigger_phrase']}'.",
                            res.get("output", ""),
                            res.get("code_preview", ""),
                            trace,
                        )
                    else:
                        yield {"event": "done", "kind": "error", "error": res.get("error", "Trained command failed"), "thinking_steps": trace}
                return _run_taught()
    except Exception:
        pass

    # 2. Personal Memory: remember / recall / forget
    m_rem = re.match(r"^(?:please\s+)?remember(?:\s+that|\s+my)?\s+(.+)$", msg, re.IGNORECASE)
    if m_rem:
        fact = m_rem.group(1).strip()
        if fact and not fact.endswith("?"):
            def _save_mem():
                trace = ["Saving fact to local personal memory..."]
                yield {"event": "status", "message": trace[0]}
                item = vector_store.add_memory(fact=fact)
                yield from _emit_chat_done(f"Got it — I'll remember that: **{item['fact']}**", trace)
            return _save_mem()

    if any(p in low for p in ("what do you remember", "show my memories", "show memories", "list memories", "what did i ask you to remember")):
        def _list_mem():
            trace = ["Reading local personal memory..."]
            yield {"event": "status", "message": trace[0]}
            mems = vector_store.list_memories()
            if not mems:
                ans = "I don't have any personal memories saved yet. Tell me something like `Remember that my favorite IDE is VS Code`."
            else:
                ans = "**Saved Personal Memories:**\n" + "\n".join(f"- {m['fact']}" for m in mems)
            yield from _emit_chat_done(ans, trace)
        return _list_mem()

    m_forget = re.match(r"^(?:please\s+)?forget(?:\s+that|\s+about)?\s+(.+)$", msg, re.IGNORECASE)
    if m_forget:
        q = m_forget.group(1).strip()
        def _del_mem():
            trace = [f"Removing memory matching '{q}'..."]
            yield {"event": "status", "message": trace[0]}
            removed = vector_store.delete_memory(q)
            ans = f"Removed {removed} matching memory item(s)." if removed else f"No saved memory matched `{q}`."
            yield from _emit_chat_done(ans, trace)
        return _del_mem()

    # 3. Local To-Do List
    m_todo = re.match(
        r"^(?:please\s+)?(?:add|create)\s+(?:a\s+)?(?:to[- ]?do|task)\s*[:\-]?\s*(.+)$",
        msg,
        re.IGNORECASE,
    ) or re.match(r"^(?:please\s+)?add\s+(.+?)\s+to\s+(?:my\s+)?(?:to[- ]?do|todo|task)\s*(?:list)?$", msg, re.IGNORECASE)
    if m_todo:
        title = m_todo.group(1).strip().strip("\"'")
        def _add_td():
            trace = [f"Adding to-do: {title}"]
            yield {"event": "status", "message": trace[0]}
            item = vector_store.add_todo(title=title)
            yield from _emit_chat_done(f"Added to your To-Do list: **{item['title']}**", trace)
        return _add_td()

    if any(p in low for p in ("show my todos", "show my to-dos", "show todo list", "show my to do", "list my todos", "list todos", "what are my todos", "what's on my todo")):
        def _list_td():
            trace = ["Loading your local To-Do list..."]
            yield {"event": "status", "message": trace[0]}
            items = vector_store.list_todos(include_done=True)
            if not items:
                ans = "Your To-Do list is empty."
            else:
                lines = [f"- {'[x]' if it['done'] else '[ ]'} {it['title']}" for it in items]
                ans = "**Your To-Do List:**\n" + "\n".join(lines)
            yield from _emit_chat_done(ans, trace)
        return _list_td()

    m_done = re.match(r"^(?:mark|complete|finish|check off)\s+(?:todo|to-do|task)?\s*(.+?)(?:\s+as\s+done|\s+done|\s+complete)?$", msg, re.IGNORECASE)
    if m_done and any(w in low for w in ("todo", "to-do", "task", "check off", "as done")):
        q = m_done.group(1).strip().strip("\"'")
        def _done_td():
            trace = [f"Marking '{q}' done..."]
            yield {"event": "status", "message": trace[0]}
            cnt = vector_store.complete_todo(q)
            ans = f"Marked {cnt} To-Do item(s) as done." if cnt else f"Could not find an open To-Do matching `{q}`."
            yield from _emit_chat_done(ans, trace)
        return _done_td()

    # 4. Timers
    m_tmr = re.search(
        r"\b(?:set|start)\s+(?:a\s+)?(\d+)\s*(seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|h)\s+timer(?:\s+(?:for|called|named)\s+(.+))?$",
        low,
    )
    if m_tmr:
        qty = int(m_tmr.group(1))
        unit = m_tmr.group(2)
        secs = qty * 3600 if unit.startswith("h") else (qty * 60 if unit.startswith("m") else qty)
        label = (m_tmr.group(3) or "Focus Timer").strip().title()
        def _set_tmr():
            trace = [f"Starting {secs}s macOS notification timer '{label}'..."]
            yield {"event": "status", "message": trace[0]}
            res = start_timer(secs, label=label)
            tm = res["timer"]
            yield from _emit_computer_done(
                f"Started **{tm['label']}** for **{qty} {unit}** (fires at {tm['fire_at_str']} with macOS notification).",
                json.dumps(tm, indent=2),
                f"start_timer({secs}, label={label!r})",
                trace,
            )
        return _set_tmr()

    if any(p in low for p in ("show my timers", "list timers", "active timers", "check timers")):
        def _list_tmr():
            trace = ["Checking active MY AI timers..."]
            yield {"event": "status", "message": trace[0]}
            tms = list_timers(include_completed=False)
            txt = "\n".join(f"- **{t['label']}**: fires at {t['fire_at_str']}" for t in tms) or "No active timers right now."
            yield from _emit_chat_done(txt, trace)
        return _list_tmr()

    m_ctmr = re.match(r"^(?:cancel|stop)\s+(?:the\s+)?timer(?:\s+(.+))?$", low)
    if m_ctmr:
        tgt = (m_ctmr.group(1) or "all").strip()
        def _cancel_tmr():
            trace = [f"Cancelling timer(s) matching '{tgt}'..."]
            yield {"event": "status", "message": trace[0]}
            res = cancel_timer(tgt)
            yield from _emit_computer_done(
                f"Cancelled {res['cancelled_count']} timer(s).",
                json.dumps(res, indent=2),
                f"cancel_timer({tgt!r})",
                trace,
            )
        return _cancel_tmr()

    # 5. Daily Briefing
    if any(p in low for p in ("daily briefing", "morning briefing", "my briefing", "day briefing")):
        def _brief():
            trace = ["Gathering Mac health, battery, disk, timers, to-dos & Calendar..."]
            yield {"event": "status", "message": trace[0]}
            res = build_daily_briefing(vector_store)
            yield from _emit_chat_done(res["text"], trace)
        return _brief()

    # 6. Clipboard Helpers
    if low in ("what is on my clipboard", "what's on my clipboard", "read my clipboard", "show clipboard", "check clipboard"):
        def _read_cb():
            trace = ["Reading macOS clipboard via pbpaste..."]
            yield {"event": "status", "message": trace[0]}
            cb = get_clipboard()
            txt = cb.get("text") or ""
            ans = f"**Clipboard Contents:**\n```\n{txt[:4000]}\n```" if txt else "Your clipboard is currently empty."
            yield from _emit_chat_done(ans, trace)
        return _read_cb()

    m_copy = re.match(r"^(?:please\s+)?copy\s+(.+?)\s+to\s+(?:the\s+)?clipboard$", msg, re.IGNORECASE)
    if m_copy:
        val = m_copy.group(1).strip()
        def _set_cb():
            trace = ["Copying text to macOS clipboard via pbcopy..."]
            yield {"event": "status", "message": trace[0]}
            res = set_clipboard(val)
            yield from _emit_computer_done("Copied text to clipboard.", val, "pbcopy", trace)
        return _set_cb()

    if ("clipboard" in low) and any(k in low for k in ("summarize", "summarise", "fix grammar", "proofread", "rewrite", "explain", "clean up")) and ollama is not None:
        def _proc_cb():
            trace = ["Reading clipboard...", "Processing clipboard text locally..."]
            yield {"event": "status", "message": trace[0]}
            cb = get_clipboard()
            txt = (cb.get("text") or "").strip()
            if not txt:
                yield from _emit_chat_done("Your clipboard is empty, so there is nothing to process.", trace[:1])
                return
            yield {"event": "status", "message": trace[1]}
            chunks = []
            prompt = f"Task: {msg}\n\nClipboard Text:\n{txt[:8000]}"
            for tok in ollama.stream_chat(model=model, messages=[{"role": "user", "content": prompt}], temperature=0.2):
                chunks.append(tok)
                yield {"event": "token", "text": tok}
            yield {"event": "done", "kind": "chat", "answer": "".join(chunks), "citations": [], "thinking_steps": trace}
        return _proc_cb()

    # 7. Quick Mac Controls (Volume / Dark Mode / Battery / Wi-Fi / Screenshot / Speak)
    m_vol = re.search(r"\bset\s+(?:the\s+)?volume\s+(?:to\s+)?(\d{1,3})\s*%?\b", low)
    if m_vol:
        lvl = max(0, min(100, int(m_vol.group(1))))
        def _vol():
            trace = [f"Setting Mac output volume to {lvl}%..."]
            yield {"event": "status", "message": trace[0]}
            subprocess.run(["/usr/bin/osascript", "-e", f"set volume output volume {lvl}"], check=False)
            yield from _emit_computer_done(f"Set Mac volume to {lvl}%.", f"Volume -> {lvl}%", f"osascript -e 'set volume output volume {lvl}'", trace)
        return _vol()

    if low in ("mute", "mute volume", "mute my mac", "mute audio", "mute sound"):
        def _mute():
            trace = ["Muting Mac audio..."]
            yield {"event": "status", "message": trace[0]}
            subprocess.run(["/usr/bin/osascript", "-e", "set volume with output muted"], check=False)
            yield from _emit_computer_done("Muted Mac audio.", "Output muted.", "osascript -e 'set volume with output muted'", trace)
        return _mute()

    if low in ("unmute", "unmute volume", "unmute my mac", "unmute audio", "unmute sound"):
        def _unmute():
            trace = ["Unmuting Mac audio..."]
            yield {"event": "status", "message": trace[0]}
            subprocess.run(["/usr/bin/osascript", "-e", "set volume without output muted"], check=False)
            yield from _emit_computer_done("Unmuted Mac audio.", "Output unmuted.", "osascript -e 'set volume without output muted'", trace)
        return _unmute()

    if any(p in low for p in ("turn on dark mode", "enable dark mode", "switch to dark mode", "turn off dark mode", "disable dark mode", "turn on light mode", "enable light mode", "switch to light mode", "toggle dark mode")):
        def _dark():
            if "toggle" in low:
                script = 'tell application "System Events" to tell appearance preferences to set dark mode to not dark mode'
                label = "Toggled macOS Dark Mode"
            elif any(w in low for w in ("off", "disable", "light")):
                script = 'tell application "System Events" to tell appearance preferences to set dark mode to false'
                label = "Switched to Light Mode"
            else:
                script = 'tell application "System Events" to tell appearance preferences to set dark mode to true'
                label = "Enabled Dark Mode"
            trace = [f"{label}..."]
            yield {"event": "status", "message": trace[0]}
            proc = subprocess.run(["/usr/bin/osascript", "-e", script], capture_output=True, text=True)
            if proc.returncode == 0:
                yield from _emit_computer_done(label + ".", label, f"osascript -e '{script}'", trace)
            else:
                yield {"event": "done", "kind": "error", "error": proc.stderr.strip() or "Failed to change appearance", "thinking_steps": trace}
        return _dark()

    if any(p in low for p in ("check battery", "battery status", "battery level", "how much battery")):
        def _batt():
            trace = ["Checking battery with pmset -g batt..."]
            yield {"event": "status", "message": trace[0]}
            p = subprocess.run(["/usr/bin/pmset", "-g", "batt"], capture_output=True, text=True, timeout=5)
            yield from _emit_computer_done("Checked Mac battery status.", p.stdout.strip(), "$ pmset -g batt", trace)
        return _batt()

    if any(p in low for p in ("what is my local ip", "what's my ip", "check wifi", "check wi-fi", "wifi info", "wi-fi info")):
        def _net():
            trace = ["Inspecting active Wi-Fi and local IP address..."]
            yield {"event": "status", "message": trace[0]}
            p = subprocess.run(
                ["/bin/zsh", "-lc", "ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null || echo 'No active interface'; networksetup -getairportnetwork en0 2>/dev/null || true"],
                capture_output=True, text=True, timeout=5
            )
            yield from _emit_computer_done("Checked local IP & Wi-Fi status.", p.stdout.strip(), "$ ipconfig getifaddr en0", trace)
        return _net()

    if low in ("take a screenshot", "take screenshot", "screenshot"):
        def _shot():
            out_p = os.path.expanduser(f"~/Desktop/MYAI_Screenshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
            trace = [f"Capturing screenshot to {out_p}..."]
            yield {"event": "status", "message": trace[0]}
            proc = subprocess.run(["/usr/sbin/screencapture", "-x", out_p], capture_output=True, text=True, timeout=10)
            if proc.returncode == 0 and os.path.isfile(out_p):
                yield from _emit_computer_done(f"Saved screenshot to {out_p}", out_p, f"screencapture -x {out_p}", trace)
            else:
                yield {"event": "done", "kind": "error", "error": proc.stderr.strip() or "Screen Recording permission may be needed.", "thinking_steps": trace}
        return _shot()

    # 8. Safe Folder Organizer
    if any(p in low for p in ("organize my downloads", "organize downloads", "clean up downloads", "clean up my downloads")):
        dry = "dry run" in low or "preview" in low or "show what" in low
        def _org():
            trace = [f"{'Previewing' if dry else 'Organizing'} ~/Downloads safely (with undo backup)..."]
            yield {"event": "status", "message": trace[0]}
            res = organize_folder(os.path.expanduser("~/Downloads"), dry_run=dry)
            if res.get("ok"):
                cnt = res["moved_count"]
                preview = "\n".join(f"- {os.path.basename(m['from'])} -> {m['category']}/" for m in res["moves"][:20]) or "Downloads already clean!"
                verb = "Would organize" if dry else "Safely organized"
                yield from _emit_computer_done(f"{verb} {cnt} file(s) in ~/Downloads.", preview, f"organize_folder('~/Downloads', dry_run={dry})", trace)
            else:
                yield {"event": "done", "kind": "error", "error": res.get("error", "Organize failed"), "thinking_steps": trace}
        return _org()

    if any(p in low for p in ("undo folder organize", "undo organize", "undo downloads organize")):
        def _uorg():
            trace = ["Restoring files from last organize manifest..."]
            yield {"event": "status", "message": trace[0]}
            res = undo_last_organize()
            if res.get("ok"):
                yield from _emit_computer_done(f"Restored {res['restored_count']} file(s) back to {res['folder']}.", json.dumps(res), "undo_last_organize()", trace)
            else:
                yield {"event": "done", "kind": "error", "error": res.get("error", "Nothing to undo"), "thinking_steps": trace}
        return _uorg()

    return None
