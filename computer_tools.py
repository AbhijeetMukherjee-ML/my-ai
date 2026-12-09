"""
Full Mac Computer Control Engine
Provides local Shell, Python, AppleScript, general Filesystem, macOS UI/Accessibility,
and Live Blender execution tools for DocAI.
100% offline.
"""

import fnmatch
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import blender_bridge
import everyday_tools
from document_editor import BACKUP_DIR, WORKSPACE_DIR, create_backup, format_structure_for_llm, get_document_structure

MAC_CONTROL_BIN = os.path.join(WORKSPACE_DIR, "bin", "mac_control")
VENV_PYTHON = os.path.join(WORKSPACE_DIR, ".venv", "bin", "python")
HOME_DIR = os.path.expanduser("~")

_ACTIVE_PROCS_LOCK = threading.Lock()
_ACTIVE_PROCS: set = set()
_CANCEL_EVENT = threading.Event()


def reset_cancel() -> None:
    _CANCEL_EVENT.clear()


def _terminate_proc(proc: subprocess.Popen) -> None:
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGTERM)
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass
    try:
        proc.wait(timeout=0.35)
    except Exception:
        try:
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, signal.SIGKILL)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


def abort_active_processes() -> None:
    """Immediately terminates any active child subprocesses spawned by computer_tools."""
    _CANCEL_EVENT.set()
    with _ACTIVE_PROCS_LOCK:
        procs = list(_ACTIVE_PROCS)
    for proc in procs:
        _terminate_proc(proc)
    try:
        everyday_tools.speak_text("", stop=True)
    except Exception:
        pass


def _run_cancellable_proc(
    cmd: List[str],
    cwd: Optional[str] = None,
    input_text: Optional[str] = None,
    timeout: int = 60,
) -> Dict[str, Any]:
    if _CANCEL_EVENT.is_set():
        return {"cancelled": True, "returncode": -1, "stdout": "", "stderr": "Cancelled by user"}

    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        stdin=subprocess.PIPE if input_text is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    with _ACTIVE_PROCS_LOCK:
        _ACTIVE_PROCS.add(proc)

    result_box: Dict[str, Any] = {"stdout": "", "stderr": "", "done": False}

    def _reader():
        try:
            out, err = proc.communicate(input=input_text, timeout=timeout)
            result_box["stdout"] = out or ""
            result_box["stderr"] = err or ""
        except subprocess.TimeoutExpired:
            _terminate_proc(proc)
            result_box["timeout"] = True
        except Exception as exc:
            result_box["stderr"] = str(exc)
        finally:
            result_box["done"] = True

    t = threading.Thread(target=_reader, daemon=True)
    t.start()
    try:
        while not result_box["done"]:
            if _CANCEL_EVENT.is_set():
                _terminate_proc(proc)
                t.join(timeout=0.5)
                return {"cancelled": True, "returncode": -1, "stdout": "", "stderr": "Cancelled by user"}
            t.join(timeout=0.08)

        if result_box.get("timeout"):
            return {"cancelled": False, "timeout": True, "returncode": -1, "stdout": "", "stderr": f"Command timed out after {timeout}s"}

        return {
            "cancelled": False,
            "timeout": False,
            "returncode": proc.returncode if proc.returncode is not None else -1,
            "stdout": result_box["stdout"],
            "stderr": result_box["stderr"],
        }
    finally:
        with _ACTIVE_PROCS_LOCK:
            _ACTIVE_PROCS.discard(proc)

DESTRUCTIVE_SHELL_PATTERNS = (
    r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f?\s+(/|~|\*|\$HOME\b)",
    r"\brm\s+-[a-zA-Z]*f[a-zA-Z]*r?\s+(/|~|\*|\$HOME\b)",
    r"(^|\s|;|&&)sudo\s+",
    r"\bdiskutil\s+(erase|partition|zeroDisk|randomDisk)",
    r"\bmkfs\b",
    r"\bdd\s+if=",
    r"\b(shutdown|reboot|halt)\b",
    r"\bchmod\s+-R\s+777\s+/",
    r"\bkillall\s+-9\b",
)

PROTECTED_SYS_PREFIXES = ("/System/", "/Library/", "/Applications/", "/usr/", "/bin/", "/sbin/")


def _expand(p: Optional[str]) -> str:
    if not p:
        return ""
    return os.path.abspath(os.path.expanduser(p))


_SKIP_WALK_DIRS = frozenset({
    ".git", ".venv", "venv", "node_modules", "__pycache__",
    "Library", ".Trash", "chroma_db", ".docai_backups", "Applications",
    "cache", "build", "dist", "target", "Pods", "DerivedData",
    "flutter", "go", "VirtualBox VMs", "site-packages",
    ".gradle", ".cargo", ".npm", ".cache", "env", "__MACOSX",
})

_SKIP_BUNDLE_SUFFIXES = (
    ".app", ".framework", ".xcframework", ".dsym", ".bundle",
    ".photoslibrary", ".xcodeproj", ".xcworkspace", ".playground",
    ".lproj", ".kext", ".plugin", ".pkg", ".prefpane",
    ".qlgenerator", ".mdimporter",
)


def find_laptop_files(
    query: str = "",
    extensions: Optional[List[str]] = None,
    root_dir: Optional[str] = None,
    limit: int = 20,
    max_walk_sec: float = 2.5,
) -> List[str]:
    """
    Searches the user's Mac for matching files using Spotlight (`mdfind`) with
    a time-bounded recursive `os.walk` fallback. Ranks exact filename matches
    and most-recent modification times highest.
    """
    root = _expand(root_dir) if root_dir else HOME_DIR
    if not os.path.isdir(root):
        root = HOME_DIR

    norm_exts: List[str] = []
    for e in (extensions or []):
        clean_e = str(e or "").strip().lower().lstrip(".")
        if clean_e:
            norm_exts.append(clean_e)

    tokens = [t.lower() for t in re.findall(r"[A-Za-z0-9_.\-]+", query or "") if len(t) >= 2]
    q_low = (query or "").strip().lower()
    seen_paths: set = set()
    candidates: List[str] = []

    def _accept_path(fp: str) -> bool:
        if not fp or not os.path.isfile(fp):
            return False
        bn = os.path.basename(fp)
        if bn.startswith("~$") or bn.startswith("."):
            return False
        parts = fp.split(os.sep)
        if any(skip in parts for skip in (".Trash", ".docai_backups", "node_modules", "__pycache__", ".git", ".venv")):
            return False
        if norm_exts:
            ext = os.path.splitext(bn)[1].lower().lstrip(".")
            if ext not in norm_exts:
                return False
        return True

    # 1. Fast macOS Spotlight query via mdfind
    if os.path.isfile("/usr/bin/mdfind"):
        md_clauses: List[str] = []
        if norm_exts:
            ext_or = " || ".join(f"kMDItemFSName == '*.{e}'c" for e in norm_exts)
            md_clauses.append(f"({ext_or})")
        for tok in tokens[:4]:
            safe_tok = tok.replace("'", "").replace('"', "")
            if safe_tok:
                md_clauses.append(f"kMDItemFSName == '*{safe_tok}*'c")
        if md_clauses:
            md_expr = " && ".join(md_clauses)
            try:
                proc = subprocess.run(
                    ["/usr/bin/mdfind", "-onlyin", root, md_expr],
                    capture_output=True,
                    text=True,
                    timeout=2.5,
                )
                if proc.returncode == 0:
                    for raw_line in proc.stdout.splitlines():
                        fp = raw_line.strip()
                        if fp not in seen_paths and _accept_path(fp):
                            seen_paths.add(fp)
                            candidates.append(fp)
                            if len(candidates) >= max(limit * 4, 80):
                                break
            except Exception:
                pass

    # 2. Time-bounded breadth-first scandir fallback if Spotlight didn't find enough matches
    if len(candidates) < limit and not (tokens and candidates):
        deadline = time.monotonic() + float(max_walk_sec)
        max_dirs_visited = 350
        dirs_visited = 0
        explicit_non_home = bool(root_dir and root != HOME_DIR)
        priority_roots = [root]
        if root == HOME_DIR:
            priority_roots = [
                os.path.expanduser("~/Desktop"),
                os.path.expanduser("~/Documents"),
                os.path.expanduser("~/Downloads"),
                WORKSPACE_DIR,
                os.path.expanduser("~/Pictures"),
                os.path.expanduser("~/Movies"),
                os.path.expanduser("~/Music"),
                HOME_DIR,
            ]
        for scan_root in priority_roots:
            if time.monotonic() > deadline or dirs_visited >= max_dirs_visited:
                break
            if not os.path.isdir(scan_root):
                continue
            root_max_depth = 2 if (scan_root == HOME_DIR and root == HOME_DIR) else (5 if explicit_non_home else 4)
            queue: deque = deque([(scan_root, 0)])
            while queue:
                if time.monotonic() > deadline or dirs_visited >= max_dirs_visited:
                    break
                cur_root, depth = queue.popleft()
                dirs_visited += 1
                try:
                    with os.scandir(cur_root) as it:
                        for entry in it:
                            if time.monotonic() > deadline:
                                break
                            name = entry.name
                            if not name or name.startswith("."):
                                continue
                            fp = entry.path
                            try:
                                if entry.is_symlink():
                                    continue
                                if entry.is_dir(follow_symlinks=False):
                                    if depth >= root_max_depth:
                                        continue
                                    if name in _SKIP_WALK_DIRS:
                                        continue
                                    if name.lower().endswith(_SKIP_BUNDLE_SUFFIXES):
                                        continue
                                    if scan_root == HOME_DIR and depth == 0 and name in (
                                        "Desktop", "Documents", "Downloads", "Pictures", "Movies", "Music"
                                    ):
                                        continue
                                    queue.append((fp, depth + 1))
                                elif entry.is_file(follow_symlinks=False):
                                    if fp in seen_paths or not _accept_path(fp):
                                        continue
                                    low_fp = fp.lower()
                                    low_bn = name.lower()
                                    if tokens:
                                        if not (q_low in low_bn or all(t in low_fp for t in tokens)):
                                            continue
                                    seen_paths.add(fp)
                                    candidates.append(fp)
                                    if len(candidates) >= max(limit * 3, 60):
                                        break
                            except OSError:
                                continue
                except OSError:
                    continue
                if len(candidates) >= max(limit * 3, 60):
                    break
            if scan_root != HOME_DIR and ((tokens and candidates) or len(candidates) >= limit):
                break

    def _score_candidate(fp: str) -> Tuple[int, int, float]:
        bn = os.path.basename(fp).lower()
        stem = os.path.splitext(bn)[0]
        exact = 2 if (q_low and (bn == q_low or stem == q_low)) else (1 if (q_low and q_low in bn) else 0)
        tok_hits = sum(1 for t in tokens if t in bn)
        try:
            mt = os.path.getmtime(fp)
        except OSError:
            mt = 0.0
        return (exact, tok_hits, mt)

    candidates.sort(key=_score_candidate, reverse=True)
    return candidates[:limit]


def open_macos_privacy_pane(pane: str = "full_disk_access") -> Dict[str, Any]:
    """Opens the requested macOS System Settings -> Privacy & Security pane cleanly."""
    pane_map = {
        "full_disk_access": "x-apple.systempreferences:com.apple.preference.security?Privacy_AllFiles",
        "fda": "x-apple.systempreferences:com.apple.preference.security?Privacy_AllFiles",
        "accessibility": "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility",
        "automation": "x-apple.systempreferences:com.apple.preference.security?Privacy_Automation",
        "screen_recording": "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture",
        "files_and_folders": "x-apple.systempreferences:com.apple.preference.security?Privacy_FilesAndFolders",
    }
    key = (pane or "full_disk_access").strip().lower().replace(" ", "_")
    url = pane_map.get(key, "x-apple.systempreferences:com.apple.preference.security?Privacy_AllFiles")
    try:
        subprocess.run(["/usr/bin/open", url], capture_output=True, timeout=6)
        return {"ok": True, "pane": key, "url": url}
    except Exception as exc:
        return {"ok": False, "pane": key, "error": str(exc)}


def check_laptop_access() -> Dict[str, Any]:
    """Probes read access to user folders, Spotlight discovery, Accessibility, and Office AppleEvents."""
    folders_to_check = {
        "home": HOME_DIR,
        "desktop": os.path.expanduser("~/Desktop"),
        "documents": os.path.expanduser("~/Documents"),
        "downloads": os.path.expanduser("~/Downloads"),
        "pictures": os.path.expanduser("~/Pictures"),
        "workspace": WORKSPACE_DIR,
    }
    folder_access: Dict[str, bool] = {}
    for label, path in folders_to_check.items():
        try:
            if os.path.isdir(path):
                _ = os.listdir(path)[:1]
                folder_access[label] = True
            else:
                folder_access[label] = False
        except Exception:
            folder_access[label] = False

    spotlight_ok = False
    try:
        proc = subprocess.run(
            ["/usr/bin/mdfind", "-onlyin", WORKSPACE_DIR, "kMDItemFSName == '*.py'"],
            capture_output=True, text=True, timeout=3.0,
        )
        spotlight_ok = proc.returncode == 0
    except Exception:
        spotlight_ok = False

    mc = run_mac_control(["status"], timeout=6)
    accessibility_trusted = bool(mc.get("accessibility_trusted", False))

    automation_ok = False
    try:
        ap = subprocess.run(
            ["/usr/bin/osascript", "-e", 'tell application "Finder" to get name'],
            capture_output=True, text=True, timeout=3.0,
        )
        automation_ok = ap.returncode == 0 and "finder" in (ap.stdout or "").lower()
    except Exception:
        automation_ok = False

    all_folders_ok = all(folder_access.get(k, False) for k in ("home", "desktop", "documents", "downloads"))
    return {
        "ok": True,
        "folders": folder_access,
        "all_user_folders_accessible": all_folders_ok,
        "spotlight_search": spotlight_ok,
        "accessibility_trusted": accessibility_trusted,
        "finder_automation": automation_ok,
    }


def run_mac_control(args: List[str], timeout: int = 20) -> Dict[str, Any]:
    """Invokes the native Swift mac_control helper and parses its JSON output."""
    if not os.path.isfile(MAC_CONTROL_BIN):
        return {"ok": False, "error": f"mac_control binary missing at {MAC_CONTROL_BIN}"}
    try:
        proc = subprocess.run(
            [MAC_CONTROL_BIN] + args,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        raw = (proc.stdout or "").strip()
        if raw:
            return json.loads(raw)
        return {"ok": False, "error": proc.stderr.strip() or f"mac_control exited {proc.returncode}"}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def get_system_context() -> Dict[str, Any]:
    """Collects live local Mac + Accessibility + Blender bridge state."""
    mc = run_mac_control(["status"], timeout=10)
    bl = blender_bridge.get_blender_status()
    return {
        "home_dir": HOME_DIR,
        "workspace_dir": WORKSPACE_DIR,
        "accessibility_trusted": bool(mc.get("accessibility_trusted", False)),
        "frontmost_app": mc.get("frontmost_app", ""),
        "frontmost_bundle_id": mc.get("frontmost_bundle_id", ""),
        "running_apps": mc.get("running_apps", []),
        "blender_installed": bool(bl.get("installed", False)),
        "blender_app_path": bl.get("app_path", ""),
        "blender_bridge_installed": bool(bl.get("bridge_installed", False)),
        "blender_connected": bool(bl.get("connected", False)),
        "blender_version": bl.get("blender_version", ""),
        "blender_scene": bl.get("scene", []),
    }


def _normalize_step(raw: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    step: Dict[str, Any] = {}
    if isinstance(raw.get("params"), dict):
        step.update(raw["params"])
    for k, v in raw.items():
        if k != "params":
            step[k] = v

    if "tool" not in step and "op" in step:
        step["tool"] = step["op"]
    if "command" not in step and "cmd" in step:
        step["command"] = step["cmd"]
    if "app_name" not in step and "app" in step:
        step["app_name"] = step["app"]
    if "code" not in step and step.get("tool") in ("run_python", "blender_script") and "script" in step:
        step["code"] = step["script"]
    if "script" not in step and step.get("tool") == "applescript" and "code" in step:
        step["script"] = step["code"]
    return step


def is_destructive_step(raw_step: Dict[str, Any]) -> Tuple[bool, str]:
    """Returns (True, warning) for dangerous shell/python/file operations requiring explicit confirmation."""
    step = _normalize_step(raw_step)
    tool = step.get("tool", "")

    if tool == "run_shell":
        cmd = str(step.get("command") or "")
        for pat in DESTRUCTIVE_SHELL_PATTERNS:
            if re.search(pat, cmd, re.IGNORECASE):
                return True, f"Potentially destructive shell command detected: `{cmd}`"
        for prefix in PROTECTED_SYS_PREFIXES:
            if re.search(rf"\b(rm|mv|cp|tee|>)\b.*{re.escape(prefix)}", cmd):
                return True, f"Command modifies protected system folder `{prefix}`"

    elif tool == "run_python":
        code = str(step.get("code") or "")
        if re.search(r"shutil\.rmtree\s*\(\s*['\"](/|~|\$HOME)['\"]", code) or "os.system(\"rm -rf" in code:
            return True, "Python script performs recursive root/home deletion."

    elif tool == "file_op":
        sub = str(step.get("sub_op") or "").lower()
        target = _expand(step.get("path"))
        dest = _expand(step.get("destination"))
        if sub in ("write", "move", "delete", "rm"):
            for p in (target, dest):
                if p and any((p + "/").startswith(pref) for pref in PROTECTED_SYS_PREFIXES):
                    return True, f"File operation targets protected macOS path: {p}"

    return False, ""


def exec_open_app(app_name: str, file_path: Optional[str] = None) -> Dict[str, Any]:
    if not app_name and not file_path:
        return {"ok": False, "tool": "open_app", "error": "app_name or file_path required"}

    cmd = ["/usr/bin/open"]
    if app_name:
        cmd += ["-a", app_name]
    if file_path:
        cmd.append(_expand(file_path))

    proc = _run_cancellable_proc(cmd, timeout=15)
    if proc.get("cancelled"):
        return {"ok": False, "cancelled": True, "tool": "open_app", "error": "Stopped by user."}
    if proc["returncode"] == 0:
        target = app_name or file_path
        return {
            "ok": True,
            "tool": "open_app",
            "summary": f"Opened {target}",
            "output": f"Launched/activated {target}",
        }
    return {
        "ok": False,
        "tool": "open_app",
        "error": proc["stderr"].strip() or f"Failed to open {app_name}",
    }


def exec_run_shell(command: str, cwd: Optional[str] = None, timeout: int = 60) -> Dict[str, Any]:
    if not command.strip():
        return {"ok": False, "tool": "run_shell", "error": "Empty shell command"}
    work_dir = _expand(cwd) if cwd else WORKSPACE_DIR
    if not os.path.isdir(work_dir):
        work_dir = HOME_DIR

    proc = _run_cancellable_proc(["/bin/zsh", "-lc", command], cwd=work_dir, timeout=timeout)
    if proc.get("cancelled"):
        return {"ok": False, "cancelled": True, "tool": "run_shell", "error": "Stopped by user."}
    combined = ((proc["stdout"] or "") + ("\n" + proc["stderr"] if proc["stderr"] else "")).strip()
    if len(combined) > 12000:
        combined = combined[:12000] + "\n... [output truncated] ..."

    return {
        "ok": proc["returncode"] == 0,
        "tool": "run_shell",
        "summary": f"Ran shell command (exit {proc['returncode']})",
        "output": combined or "(command succeeded with no output)",
        "error": None if proc["returncode"] == 0 else (combined or f"Exit code {proc['returncode']}"),
    }


def exec_run_python(code: str, cwd: Optional[str] = None, timeout: int = 60) -> Dict[str, Any]:
    if not code.strip():
        return {"ok": False, "tool": "run_python", "error": "Empty Python script"}
    work_dir = _expand(cwd) if cwd else WORKSPACE_DIR
    if not os.path.isdir(work_dir):
        work_dir = HOME_DIR

    py_bin = VENV_PYTHON if os.path.isfile(VENV_PYTHON) else "/usr/bin/python3"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(code)
        script_path = tf.name

    try:
        proc = _run_cancellable_proc([py_bin, script_path], cwd=work_dir, timeout=timeout)
        if proc.get("cancelled"):
            return {"ok": False, "cancelled": True, "tool": "run_python", "error": "Stopped by user."}
        combined = ((proc["stdout"] or "") + ("\n" + proc["stderr"] if proc["stderr"] else "")).strip()
        if len(combined) > 12000:
            combined = combined[:12000] + "\n... [output truncated] ..."
        return {
            "ok": proc["returncode"] == 0,
            "tool": "run_python",
            "summary": f"Executed Python script (exit {proc['returncode']})",
            "output": combined or "(Python script completed with no output)",
            "error": None if proc["returncode"] == 0 else (combined or f"Exit code {proc['returncode']}"),
        }
    finally:
        if os.path.exists(script_path):
            os.remove(script_path)


def exec_applescript(script: str, timeout: int = 30) -> Dict[str, Any]:
    if not script.strip():
        return {"ok": False, "tool": "applescript", "error": "Empty AppleScript"}

    proc = _run_cancellable_proc(["/usr/bin/osascript", "-"], input_text=script, timeout=timeout)
    if proc.get("cancelled"):
        return {"ok": False, "cancelled": True, "tool": "applescript", "error": "Stopped by user."}
    out = (proc["stdout"] or "").strip()
    err = (proc["stderr"] or "").strip()
    if proc["returncode"] == 0:
        return {
            "ok": True,
            "tool": "applescript",
            "summary": "Executed AppleScript automation",
            "output": out or "(AppleScript succeeded)",
        }
    return {
        "ok": False,
        "tool": "applescript",
        "error": err or f"osascript exited with code {proc['returncode']}",
        "output": out,
    }


def exec_file_op(
    sub_op: str,
    path: str,
    content: Optional[str] = None,
    destination: Optional[str] = None,
    pattern: Optional[str] = None,
) -> Dict[str, Any]:
    sub = (sub_op or "").lower().strip()
    target = _expand(path)

    if sub == "read":
        if not os.path.isfile(target):
            return {"ok": False, "tool": "file_op", "error": f"File not found: {target}"}
        ext = os.path.splitext(target)[1].lower()
        if ext in (".pptx", ".docx", ".pdf"):
            txt = format_structure_for_llm(get_document_structure(target), max_chars=10000)
        else:
            with open(target, "r", encoding="utf-8", errors="replace") as f:
                txt = f.read(12000)
        return {"ok": True, "tool": "file_op", "summary": f"Read {target}", "output": txt}

    if sub == "write":
        os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
        if os.path.isfile(target):
            create_backup(target)
        with open(target, "w", encoding="utf-8") as f:
            f.write(content or "")
        return {
            "ok": True,
            "tool": "file_op",
            "summary": f"Wrote {target}",
            "output": f"Saved {len(content or '')} characters to {target}",
        }

    if sub == "append":
        os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
        if os.path.isfile(target):
            create_backup(target)
        with open(target, "a", encoding="utf-8") as f:
            f.write(content or "")
        return {
            "ok": True,
            "tool": "file_op",
            "summary": f"Appended to {target}",
            "output": f"Appended {len(content or '')} characters to {target}",
        }

    if sub in ("delete", "trash", "rm"):
        if not os.path.exists(target):
            return {"ok": False, "tool": "file_op", "error": f"Path not found: {target}"}
        trash_dir = os.path.expanduser("~/.Trash")
        os.makedirs(trash_dir, exist_ok=True)
        base_name = os.path.basename(target.rstrip(os.sep)) or "item"
        trash_dest = os.path.join(trash_dir, base_name)
        if os.path.exists(trash_dest):
            stem, ext_t = os.path.splitext(base_name)
            trash_dest = os.path.join(trash_dir, f"{stem}_{int(time.time())}{ext_t}")
        shutil.move(target, trash_dest)
        return {
            "ok": True,
            "tool": "file_op",
            "summary": f"Moved {target} to Trash",
            "output": trash_dest,
        }

    if sub == "list":
        if not os.path.isdir(target):
            return {"ok": False, "tool": "file_op", "error": f"Directory not found: {target}"}
        entries = sorted(os.listdir(target))[:200]
        formatted = "\n".join(
            ("[DIR]  " if os.path.isdir(os.path.join(target, e)) else "[FILE] ") + e
            for e in entries
        )
        return {"ok": True, "tool": "file_op", "summary": f"Listed {target}", "output": formatted or "(empty directory)"}

    if sub == "search":
        if not os.path.isdir(target):
            return {"ok": False, "tool": "file_op", "error": f"Search directory not found: {target}"}
        raw_pat = (pattern or "").strip()
        exts = None
        q_str = raw_pat
        if raw_pat.startswith("*.") and len(raw_pat) > 2:
            exts = [raw_pat[2:]]
            q_str = ""
        hits = find_laptop_files(query=q_str, extensions=exts, root_dir=target, limit=100)
        return {
            "ok": True,
            "tool": "file_op",
            "summary": f"Found {len(hits)} match(es) under {target}",
            "output": "\n".join(hits) or "No matching files found.",
        }

    if sub == "mkdir":
        os.makedirs(target, exist_ok=True)
        return {"ok": True, "tool": "file_op", "summary": f"Created folder {target}", "output": target}

    if sub == "move":
        dest = _expand(destination)
        if not dest:
            return {"ok": False, "tool": "file_op", "error": "move requires destination"}
        os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
        shutil.move(target, dest)
        return {"ok": True, "tool": "file_op", "summary": f"Moved {target} -> {dest}", "output": dest}

    if sub == "copy":
        dest = _expand(destination)
        if not dest:
            return {"ok": False, "tool": "file_op", "error": "copy requires destination"}
        os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
        if os.path.isdir(target):
            shutil.copytree(target, dest, dirs_exist_ok=True)
        else:
            shutil.copy2(target, dest)
        return {"ok": True, "tool": "file_op", "summary": f"Copied {target} -> {dest}", "output": dest}

    return {"ok": False, "tool": "file_op", "error": f"Unsupported file_op sub_op: '{sub_op}'"}


def exec_mac_ui(ui_action: str, step: Dict[str, Any]) -> Dict[str, Any]:
    act = (ui_action or "").lower().strip()
    if act in ("status", "frontmost"):
        res = run_mac_control(["status"])
    elif act == "list-apps":
        res = run_mac_control(["list-apps"])
    elif act == "activate":
        res = run_mac_control(["activate", str(step.get("app_name") or "")])
    elif act == "ui-tree":
        app = str(step.get("app_name") or "")
        args = ["ui-tree", app] if app else ["ui-tree"]
        res = run_mac_control(args)
    elif act in ("click", "double-click", "right-click"):
        x = str(step.get("x") or 0)
        y = str(step.get("y") or 0)
        kind = "double" if act == "double-click" else ("right" if act == "right-click" else "single")
        res = run_mac_control(["click", x, y, kind])
    elif act == "type":
        res = run_mac_control(["type", str(step.get("text") or "")])
    elif act == "hotkey":
        res = run_mac_control(["hotkey", str(step.get("combo") or "")])
    elif act == "press-menu":
        res = run_mac_control([
            "press-menu",
            str(step.get("app_name") or ""),
            str(step.get("menu") or ""),
            str(step.get("item") or ""),
        ])
    elif act == "screenshot":
        out_p = _expand(step.get("path") or os.path.join(HOME_DIR, "Desktop", "docai_screenshot.png"))
        res = run_mac_control(["screenshot", out_p])
    else:
        return {"ok": False, "tool": "mac_ui", "error": f"Unknown mac_ui action: '{ui_action}'"}

    return {
        "ok": bool(res.get("ok")),
        "tool": "mac_ui",
        "summary": f"UI action '{act}'" if res.get("ok") else f"UI action '{act}' failed",
        "output": json.dumps(res, indent=2),
        "error": res.get("error"),
        "needs_accessibility": bool(res.get("needs_accessibility", False)),
    }


def exec_blender_script(code: str, auto_launch: bool = True) -> Dict[str, Any]:
    res = blender_bridge.execute_in_blender(code, auto_launch=auto_launch)
    if res.get("ok"):
        objs = res.get("objects") or []
        audit = res.get("audit") or {}
        return {
            "ok": True,
            "tool": "blender_script",
            "summary": f"Built live inside Blender ({len(objs)} scene object(s))",
            "output": (res.get("stdout") or "").strip() or f"Scene now has {len(objs)} object(s).",
            "objects": objs,
            "audit": audit,
            "script_path": res.get("script_path", ""),
            "blender_version": res.get("blender_version", ""),
        }
    return {
        "ok": False,
        "tool": "blender_script",
        "error": res.get("error", "Blender execution failed"),
        "traceback": res.get("traceback", ""),
        "script_path": res.get("script_path", ""),
        "blender_not_installed": bool(res.get("blender_not_installed", False)),
    }


def execute_computer_steps(raw_steps: List[Dict[str, Any]], vector_store: Any = None) -> Dict[str, Any]:
    """Executes normalized computer/OS/app/Blender/everyday steps sequentially."""
    results: List[Dict[str, Any]] = []
    summaries: List[str] = []
    outputs: List[str] = []
    code_previews: List[str] = []
    script_path = ""
    objects: List[Dict[str, Any]] = []
    audit: Dict[str, Any] = {}

    for idx, raw in enumerate(raw_steps, start=1):
        if _CANCEL_EVENT.is_set():
            return {
                "ok": False,
                "cancelled": True,
                "results": results,
                "summary": "Stopped by user",
                "output": "\n\n".join(outputs),
                "code_preview": "\n\n".join(code_previews),
                "script_path": script_path,
                "objects": objects,
                "error": "Stopped by user.",
            }
        step = _normalize_step(raw)
        tool = step.get("tool", "")

        if tool == "open_app":
            res = exec_open_app(str(step.get("app_name") or ""), step.get("file_path"))
        elif tool == "run_shell":
            cmd = str(step.get("command") or "")
            code_previews.append(f"$ {cmd}")
            res = exec_run_shell(cmd, cwd=step.get("cwd"))
        elif tool == "run_python":
            code = str(step.get("code") or "")
            code_previews.append(code)
            res = exec_run_python(code, cwd=step.get("cwd"))
        elif tool == "applescript":
            script = str(step.get("script") or "")
            code_previews.append(script)
            res = exec_applescript(script)
        elif tool == "file_op":
            res = exec_file_op(
                sub_op=str(step.get("sub_op") or "list"),
                path=str(step.get("path") or HOME_DIR),
                content=step.get("content"),
                destination=step.get("destination"),
                pattern=step.get("pattern"),
            )
        elif tool == "mac_ui":
            res = exec_mac_ui(str(step.get("ui_action") or "status"), step)
        elif tool == "everyday_tool":
            res = everyday_tools.execute_everyday_tool(step, vector_store=vector_store)
        elif tool == "blender_script":
            code = str(step.get("code") or "")
            code_previews.append(code)
            res = exec_blender_script(code, auto_launch=True)
            if res.get("script_path"):
                script_path = res["script_path"]
            if res.get("objects"):
                objects = res["objects"]
            if res.get("audit"):
                audit = res["audit"]
        else:
            res = {"ok": False, "tool": tool, "error": f"Unknown tool '{tool}'"}

        results.append(res)
        if res.get("summary"):
            summaries.append(res["summary"])
        if res.get("output"):
            outputs.append(str(res["output"]))

        if not res.get("ok"):
            return {
                "ok": False,
                "cancelled": bool(res.get("cancelled", False)),
                "results": results,
                "summary": "; ".join(summaries) or f"Step {idx} failed",
                "output": "\n\n".join(outputs),
                "code_preview": "\n\n".join(code_previews),
                "script_path": script_path,
                "objects": objects,
                "error": res.get("error", "Execution failed"),
                "needs_accessibility": bool(res.get("needs_accessibility", False)),
                "blender_not_installed": bool(res.get("blender_not_installed", False)),
            }

    return {
        "ok": True,
        "results": results,
        "summary": "; ".join(summaries) if summaries else "Completed task",
        "output": "\n\n".join(outputs),
        "code_preview": "\n\n".join(code_previews),
        "script_path": script_path,
        "objects": objects,
        "audit": audit,
    }
