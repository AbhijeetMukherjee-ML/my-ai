"""
Blender Bridge Host Controller
Auto-installs the MY AI Blender startup bridge and communicates with an open
Blender window over a local UNIX socket (/tmp/docai_blender.sock).
100% offline, zero localhost ports.
"""

import json
import os
import plistlib
import re
import shutil
import socket
import subprocess
import time
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

WORKSPACE_DIR = os.path.dirname(os.path.abspath(__file__))
SOCKET_PATH = "/tmp/docai_blender.sock"
BRIDGE_SOURCE = os.path.join(WORKSPACE_DIR, "integrations", "docai_blender_bridge.py")
SCRIPTS_DIR = os.path.join(WORKSPACE_DIR, "blender_scripts")
BLENDER_SUPPORT_DIR = os.path.expanduser("~/Library/Application Support/Blender")


def find_blender_app() -> Optional[str]:
    """Locates Blender.app or blender CLI binary on this Mac."""
    candidates = [
        "/Applications/Blender.app",
        os.path.expanduser("~/Applications/Blender.app"),
        shutil.which("blender"),
    ]
    for path in candidates:
        if path and os.path.exists(path):
            return path

    try:
        proc = subprocess.run(
            ["/usr/bin/mdfind", "kMDItemCFBundleIdentifier == 'org.blenderfoundation.blender'"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        for line in (proc.stdout or "").splitlines():
            p = line.strip()
            if p and os.path.exists(p):
                return p
    except Exception:
        pass
    return None


def get_installed_blender_version(app_path: Optional[str] = None) -> str:
    """Returns installed Blender major.minor version (e.g. '5.3') if detectable."""
    app_path = app_path or find_blender_app()
    if not app_path:
        return ""
    binary = os.path.join(app_path, "Contents", "MacOS", "Blender") if app_path.endswith(".app") else app_path
    if os.path.isfile(binary):
        try:
            proc = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=4)
            m = re.search(r"Blender\s+(\d+\.\d+(?:\.\d+)?)", proc.stdout or "")
            if m:
                return m.group(1)
        except Exception:
            pass
    if app_path.endswith(".app"):
        plist_path = os.path.join(app_path, "Contents", "Info.plist")
        if os.path.isfile(plist_path):
            try:
                with open(plist_path, "rb") as f:
                    info = plistlib.load(f)
                ver = str(info.get("CFBundleShortVersionString", "")).strip()
                if ver:
                    return ver
            except Exception:
                pass
    return ""


def install_blender_startup_bridge() -> Dict[str, Any]:
    """
    Copies docai_blender_bridge.py into ~/Library/Application Support/Blender/<ver>/scripts/startup/
    so Blender automatically starts the UNIX bridge every time the user opens Blender.
    """
    if not os.path.isfile(BRIDGE_SOURCE):
        return {"ok": False, "error": f"Bridge source missing: {BRIDGE_SOURCE}", "installed_paths": []}

    versions = set()
    if os.path.isdir(BLENDER_SUPPORT_DIR):
        for entry in sorted(os.listdir(BLENDER_SUPPORT_DIR)):
            ver_dir = os.path.join(BLENDER_SUPPORT_DIR, entry)
            if os.path.isdir(ver_dir) and not entry.startswith("."):
                versions.add(entry)

    detected_full = get_installed_blender_version()
    if detected_full:
        parts = detected_full.split(".")
        if len(parts) >= 2:
            versions.add(f"{parts[0]}.{parts[1]}")

    installed: List[str] = []
    for entry in sorted(versions):
        startup_dir = os.path.join(BLENDER_SUPPORT_DIR, entry, "scripts", "startup")
        os.makedirs(startup_dir, exist_ok=True)
        dest = os.path.join(startup_dir, "docai_blender_bridge.py")
        shutil.copy2(BRIDGE_SOURCE, dest)
        installed.append(dest)

    return {
        "ok": True,
        "installed_paths": installed,
        "bridge_source": BRIDGE_SOURCE,
        "detected_version": detected_full,
    }


def send_bridge_command(payload: Dict[str, Any], timeout: float = 30.0) -> Optional[Dict[str, Any]]:
    """Sends a JSON command to Blender over AF_UNIX socket."""
    if not os.path.exists(SOCKET_PATH):
        return None
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        sock.connect(SOCKET_PATH)
        sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        chunks = []
        while True:
            data = sock.recv(65536)
            if not data:
                break
            chunks.append(data)
            if b"\n" in data:
                break
        raw = b"".join(chunks).decode("utf-8", errors="replace").strip()
        if not raw:
            return None
        return json.loads(raw)
    except Exception:
        return None
    finally:
        try:
            sock.close()
        except Exception:
            pass


def is_blender_connected() -> bool:
    res = send_bridge_command({"cmd": "ping"}, timeout=2.0)
    return bool(res and res.get("ok"))


def _is_blender_process_running() -> bool:
    try:
        proc = subprocess.run(["/usr/bin/pgrep", "-x", "Blender"], capture_output=True, timeout=2)
        return proc.returncode == 0
    except Exception:
        return False


def get_blender_scene() -> List[Dict[str, Any]]:
    res = send_bridge_command({"cmd": "inspect"}, timeout=3.0)
    if res and res.get("ok"):
        return res.get("objects") or []
    return []


def launch_blender(wait_seconds: float = 15.0) -> Dict[str, Any]:
    """Installs the startup bridge and launches Blender with the live bridge active."""
    app_path = find_blender_app()
    if not app_path:
        return {"ok": False, "connected": False, "error": "Blender.app was not found on this Mac."}

    install_blender_startup_bridge()
    if is_blender_connected():
        try:
            subprocess.run(["/usr/bin/open", "-a", app_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass
        return {
            "ok": True,
            "connected": True,
            "app_path": app_path,
            "blender_version": get_installed_blender_version(app_path),
        }

    if _is_blender_process_running():
        return {
            "ok": False,
            "connected": False,
            "app_path": app_path,
            "blender_version": get_installed_blender_version(app_path),
            "error": (
                "Blender is already running, but the MY Ai bridge is not responding. "
                "Quit Blender (Cmd+Q) and reopen it so the startup bridge connects."
            ),
        }

    try:
        if app_path.endswith(".app"):
            subprocess.Popen(
                ["/usr/bin/open", "-a", app_path, "--args", "--python", BRIDGE_SOURCE],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        else:
            subprocess.Popen(
                [app_path, "--python", BRIDGE_SOURCE],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
    except Exception as exc:
        return {"ok": False, "connected": False, "app_path": app_path, "error": f"Failed to launch Blender: {exc}"}

    deadline = time.time() + max(1.0, float(wait_seconds))
    while time.time() < deadline:
        if is_blender_connected():
            break
        time.sleep(0.5)

    return {
        "ok": True,
        "connected": is_blender_connected(),
        "app_path": app_path,
        "blender_version": get_installed_blender_version(app_path),
    }


def get_blender_status() -> Dict[str, Any]:
    app_path = find_blender_app()
    bridge_paths: List[str] = []
    if os.path.isdir(BLENDER_SUPPORT_DIR):
        for entry in sorted(os.listdir(BLENDER_SUPPORT_DIR)):
            candidate = os.path.join(BLENDER_SUPPORT_DIR, entry, "scripts", "startup", "docai_blender_bridge.py")
            if os.path.isfile(candidate):
                bridge_paths.append(candidate)

    ping_res = send_bridge_command({"cmd": "ping"}, timeout=1.5)
    connected = bool(ping_res and ping_res.get("ok"))
    scene = get_blender_scene() if connected else []
    detected_ver = (ping_res or {}).get("blender_version") or get_installed_blender_version(app_path)

    return {
        "installed": app_path is not None,
        "app_path": app_path or "",
        "bridge_installed": len(bridge_paths) > 0,
        "bridge_paths": bridge_paths,
        "connected": connected,
        "blender_version": detected_ver,
        "scene": scene,
    }


def _save_script_copy(code: str) -> str:
    os.makedirs(SCRIPTS_DIR, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = f"blender_{ts}_{uuid.uuid4().hex[:5]}.py"
    path = os.path.join(SCRIPTS_DIR, fname)
    with open(path, "w", encoding="utf-8") as f:
        f.write(code)
    return path


def execute_in_blender(code: str, auto_launch: bool = True) -> Dict[str, Any]:
    """
    Executes generated Python code live inside an open Blender window via UNIX socket.
    Always saves a local .py copy under blender_scripts/.
    """
    saved_path = _save_script_copy(code)

    if not is_blender_connected():
        app_path = find_blender_app()
        if app_path and auto_launch and not _is_blender_process_running():
            install_blender_startup_bridge()
            try:
                if app_path.endswith(".app"):
                    subprocess.Popen(
                        ["/usr/bin/open", "-a", app_path, "--args", "--python", BRIDGE_SOURCE],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                else:
                    subprocess.Popen(
                        [app_path, "--python", BRIDGE_SOURCE],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        start_new_session=True,
                    )
            except Exception as exc:
                return {
                    "ok": False,
                    "script_path": saved_path,
                    "error": f"Failed to launch Blender: {exc}",
                }

            deadline = time.time() + 15.0
            while time.time() < deadline:
                if is_blender_connected():
                    break
                time.sleep(0.5)

    if is_blender_connected():
        res = send_bridge_command({"cmd": "exec", "code": code}, timeout=300.0)
        if not res:
            return {
                "ok": False,
                "script_path": saved_path,
                "error": "No response from live Blender bridge.",
            }
        res["script_path"] = saved_path
        return res

    app_path = find_blender_app()
    if app_path is None:
        return {
            "ok": False,
            "blender_not_installed": True,
            "script_path": saved_path,
            "error": (
                "Blender is not currently running or installed in /Applications. "
                f"Saved ready-to-run Blender script to {saved_path}. "
                "Once you install or open Blender, MY Ai will connect automatically via its startup bridge."
            ),
        }

    if _is_blender_process_running():
        return {
            "ok": False,
            "blender_not_installed": False,
            "script_path": saved_path,
            "error": (
                "Blender is currently running, but the MY Ai live bridge is not connected "
                "(stale socket or Blender was opened before the bridge was installed). "
                "Quit and reopen Blender (Cmd+Q) to reconnect automatically. "
                f"Saved ready-to-run Blender script to {saved_path}."
            ),
        }

    return {
        "ok": False,
        "blender_not_installed": False,
        "script_path": saved_path,
        "error": (
            f"Blender is installed at {app_path}, but did not connect within 15s. "
            f"Saved ready-to-run Blender script to {saved_path}. "
            "Open Blender to connect automatically via its startup bridge."
        ),
    }


def render_diagnostic_views(out_dir: str, resolution: int = 640, samples: int = 16) -> Dict[str, Any]:
    """Renders 4 diagnostic camera views (hero, side, back, top) from live Blender."""
    res = send_bridge_command(
        {"cmd": "render_views", "out_dir": out_dir, "resolution": int(resolution), "samples": int(samples)},
        timeout=300.0,
    )
    return res or {"ok": False, "error": "No response from Blender bridge during render_views"}


def render_beauty_shot(out_path: str, resolution: Any = (1280, 960), samples: int = 48) -> Dict[str, Any]:
    """Renders a high-resolution studio beauty shot from live Blender."""
    res = send_bridge_command(
        {"cmd": "render_beauty", "out_path": out_path, "resolution": list(resolution), "samples": int(samples)},
        timeout=300.0,
    )
    return res or {"ok": False, "error": "No response from Blender bridge during render_beauty"}


def save_blend_checkpoint(filepath: str) -> Dict[str, Any]:
    """Saves a non-destructive .blend checkpoint copy."""
    res = send_bridge_command({"cmd": "save_blend", "filepath": filepath}, timeout=60.0)
    return res or {"ok": False, "error": "No response from Blender bridge during save_blend"}


def load_blend_checkpoint(filepath: str) -> Dict[str, Any]:
    """Reloads a saved .blend checkpoint into live Blender."""
    res = send_bridge_command({"cmd": "load_blend", "filepath": filepath}, timeout=90.0)
    return res or {"ok": False, "error": "No response from Blender bridge during load_blend"}


def audit_blender_scene() -> Dict[str, Any]:
    """Returns live scene_audit() + scene_summary()."""
    res = send_bridge_command({"cmd": "audit"}, timeout=30.0)
    return res or {"ok": False, "error": "No response from Blender bridge during audit"}


def run_headless_blender_command(
    code: str,
    render_views_dir: Optional[str] = None,
    beauty_path: Optional[str] = None,
    save_blend_path: Optional[str] = None,
    timeout: float = 240.0,
) -> Dict[str, Any]:
    """
    Runs a script in headless Blender (--background) for automated testing without GUI.
    Interactive sessions always prefer the live GUI socket bridge.
    """
    app_path = find_blender_app()
    if not app_path:
        return {"ok": False, "error": "Blender not found"}
    binary = os.path.join(app_path, "Contents", "MacOS", "Blender") if app_path.endswith(".app") else app_path
    import tempfile

    with tempfile.TemporaryDirectory(prefix="myai_bl_headless_") as tmpdir:
        code_file = os.path.join(tmpdir, "payload.py")
        driver_file = os.path.join(tmpdir, "driver.py")
        out_json = os.path.join(tmpdir, "result.json")
        with open(code_file, "w", encoding="utf-8") as f:
            f.write(code)
        driver = f"""
import importlib.util, json
spec = importlib.util.spec_from_file_location("docai_blender_bridge", {BRIDGE_SOURCE!r})
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
with open({code_file!r}, "r", encoding="utf-8") as f:
    src = f.read()
res = mod._execute_request({{"cmd": "exec", "code": src}})
if res.get("ok") and {render_views_dir!r}:
    rv = mod._execute_request({{"cmd": "render_views", "out_dir": {render_views_dir!r}, "resolution": 480, "samples": 12}})
    res["render_views"] = rv
if res.get("ok") and {beauty_path!r}:
    rb = mod._execute_request({{"cmd": "render_beauty", "out_path": {beauty_path!r}, "resolution": [800, 600], "samples": 16}})
    res["render_beauty"] = rb
if res.get("ok") and {save_blend_path!r}:
    sb = mod._execute_request({{"cmd": "save_blend", "filepath": {save_blend_path!r}}})
    res["save_blend"] = sb
with open({out_json!r}, "w", encoding="utf-8") as f:
    json.dump(res, f)
"""
        with open(driver_file, "w", encoding="utf-8") as f:
            f.write(driver)

        proc = subprocess.run(
            [binary, "--background", "--python", driver_file],
            capture_output=True,
            text=True,
            timeout=timeout,
            env={**os.environ, "DOCAI_BLENDER_NO_BRIDGE": "1"},
        )
        if os.path.isfile(out_json):
            with open(out_json, "r", encoding="utf-8") as f:
                data = json.load(f)
            data["headless_stderr"] = (proc.stderr or "")[-1000:]
            return data
        return {
            "ok": False,
            "error": f"Headless Blender exited {proc.returncode}",
            "stdout": (proc.stdout or "")[-1500:],
            "stderr": (proc.stderr or "")[-1500:],
        }
