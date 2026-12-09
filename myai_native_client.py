"""
MY AI Native MLX Client Module
Communicates directly with the local Apple Silicon MLX inference server (`myai_mlx_worker.py`)
on 127.0.0.1:11439. Drop-in compatible with `OllamaClient` while running 100% standalone
(zero Ollama daemon required, zero external internet, instant cancellation).
"""

import json
import os
import socket
import subprocess
import threading
import time
from typing import Any, Dict, Generator, List, Optional
import urllib.error
import urllib.request

from ollama_client import OllamaCancelledError, is_vision_model

NATIVE_MLX_URL = "http://127.0.0.1:11439"
APP_SUPPORT_MYAI = os.path.expanduser("~/Library/Application Support/MYAI")
TRAIN_PY = os.path.join(APP_SUPPORT_MYAI, "train_venv", "bin", "python")
WORKER_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "myai_mlx_worker.py")
MODELS_ROOT = os.path.join(APP_SUPPORT_MYAI, "models")
DEFAULT_NATIVE_MODEL = "myai-v2-native"

_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _extract_balanced_json_dict(raw: str) -> Dict[str, Any]:
    txt = (raw or "").strip()
    try:
        parsed = json.loads(txt)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    start = txt.find("{")
    if start != -1:
        depth = 0
        in_str = False
        esc = False
        for idx in range(start, len(txt)):
            ch = txt[idx]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        return json.loads(txt[start : idx + 1])
    end = txt.rfind("}")
    if start != -1 and end > start:
        return json.loads(txt[start : end + 1])
    raise ValueError("Could not parse JSON object from MY AI Native MLX output")


class NativeMLXClient:
    """Drop-in local AI runtime backed by our fused Apple Silicon MLX weights."""

    def __init__(self, base_url: str = NATIVE_MLX_URL):
        self.base_url = base_url.rstrip("/")
        self._resp_lock = threading.Lock()
        self._active_responses: set = set()
        self.cancel_event = threading.Event()
        self._launch_lock = threading.Lock()

    def _urlopen(self, req: urllib.request.Request, timeout: float):
        if "127.0.0.1" in self.base_url or "localhost" in self.base_url:
            return _DIRECT_OPENER.open(req, timeout=timeout)
        return urllib.request.urlopen(req, timeout=timeout)

    def reset_cancel(self) -> None:
        self.cancel_event.clear()

    def abort_active_requests(self) -> None:
        self.cancel_event.set()
        try:
            req = urllib.request.Request(
                f"{self.base_url}/abort",
                data=b"{}",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self._urlopen(req, timeout=1.5) as r:
                r.read()
        except Exception:
            pass
        with self._resp_lock:
            active = list(self._active_responses)
        for resp in active:
            try:
                raw_fp = getattr(resp, "fp", None)
                raw_sock = getattr(getattr(raw_fp, "raw", None), "_sock", None)
                if raw_sock is not None:
                    try:
                        raw_sock.shutdown(socket.SHUT_RDWR)
                    except Exception:
                        pass
                    try:
                        raw_sock.close()
                    except Exception:
                        pass
            except Exception:
                pass
            try:
                resp.close()
            except Exception:
                pass

    def _register_resp(self, resp: Any) -> None:
        with self._resp_lock:
            self._active_responses.add(resp)

    def _unregister_resp(self, resp: Any) -> None:
        with self._resp_lock:
            self._active_responses.discard(resp)

    def is_running(self) -> bool:
        try:
            req = urllib.request.Request(f"{self.base_url}/health", method="GET")
            with self._urlopen(req, timeout=2.0) as resp:
                return resp.status == 200
        except Exception:
            return False

    def ensure_running(self, timeout: float = 25.0) -> bool:
        if self.is_running():
            return True
        if not os.path.isfile(TRAIN_PY) or not os.path.isfile(WORKER_SCRIPT):
            return False
        with self._launch_lock:
            if self.is_running():
                return True
            try:
                env = os.environ.copy()
                for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
                    env.pop(k, None)
                subprocess.Popen(
                    [TRAIN_PY, "-u", WORKER_SCRIPT],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    stdin=subprocess.DEVNULL,
                    start_new_session=True,
                    env=env,
                )
            except Exception:
                return False

            deadline = time.monotonic() + float(timeout)
            while time.monotonic() < deadline:
                if self.is_running():
                    return True
                time.sleep(0.25)
        return False

    def warmup_model(self, model: str = DEFAULT_NATIVE_MODEL) -> bool:
        if not self.ensure_running():
            return False
        try:
            payload = json.dumps({"model": model or DEFAULT_NATIVE_MODEL}).encode("utf-8")
            req = urllib.request.Request(
                f"{self.base_url}/warmup",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self._urlopen(req, timeout=90) as resp:
                return resp.status == 200
        except Exception:
            return False

    def list_models(self) -> List[Dict[str, Any]]:
        if not self.is_running():
            if not self.ensure_running(timeout=8.0):
                # Fallback to local disk discovery
                if not os.path.isdir(MODELS_ROOT):
                    return []
                return [
                    {"name": d, "model": d}
                    for d in sorted(os.listdir(MODELS_ROOT))
                    if os.path.isdir(os.path.join(MODELS_ROOT, d))
                    and os.path.isfile(os.path.join(MODELS_ROOT, d, "config.json"))
                ]
        try:
            req = urllib.request.Request(f"{self.base_url}/models", method="GET")
            with self._urlopen(req, timeout=5.0) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    return data.get("models", [])
        except Exception:
            pass
        return []

    def get_model_names(self) -> List[str]:
        return [m.get("name", "") for m in self.list_models() if m.get("name")]

    def get_chat_model_names(self) -> List[str]:
        names = [n for n in self.get_model_names() if "embed" not in n.lower()]
        names.sort(key=lambda n: (0 if DEFAULT_NATIVE_MODEL in n.lower() else 1, n.lower()))
        return names or [DEFAULT_NATIVE_MODEL]

    def get_vision_model_names(self) -> List[str]:
        return [n for n in self.get_model_names() if is_vision_model(n)]

    def unload_model(self, model: str = "") -> None:
        if not self.is_running():
            return
        try:
            req = urllib.request.Request(
                f"{self.base_url}/unload",
                data=json.dumps({"model": model}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self._urlopen(req, timeout=10.0) as resp:
                resp.read()
        except Exception:
            pass

    def generate_embedding(self, text: str, model: str = DEFAULT_NATIVE_MODEL) -> Optional[List[float]]:
        if not self.ensure_running(timeout=15.0):
            return None
        try:
            payload = json.dumps({"text": text, "model": model or DEFAULT_NATIVE_MODEL}).encode("utf-8")
            req = urllib.request.Request(
                f"{self.base_url}/embed",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self._urlopen(req, timeout=30.0) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    return data.get("embedding")
        except Exception:
            return None
        return None

    def stream_chat(
        self,
        model: str,
        messages: List[Dict[str, str]],
        system: Optional[str] = None,
        temperature: float = 0.2,
        num_ctx: int = 2048,
        keep_alive: str = "30m",
        timeout: float = 180.0,
        cancel_event: Optional[threading.Event] = None,
    ) -> Generator[str, None, None]:
        ev = cancel_event or self.cancel_event
        if ev.is_set():
            raise OllamaCancelledError("Cancelled")
        if not self.ensure_running(timeout=25.0):
            raise RuntimeError("MY AI Native MLX server failed to start.")

        full_messages = []
        if system:
            full_messages.append({"role": "system", "content": system})
        full_messages.extend(messages)

        payload = json.dumps({
            "model": model or DEFAULT_NATIVE_MODEL,
            "messages": full_messages,
            "stream": True,
            "temperature": float(temperature),
            "max_tokens": min(1600, max(512, int(num_ctx))),
        }).encode("utf-8")

        req = urllib.request.Request(
            f"{self.base_url}/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        resp = None
        try:
            resp = self._urlopen(req, timeout=timeout)
            self._register_resp(resp)
            for raw_line in resp:
                if ev.is_set():
                    raise OllamaCancelledError("Cancelled")
                line = raw_line.decode("utf-8", errors="replace").strip()
                if line:
                    try:
                        chunk = json.loads(line)
                        content = chunk.get("message", {}).get("content", "")
                        if content:
                            yield content
                        if chunk.get("done"):
                            break
                    except json.JSONDecodeError:
                        continue
        except Exception:
            if ev.is_set():
                raise OllamaCancelledError("Cancelled")
            raise
        finally:
            if resp is not None:
                self._unregister_resp(resp)
                try:
                    resp.close()
                except Exception:
                    pass

    def chat_json(
        self,
        model: str,
        messages: List[Dict[str, str]],
        system: Optional[str] = None,
        json_schema: Optional[Dict[str, Any]] = None,
        temperature: float = 0.0,
        num_predict: int = 900,
        num_ctx: int = 2048,
        keep_alive: str = "30m",
        timeout: float = 180.0,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        ev = cancel_event or self.cancel_event
        if ev.is_set():
            raise OllamaCancelledError("Cancelled")
        if not self.ensure_running(timeout=25.0):
            raise RuntimeError("MY AI Native MLX server failed to start.")

        sys_text = (system or "").strip()
        if json_schema:
            req_keys = json_schema.get("required") or list((json_schema.get("properties") or {}).keys())
            sys_text += (
                f"\nReturn ONLY a valid JSON object matching keys {req_keys}. "
                "Do NOT include markdown fences or extra text."
            )
        else:
            sys_text += "\nReturn ONLY a valid JSON object."

        full_messages = [{"role": "system", "content": sys_text.strip()}]
        full_messages.extend(messages)

        payload = json.dumps({
            "model": model or DEFAULT_NATIVE_MODEL,
            "messages": full_messages,
            "stream": False,
            "as_json": True,
            "temperature": float(temperature),
            "max_tokens": int(num_predict),
        }).encode("utf-8")

        req = urllib.request.Request(
            f"{self.base_url}/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        resp = None
        try:
            resp = self._urlopen(req, timeout=timeout)
            self._register_resp(resp)
            raw = resp.read().decode("utf-8")
        except Exception:
            if ev.is_set():
                raise OllamaCancelledError("Cancelled")
            raise
        finally:
            if resp is not None:
                self._unregister_resp(resp)
                try:
                    resp.close()
                except Exception:
                    pass

        if ev.is_set():
            raise OllamaCancelledError("Cancelled")
        data = json.loads(raw)
        content = (data.get("message", {}).get("content", "") or "").strip()
        return _extract_balanced_json_dict(content)

    def chat_text(
        self,
        model: str,
        messages: List[Dict[str, str]],
        system: Optional[str] = None,
        temperature: float = 0.2,
        num_predict: Optional[int] = None,
        num_ctx: int = 2048,
        keep_alive: str = "30m",
        timeout: float = 180.0,
        cancel_event: Optional[threading.Event] = None,
        repetition_penalty: Optional[float] = None,
    ) -> str:
        ev = cancel_event or self.cancel_event
        if ev.is_set():
            raise OllamaCancelledError("Cancelled")
        if not self.ensure_running(timeout=25.0):
            raise RuntimeError("MY AI Native MLX server failed to start.")

        full_messages = []
        if system:
            full_messages.append({"role": "system", "content": system})
        full_messages.extend(messages)

        req_body: Dict[str, Any] = {
            "model": model or DEFAULT_NATIVE_MODEL,
            "messages": full_messages,
            "stream": False,
            "temperature": float(temperature),
            "max_tokens": int(num_predict) if num_predict is not None else 1200,
        }
        if repetition_penalty is not None:
            req_body["repetition_penalty"] = float(repetition_penalty)
        payload = json.dumps(req_body).encode("utf-8")

        req = urllib.request.Request(
            f"{self.base_url}/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        resp = None
        try:
            resp = self._urlopen(req, timeout=timeout)
            self._register_resp(resp)
            raw = resp.read().decode("utf-8")
        except Exception:
            if ev.is_set():
                raise OllamaCancelledError("Cancelled")
            raise
        finally:
            if resp is not None:
                self._unregister_resp(resp)
                try:
                    resp.close()
                except Exception:
                    pass

        if ev.is_set():
            raise OllamaCancelledError("Cancelled")
        data = json.loads(raw)
        return (data.get("message", {}).get("content", "") or "").strip()
