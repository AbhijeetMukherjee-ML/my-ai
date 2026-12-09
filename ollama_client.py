"""
Ollama Client Module
Communicates directly with the local Ollama daemon for inference, chat streaming,
structured JSON editing plans, and local embeddings.
Supports instant cooperative + socket-level hard cancellation.
Uses Python standard library only (zero internet or external dependencies).
"""

import base64
import json
import os
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Generator, List, Optional

DEFAULT_BASE_URL = "http://127.0.0.1:11434"
_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_VISION_HINTS = (
    "vl",
    "vision",
    "llava",
    "minicpm-v",
    "moondream",
    "gemma3",
    "llama3.2-vision",
    "bakllava",
    "pixtral",
    "qwen2.5vl",
    "qwen3-vl",
)


def is_vision_model(name: str) -> bool:
    """Returns True if an Ollama model name is known to support image inputs."""
    low = (name or "").lower()
    if not low or "embed" in low or "minilm" in low or "bge" in low:
        return False
    return any(h in low for h in _VISION_HINTS)


class OllamaCancelledError(Exception):
    """Raised when an in-flight Ollama request is stopped by the user."""


class OllamaClient:
    def __init__(self, base_url: str = DEFAULT_BASE_URL):
        self.base_url = base_url.rstrip("/")
        self._resp_lock = threading.Lock()
        self._active_responses: set = set()
        self.cancel_event = threading.Event()

    def _urlopen(self, req: urllib.request.Request, timeout: float):
        """Bypasses system/env HTTP proxies for local loopback Ollama calls."""
        if "127.0.0.1" in self.base_url or "localhost" in self.base_url:
            return _DIRECT_OPENER.open(req, timeout=timeout)
        return urllib.request.urlopen(req, timeout=timeout)

    def reset_cancel(self) -> None:
        self.cancel_event.clear()

    def abort_active_requests(self) -> None:
        """Immediately signals cancellation and aborts any open HTTP sockets to Ollama."""
        self.cancel_event.set()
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
        """Checks if the local Ollama server is accessible."""
        try:
            req = urllib.request.Request(f"{self.base_url}/api/tags", method="GET")
            with self._urlopen(req, timeout=2.5) as resp:
                return resp.status == 200
        except Exception:
            return False

    def _find_ollama_binary(self) -> Optional[str]:
        candidates = [
            "/opt/homebrew/bin/ollama",
            "/usr/local/bin/ollama",
            shutil.which("ollama"),
        ]
        for path in candidates:
            if path and os.path.isfile(path) and os.access(path, os.X_OK):
                return path
        return None

    def ensure_running(self, timeout: float = 15.0) -> bool:
        """Starts the local Ollama daemon in the background if it is not already running."""
        if self.is_running():
            return True

        ollama_bin = self._find_ollama_binary()
        if not ollama_bin:
            return False

        env = os.environ.copy()
        env["OLLAMA_HOST"] = "127.0.0.1:11434"
        try:
            subprocess.Popen(
                [ollama_bin, "serve"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
                env=env,
                start_new_session=True,
            )
        except Exception:
            return False

        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.is_running():
                return True
            time.sleep(0.4)
        return self.is_running()

    def warmup_model(self, model: str = "myai:latest") -> bool:
        """Pre-loads the model into Apple Silicon GPU memory for fast responses."""
        if not self.is_running():
            return False
        payload = json.dumps({
            "model": model,
            "keep_alive": "30m",
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self._urlopen(req, timeout=90) as resp:
                return resp.status == 200
        except Exception:
            return False

    def list_models(self) -> List[Dict[str, Any]]:
        """Returns the list of locally installed models."""
        try:
            req = urllib.request.Request(f"{self.base_url}/api/tags", method="GET")
            with self._urlopen(req, timeout=5) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    return data.get("models", [])
            return []
        except Exception:
            return []

    def get_model_names(self) -> List[str]:
        """Returns names of all locally installed Ollama models."""
        models = self.list_models()
        return [m.get("name", "") for m in models if m.get("name")]

    def get_chat_model_names(self) -> List[str]:
        """Returns chat/reasoning model names (excluding embedding-only models), prioritizing myai then phi3."""
        names = []
        for name in self.get_model_names():
            low = name.lower()
            if "embed" in low or "minilm" in low or "bge" in low:
                continue
            names.append(name)

        names.sort(
            key=lambda n: (
                0 if "myai" in n.lower() else (1 if "phi3" in n.lower() else 2),
                n.lower(),
            )
        )
        return names

    def get_vision_model_names(self) -> List[str]:
        """Returns installed Ollama models that support multimodal vision inputs."""
        return [n for n in self.get_model_names() if is_vision_model(n)]

    def unload_model(self, model: str) -> None:
        """Immediately unloads a model from Apple Silicon unified memory."""
        if not model or not self.is_running():
            return
        try:
            payload = json.dumps({"model": model, "keep_alive": 0}).encode("utf-8")
            req = urllib.request.Request(
                f"{self.base_url}/api/generate",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self._urlopen(req, timeout=10) as resp:
                resp.read()
        except Exception:
            pass

    def create_custom_model(self, name: str, modelfile_path: str, timeout: float = 180.0) -> Dict[str, Any]:
        """Builds a custom local Ollama model from a Modelfile 100% offline."""
        ollama_bin = self._find_ollama_binary()
        if not ollama_bin:
            return {"ok": False, "error": "ollama CLI binary not found."}
        if not os.path.isfile(modelfile_path):
            return {"ok": False, "error": f"Modelfile not found: {modelfile_path}"}
        self.ensure_running(timeout=10.0)
        try:
            proc = subprocess.run(
                [ollama_bin, "create", name, "-f", modelfile_path],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
            return {
                "ok": proc.returncode == 0,
                "model": name,
                "output": out,
                "error": None if proc.returncode == 0 else (out or f"ollama create exited {proc.returncode}"),
            }
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def generate_embedding(self, text: str, model: str = "nomic-embed-text") -> Optional[List[float]]:
        """Generates embedding for a single text chunk using Ollama without keeping extra model pinned in 8GB RAM."""
        try:
            payload = json.dumps({"model": model, "prompt": text, "keep_alive": "0"}).encode("utf-8")
            req = urllib.request.Request(
                f"{self.base_url}/api/embeddings",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self._urlopen(req, timeout=30) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    return data.get("embedding")
            return None
        except Exception:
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
        """
        Streams chat completion tokens from Ollama using standard library urllib.
        Raises OllamaCancelledError if cancelled mid-stream.
        """
        ev = cancel_event or self.cancel_event
        if ev.is_set():
            raise OllamaCancelledError("Cancelled")

        full_messages = []
        if system:
            full_messages.append({"role": "system", "content": system})
        full_messages.extend(messages)

        payload = json.dumps({
            "model": model,
            "messages": full_messages,
            "stream": True,
            "keep_alive": keep_alive,
            "options": {
                "temperature": temperature,
                "num_ctx": int(num_ctx),
            },
        }).encode("utf-8")

        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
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
                        if chunk.get("done", False):
                            break
                    except json.JSONDecodeError:
                        continue
        except OllamaCancelledError:
            raise
        except Exception as e:
            if ev.is_set():
                raise OllamaCancelledError("Cancelled")
            yield f"\n[Error communicating with local Ollama: {str(e)}]"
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
        num_predict: Optional[int] = 1200,
        num_ctx: int = 2048,
        keep_alive: str = "30m",
        timeout: float = 180.0,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        """
        Executes a structured JSON chat completion against local Ollama.
        Uses Ollama's native JSON Schema `format` constraint when provided.
        """
        ev = cancel_event or self.cancel_event
        if ev.is_set():
            raise OllamaCancelledError("Cancelled")

        full_messages = []
        if system:
            full_messages.append({"role": "system", "content": system})
        full_messages.extend(messages)

        options: Dict[str, Any] = {
            "temperature": temperature,
            "num_ctx": int(num_ctx),
        }
        if num_predict is not None:
            options["num_predict"] = int(num_predict)

        payload = json.dumps({
            "model": model,
            "messages": full_messages,
            "stream": False,
            "keep_alive": keep_alive,
            "format": json_schema if json_schema else "json",
            "options": options,
        }).encode("utf-8")

        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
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
        content = data.get("message", {}).get("content", "").strip()
        if not content:
            raise ValueError("Empty response from local Ollama model")

        try:
            return json.loads(content)
        except json.JSONDecodeError:
            start = content.find("{")
            end = content.rfind("}")
            if start != -1 and end != -1 and end > start:
                return json.loads(content[start : end + 1])
            raise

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
    ) -> str:
        """
        Synchronously generates a non-streaming /api/chat response for internal
        planning, step-by-step reasoning, verification, and critique passes.
        """
        ev = cancel_event or self.cancel_event
        if ev.is_set():
            raise OllamaCancelledError("Cancelled")

        full_messages = []
        if system:
            full_messages.append({"role": "system", "content": system})
        full_messages.extend(messages)

        options: Dict[str, Any] = {
            "temperature": temperature,
            "num_ctx": int(num_ctx),
        }
        if num_predict is not None:
            options["num_predict"] = int(num_predict)

        payload = json.dumps({
            "model": model,
            "messages": full_messages,
            "stream": False,
            "keep_alive": keep_alive,
            "options": options,
        }).encode("utf-8")

        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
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

    def chat_vision(
        self,
        model: str,
        prompt: str,
        image_paths: List[str],
        system: Optional[str] = None,
        json_schema: Optional[Dict[str, Any]] = None,
        temperature: float = 0.1,
        num_predict: int = 1600,
        num_ctx: int = 4096,
        keep_alive: str = "0",
        timeout: float = 240.0,
        cancel_event: Optional[threading.Event] = None,
        as_json: bool = True,
    ) -> Any:
        """Executes a multimodal vision /api/chat request against a local Ollama vision model."""
        ev = cancel_event or self.cancel_event
        if ev.is_set():
            raise OllamaCancelledError("Cancelled")

        b64_images: List[str] = []
        for path in image_paths:
            if path and os.path.isfile(path):
                with open(path, "rb") as f:
                    b64_images.append(base64.b64encode(f.read()).decode("ascii"))
        if not b64_images:
            raise ValueError("No readable image files supplied to chat_vision")

        full_messages: List[Dict[str, Any]] = []
        if system:
            full_messages.append({"role": "system", "content": system})
        full_messages.append({"role": "user", "content": prompt, "images": b64_images})

        body: Dict[str, Any] = {
            "model": model,
            "messages": full_messages,
            "stream": False,
            "keep_alive": keep_alive,
            "options": {
                "temperature": float(temperature),
                "num_ctx": int(num_ctx),
                "num_predict": int(num_predict),
            },
        }
        if json_schema:
            body["format"] = json_schema
        elif as_json:
            body["format"] = "json"

        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(body).encode("utf-8"),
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
        if not as_json and not json_schema:
            return content
        if not content:
            raise ValueError("Empty response from local Ollama vision model")
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            start = content.find("{")
            end = content.rfind("}")
            if start != -1 and end != -1 and end > start:
                return json.loads(content[start : end + 1])
            raise

    def generate(
        self,
        model: str,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.2,
    ) -> str:
        """Synchronously generates a completion from Ollama."""
        messages = [{"role": "user", "content": prompt}]
        chunks = []
        for chunk in self.stream_chat(model, messages, system=system, temperature=temperature):
            chunks.append(chunk)
        return "".join(chunks)
