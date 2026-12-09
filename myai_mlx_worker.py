#!/usr/bin/env python3
"""
MY AI Native MLX Inference & Embedding Server (Apple Silicon GPU / Metal).
Runs standalone inside ~/Library/Application Support/MYAI/train_venv on 127.0.0.1:11439.
Zero Ollama, zero Gemini, zero external network dependencies.
"""

import argparse
import gc
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
import signal
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
from mlx_lm import load as mlx_load
from mlx_lm import stream_generate
from mlx_lm.sample_utils import make_logits_processors, make_sampler

APP_SUPPORT_MYAI = os.path.expanduser("~/Library/Application Support/MYAI")
MODELS_ROOT = os.path.join(APP_SUPPORT_MYAI, "models")
DEFAULT_MODEL_NAME = "myai-v2-native"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 11439

_STATE_LOCK = threading.Lock()
_GEN_LOCK = threading.Lock()
_ABORT_EVENT = threading.Event()

_LOADED_NAME: str = ""
_LOADED_MODEL: Any = None
_LOADED_TOKENIZER: Any = None
_ACTIVE_REQ_GEN: int = 0


def _clear_mlx_cache() -> None:
    for fn in (
        getattr(mx, "clear_cache", None),
        getattr(getattr(mx, "metal", None), "clear_cache", None),
    ):
        if callable(fn):
            try:
                fn()
                return
            except Exception:
                pass


def _dir_size_bytes(path: str) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            fp = os.path.join(root, fn)
            try:
                total += os.path.getsize(fp)
            except OSError:
                pass
    return total


def _discover_models(models_root: str = MODELS_ROOT) -> List[Dict[str, Any]]:
    if not os.path.isdir(models_root):
        return []
    found: List[Dict[str, Any]] = []
    for entry in sorted(os.listdir(models_root)):
        mdir = os.path.join(models_root, entry)
        if not os.path.isdir(mdir):
            continue
        cfg_p = os.path.join(mdir, "config.json")
        has_weights = any(fn.endswith(".safetensors") for fn in os.listdir(mdir))
        if os.path.isfile(cfg_p) and has_weights:
            found.append({
                "name": entry,
                "model": entry,
                "path": mdir,
                "size": _dir_size_bytes(mdir),
                "engine": "myai-native-mlx",
            })
    found.sort(key=lambda m: (0 if m["name"] == DEFAULT_MODEL_NAME else 1, m["name"]))
    return found


def _resolve_model_path(model_name: str) -> Tuple[str, str]:
    models = _discover_models()
    if not models:
        raise FileNotFoundError(f"No fused MLX models found in {MODELS_ROOT}")
    req = (model_name or "").strip()
    if req:
        for m in models:
            if m["name"] == req or m["name"].split(":")[0] == req.split(":")[0]:
                return m["name"], m["path"]
    return models[0]["name"], models[0]["path"]


def _get_loaded_model(model_name: str = DEFAULT_MODEL_NAME) -> Tuple[str, Any, Any]:
    global _LOADED_NAME, _LOADED_MODEL, _LOADED_TOKENIZER
    resolved_name, resolved_path = _resolve_model_path(model_name)
    with _STATE_LOCK:
        if _LOADED_MODEL is not None and _LOADED_NAME == resolved_name:
            return _LOADED_NAME, _LOADED_MODEL, _LOADED_TOKENIZER
        if _LOADED_MODEL is not None:
            _LOADED_MODEL = None
            _LOADED_TOKENIZER = None
            _LOADED_NAME = ""
            gc.collect()
            _clear_mlx_cache()
        adapter_sub = os.path.join(resolved_path, "adapter")
        if os.path.isdir(adapter_sub) and os.path.isfile(os.path.join(adapter_sub, "adapters.safetensors")):
            model, tokenizer = mlx_load(resolved_path, adapter_path=adapter_sub)
        else:
            model, tokenizer = mlx_load(resolved_path)
        mx.eval(model.parameters())
        _LOADED_MODEL = model
        _LOADED_TOKENIZER = tokenizer
        _LOADED_NAME = resolved_name
        return _LOADED_NAME, _LOADED_MODEL, _LOADED_TOKENIZER


def _unload_loaded_model() -> None:
    global _LOADED_NAME, _LOADED_MODEL, _LOADED_TOKENIZER
    with _STATE_LOCK:
        _LOADED_MODEL = None
        _LOADED_TOKENIZER = None
        _LOADED_NAME = ""
    gc.collect()
    _clear_mlx_cache()


def _extract_balanced_json(text: str) -> str:
    txt = (text or "").strip()
    start = txt.find("{")
    if start == -1:
        return txt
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
                    return txt[start : idx + 1]
    end = txt.rfind("}")
    return txt[start : end + 1] if end > start else txt


def _format_prompt(tokenizer: Any, messages: List[Dict[str, str]]) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            try:
                return tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                pass
        except Exception:
            pass
    parts: List[str] = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
    parts.append("<|im_start|>assistant\n")
    return "\n".join(parts)


def _compute_embedding(text: str, model_name: str = DEFAULT_MODEL_NAME) -> List[float]:
    txt = (text or "").strip()
    if not txt:
        return []
    with _GEN_LOCK:
        _, model, tokenizer = _get_loaded_model(model_name)
        enc = tokenizer.encode(txt[:2048]) if hasattr(tokenizer, "encode") else []
        if not enc:
            return []
        ids = mx.array([enc], dtype=mx.int32)
        backbone = getattr(model, "model", model)
        embed_layer = getattr(backbone, "embed_tokens", None) or getattr(backbone, "tok_embeddings", None)
        if embed_layer is None:
            raise RuntimeError("Loaded MLX model has no embed_tokens layer")
        vecs = embed_layer(ids)  # [1, seq, hidden]
        pooled = mx.mean(vecs, axis=1)[0]
        mx.eval(pooled)
        arr = [float(x) for x in pooled.tolist()]
        norm = math.sqrt(sum(v * v for v in arr)) or 1.0
        return [round(v / norm, 6) for v in arr]


class NativeMLXHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length") or "0")
        raw = self.rfile.read(length) if length > 0 else b"{}"
        if not raw.strip():
            return {}
        return json.loads(raw.decode("utf-8", errors="replace"))

    def _send_json(self, status: int, data: Dict[str, Any]) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path.startswith("/health"):
            models = _discover_models()
            self._send_json(200, {
                "ok": True,
                "engine": "myai-native-mlx",
                "device": "apple-silicon-metal",
                "loaded_model": _LOADED_NAME,
                "models": [m["name"] for m in models],
            })
            return
        if self.path.startswith("/models") or self.path.startswith("/api/tags"):
            self._send_json(200, {"models": _discover_models()})
            return
        self._send_json(404, {"error": f"Unknown GET endpoint: {self.path}"})

    def do_POST(self) -> None:
        global _ACTIVE_REQ_GEN
        try:
            req = self._read_json()
        except Exception as exc:
            self._send_json(400, {"error": f"Invalid JSON: {exc}"})
            return

        if self.path == "/abort":
            _ABORT_EVENT.set()
            _ACTIVE_REQ_GEN += 1
            self._send_json(200, {"ok": True, "aborted": True})
            return

        if self.path == "/unload":
            _ABORT_EVENT.set()
            with _GEN_LOCK:
                _unload_loaded_model()
                _ABORT_EVENT.clear()
            self._send_json(200, {"ok": True, "unloaded": True})
            return

        if self.path == "/warmup":
            model_name = str(req.get("model") or DEFAULT_MODEL_NAME)
            try:
                with _GEN_LOCK:
                    loaded_name, _, _ = _get_loaded_model(model_name)
                self._send_json(200, {"ok": True, "model": loaded_name})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": str(exc)})
            return

        if self.path in ("/embed", "/api/embeddings"):
            text = str(req.get("text") or req.get("prompt") or "")
            model_name = str(req.get("model") or DEFAULT_MODEL_NAME)
            try:
                emb = _compute_embedding(text, model_name=model_name)
                self._send_json(200, {"embedding": emb})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            return

        if self.path in ("/chat", "/api/chat"):
            self._handle_chat(req)
            return

        self._send_json(404, {"error": f"Unknown POST endpoint: {self.path}"})

    def _handle_chat(self, req: Dict[str, Any]) -> None:
        global _ACTIVE_REQ_GEN
        _ABORT_EVENT.clear()
        with _STATE_LOCK:
            _ACTIVE_REQ_GEN += 1
            my_gen = _ACTIVE_REQ_GEN

        model_name = str(req.get("model") or DEFAULT_MODEL_NAME)
        messages = req.get("messages") or []
        stream = bool(req.get("stream", False))
        as_json = bool(req.get("as_json", False) or req.get("format"))
        options = req.get("options") or {}
        temperature = float(req.get("temperature", options.get("temperature", 0.2)))
        max_tokens = int(req.get("max_tokens", options.get("num_predict", 1024)))
        rep_penalty = float(req.get("repetition_penalty", 1.04))

        with _GEN_LOCK:
            try:
                _, model, tokenizer = _get_loaded_model(model_name)
                prompt = _format_prompt(tokenizer, messages)
                sampler = make_sampler(temp=max(0.0, temperature), top_p=0.9)
                lp = make_logits_processors(repetition_penalty=rep_penalty, repetition_context_size=64)

                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/x-ndjson")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    for resp in stream_generate(
                        model,
                        tokenizer,
                        prompt,
                        max_tokens=max_tokens,
                        sampler=sampler,
                        logits_processors=lp,
                    ):
                        if _ABORT_EVENT.is_set() or my_gen != _ACTIVE_REQ_GEN:
                            break
                        if resp.text:
                            line = json.dumps({"message": {"content": resp.text}, "done": False}) + "\n"
                            self.wfile.write(line.encode("utf-8"))
                            self.wfile.flush()
                    self.wfile.write((json.dumps({"done": True}) + "\n").encode("utf-8"))
                    self.wfile.flush()
                else:
                    chunks: List[str] = []
                    for resp in stream_generate(
                        model,
                        tokenizer,
                        prompt,
                        max_tokens=max_tokens,
                        sampler=sampler,
                        logits_processors=lp,
                    ):
                        if _ABORT_EVENT.is_set() or my_gen != _ACTIVE_REQ_GEN:
                            raise InterruptedError("Cancelled")
                        if resp.text:
                            chunks.append(resp.text)
                    full_text = "".join(chunks).strip()
                    if as_json:
                        full_text = _extract_balanced_json(full_text)
                    self._send_json(200, {"message": {"content": full_text}, "done": True})
            except BrokenPipeError:
                return
            except InterruptedError:
                try:
                    self._send_json(499, {"error": "Cancelled"})
                except Exception:
                    pass
            except Exception as exc:
                try:
                    self._send_json(500, {"error": str(exc)})
                except Exception:
                    pass


def main() -> None:
    parser = argparse.ArgumentParser(description="MY AI Native MLX Server")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--preload", action="store_true")
    args = parser.parse_args()

    if args.preload:
        try:
            _get_loaded_model(DEFAULT_MODEL_NAME)
        except Exception:
            pass

    server = ThreadingHTTPServer((args.host, int(args.port)), NativeMLXHandler)

    def _shutdown(*_a):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)
    print(f"MY AI Native MLX Server listening on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
