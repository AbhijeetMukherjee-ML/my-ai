"""
Unified Cloud + Local LLM & Vision Provider
Supports optional Gemini, Anthropic Claude, and OpenAI APIs (text + multimodal vision)
with seamless fallback to 100% offline local Ollama (coder + vision models).
Pure Python standard library only.
"""

import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import re
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from ollama_client import OllamaCancelledError, OllamaClient, is_vision_model

CONFIG_DIR = os.path.expanduser("~/Library/Application Support/MYAI")
CONFIG_PATH = os.path.join(CONFIG_DIR, "llm_config.json")

DEFAULT_CONFIG: Dict[str, Any] = {
    "provider": "myai_native",
    "builder_model": "",
    "vision_model": "",
    "auto_gemini_model": "",
    "auto_gemini_key_hash": "",
    "gemini_api_key": "",
    "anthropic_api_key": "",
    "openai_api_key": "",
    "blender_budget_minutes": 120,
    "target_quality_score": 9.3,
    "render_resolution": [1280, 960],
}

DEFAULT_PROVIDER_MODELS: Dict[str, Dict[str, str]] = {
    "gemini": {
        "builder": "gemini-3-flash-preview",
        "vision": "gemini-3-flash-preview",
    },
    "anthropic": {
        "builder": "claude-sonnet-4-20250514",
        "vision": "claude-sonnet-4-20250514",
    },
    "openai": {
        "builder": "gpt-4.1",
        "vision": "gpt-4.1",
    },
}

GEMINI_FALLBACK_CHAIN: Tuple[str, ...] = (
    "gemini-3-flash-preview",
    "gemini-3.5-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-3.1-flash-lite",
    "gemini-3.1-flash-lite-preview",
    "gemma-4-26b-a4b-it",
)


class ProviderHTTPError(RuntimeError):
    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = int(status_code)

_OLLAMA_CODER_PREFERENCE = (
    "qwen2.5-coder",
    "qwen3-coder",
    "qwen3",
    "qwen2.5",
    "deepseek-coder",
    "codellama",
    "llama3",
    "gemma",
    "myai",
    "phi3",
)


class VisionUnavailableError(RuntimeError):
    """Raised when no cloud API key or local Ollama vision model is available."""


def extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Robustly extracts a JSON object from LLM text, handling markdown fences and surrounding prose."""
    txt = (raw_text or "").strip()
    if not txt:
        raise ValueError("Empty LLM JSON output")

    try:
        parsed = json.loads(txt)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    # Strip ```json ... ``` or ``` ... ``` fences
    fenced = re.findall(r"```(?:json)?\s*([\s\S]*?)```", txt, flags=re.IGNORECASE)
    for block in fenced:
        candidate = block.strip()
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass

    # Balanced brace scan starting from each '{'
    starts = [i for i, ch in enumerate(txt) if ch == "{"]
    for start in starts:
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
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    snippet = txt[start : idx + 1]
                    try:
                        parsed = json.loads(snippet)
                        if isinstance(parsed, dict):
                            return parsed
                    except Exception:
                        break

    start = txt.find("{")
    end = txt.rfind("}")
    if start != -1 and end > start:
        parsed = json.loads(txt[start : end + 1])
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("Could not parse valid JSON object from LLM output")


def _mask_key(key: str) -> str:
    k = (key or "").strip()
    if not k:
        return ""
    if len(k) <= 8:
        return "*" * len(k)
    return f"{k[:4]}...{k[-4:]}"


def _is_plausible_api_key(val: str) -> bool:
    """Reject masked placeholders, URLs, and accidental non-key pastes (e.g. prompts with spaces/quotes)."""
    k = (val or "").strip().strip('"').strip("'")
    if not k:
        return False
    if "..." in k or set(k) <= {"*"}:
        return False
    if any(c.isspace() for c in k):
        return False
    if '"' in k or "'" in k:
        return False
    if "://" in k or k.lower().startswith(("http", "www.")):
        return False
    if len(k) < 16 or len(k) > 512:
        return False
    return True


class UnifiedLLMClient:
    """Routes text, JSON, and vision calls across Gemini, Claude, OpenAI, or local Ollama."""

    def __init__(self, ollama: Optional[OllamaClient] = None, config_path: str = CONFIG_PATH):
        self.ollama = ollama or OllamaClient()
        self.config_path = config_path
        self._resp_lock = threading.Lock()
        self._active_responses: set = set()
        self.cancel_event = threading.Event()
        self._last_ollama_model: Optional[str] = None
        self.last_model_used: str = ""
        self._model_cooldowns: Dict[str, float] = {}
        self._gemini_discovery_cache: Tuple[str, str, float] = ("", "", 0.0)

    @staticmethod
    def _key_hash(api_key: str) -> str:
        k = (api_key or "").strip()
        if not k:
            return ""
        return hashlib.sha256(k.encode("utf-8")).hexdigest()[:16]

    def _write_config_atomic(self, cfg: Dict[str, Any]) -> None:
        cfg_dir = os.path.dirname(os.path.abspath(self.config_path))
        os.makedirs(cfg_dir, exist_ok=True)
        tmp_path = f"{self.config_path}.tmp.{os.getpid()}.{threading.get_ident()}"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
        try:
            os.chmod(tmp_path, 0o600)
        except Exception:
            pass
        os.replace(tmp_path, self.config_path)
        try:
            os.chmod(self.config_path, 0o600)
        except Exception:
            pass

    def _list_live_gemini_models(self, api_key: str, timeout: float = 10.0) -> List[str]:
        if not api_key:
            return []
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models"
            f"?key={urllib.parse.quote(api_key, safe='')}&pageSize=100"
        )
        req = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = json.loads(r.read().decode("utf-8", errors="replace"))
        except Exception:
            return []
        out: List[str] = []
        for item in data.get("models") or []:
            methods = item.get("supportedGenerationMethods") or []
            if "generateContent" not in methods:
                continue
            name = str(item.get("name") or "")
            if name.startswith("models/"):
                name = name[len("models/"):]
            if name:
                out.append(name)
        return out

    def _probe_gemini_model_once(self, api_key: str, model: str, timeout: float = 8.0) -> bool:
        if not api_key or not model:
            return False
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{urllib.parse.quote(model, safe='.-_')}:generateContent?key={urllib.parse.quote(api_key, safe='')}"
        )
        payload = {
            "contents": [{"role": "user", "parts": [{"text": "OK"}]}],
            "generationConfig": {"maxOutputTokens": 8},
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = json.loads(r.read().decode("utf-8", errors="replace"))
            return bool(data.get("candidates"))
        except Exception:
            return False

    def discover_best_gemini_model(self, api_key: str, force: bool = False) -> str:
        """
        Prioritizes gemini-4-hydrogen (and newest Gemini 4/5/3 models) and probes
        live Google AI Studio endpoints in parallel to select the newest model
        with active quota for the configured API key.
        """
        key = (api_key or "").strip()
        if not key:
            return DEFAULT_PROVIDER_MODELS["gemini"]["builder"]

        kh = self._key_hash(key)
        now_m = time.monotonic()
        cached_kh, cached_model, cached_ts = self._gemini_discovery_cache
        if not force and cached_kh == kh and cached_model and (now_m - cached_ts) < 600.0:
            return cached_model

        live_models = self._list_live_gemini_models(key)
        live_set = set(live_models)

        excluded_tokens = (
            "tts", "image", "transcribe", "computer-use", "embedding",
            "imagen", "veo", "lyria", "audio", "nano", "lite", "customtools",
        )
        newer_live: List[str] = []
        for m in live_models:
            low = m.lower()
            if (low.startswith("gemini-5") or low.startswith("gemini-4")) and m not in GEMINI_FALLBACK_CHAIN:
                if not any(tok in low for tok in excluded_tokens):
                    newer_live.append(m)

        if live_models:
            chain_filtered = [m for m in GEMINI_FALLBACK_CHAIN if m in live_set]
            candidates: List[str] = []
            if "gemini-4-hydrogen" in live_set:
                candidates.append("gemini-4-hydrogen")
            for m in newer_live:
                if m not in candidates:
                    candidates.append(m)
            for m in chain_filtered:
                if m not in candidates:
                    candidates.append(m)
            if not candidates:
                candidates = list(GEMINI_FALLBACK_CHAIN)
        else:
            candidates = list(GEMINI_FALLBACK_CHAIN)

        selected = ""
        with ThreadPoolExecutor(max_workers=max(1, min(6, len(candidates)))) as pool:
            results = list(pool.map(lambda cm: self._probe_gemini_model_once(key, cm), candidates))
        for cm, ok in zip(candidates, results):
            if ok:
                selected = cm
                break

        if not selected:
            selected = candidates[0] if candidates else DEFAULT_PROVIDER_MODELS["gemini"]["builder"]

        self._gemini_discovery_cache = (kh, selected, time.monotonic())
        self._model_cooldowns.pop(selected, None)

        try:
            cur_cfg = self.load_config()
            if cur_cfg.get("auto_gemini_model") != selected or cur_cfg.get("auto_gemini_key_hash") != kh:
                cur_cfg["auto_gemini_model"] = selected
                cur_cfg["auto_gemini_key_hash"] = kh
                self._write_config_atomic(cur_cfg)
        except Exception:
            pass
        return selected

    def reset_cancel(self) -> None:
        self.cancel_event.clear()
        self.ollama.reset_cancel()

    def abort_active_requests(self) -> None:
        self.cancel_event.set()
        self.ollama.abort_active_requests()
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

    def load_config(self) -> Dict[str, Any]:
        cfg = dict(DEFAULT_CONFIG)
        if os.path.isfile(self.config_path):
            try:
                with open(self.config_path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                if isinstance(raw, dict):
                    cfg.update(raw)
            except Exception:
                pass

        # Environment variable fallback when config key is blank
        if not cfg.get("gemini_api_key"):
            cfg["gemini_api_key"] = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
        if not cfg.get("anthropic_api_key"):
            cfg["anthropic_api_key"] = (os.environ.get("ANTHROPIC_API_KEY") or "").strip()
        if not cfg.get("openai_api_key"):
            cfg["openai_api_key"] = (os.environ.get("OPENAI_API_KEY") or "").strip()

        for key_field in ("gemini_api_key", "anthropic_api_key", "openai_api_key"):
            if cfg.get(key_field) and not _is_plausible_api_key(str(cfg[key_field])):
                cfg[key_field] = ""

        prov = str(cfg.get("provider") or "myai_native").strip().lower()
        if prov not in ("myai_native", "auto", "gemini", "anthropic", "openai", "ollama"):
            prov = "myai_native"
        cfg["provider"] = prov

        try:
            budget_m = int(cfg.get("blender_budget_minutes", 120))
        except Exception:
            budget_m = 120
        cfg["blender_budget_minutes"] = max(1, min(240, budget_m))

        try:
            tq = float(cfg.get("target_quality_score", 9.3))
        except Exception:
            tq = 9.3
        cfg["target_quality_score"] = max(7.0, min(9.9, tq))

        res = cfg.get("render_resolution")
        if not (isinstance(res, (list, tuple)) and len(res) == 2):
            cfg["render_resolution"] = [1280, 960]
        else:
            cfg["render_resolution"] = [max(320, int(res[0])), max(240, int(res[1]))]
        return cfg

    def save_config(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        cur = self.load_config()
        prev_gemini_key = str(cur.get("gemini_api_key") or "").strip()
        # Preserve stored keys unless explicitly overwritten or cleared
        for k in (
            "provider",
            "builder_model",
            "vision_model",
            "blender_budget_minutes",
            "target_quality_score",
            "render_resolution",
        ):
            if k in updates and updates[k] is not None:
                cur[k] = updates[k]

        for key_field in ("gemini_api_key", "anthropic_api_key", "openai_api_key"):
            if key_field in updates and updates[key_field] is not None:
                val = str(updates[key_field]).strip().strip('"').strip("'")
                # Ignore masked placeholders and accidental non-key pastes (e.g. prompts with spaces)
                if _is_plausible_api_key(val):
                    cur[key_field] = val

        if updates.get("clear_gemini_key"):
            cur["gemini_api_key"] = ""
        if updates.get("clear_anthropic_key"):
            cur["anthropic_api_key"] = ""
        if updates.get("clear_openai_key"):
            cur["openai_api_key"] = ""

        new_gemini_key = str(cur.get("gemini_api_key") or "").strip()
        if not new_gemini_key:
            cur["auto_gemini_model"] = ""
            cur["auto_gemini_key_hash"] = ""
            self._gemini_discovery_cache = ("", "", 0.0)
        else:
            cur["auto_gemini_model"] = DEFAULT_PROVIDER_MODELS["gemini"]["builder"]
            cur["auto_gemini_key_hash"] = self._key_hash(new_gemini_key)

        self._write_config_atomic(cur)
        return self.get_public_status()

    def _pick_ollama_builder_model(self) -> str:
        names = self.ollama.get_chat_model_names()
        if not names:
            return "myai:latest"
        best = names[0]
        best_rank = 999
        for n in names:
            low = n.lower()
            if is_vision_model(n):
                continue
            rank = len(_OLLAMA_CODER_PREFERENCE)
            for i, hint in enumerate(_OLLAMA_CODER_PREFERENCE):
                if hint in low:
                    rank = i
                    break
            if rank < best_rank:
                best_rank = rank
                best = n
        return best

    def _pick_ollama_vision_model(self) -> Optional[str]:
        vmodels = self.ollama.get_vision_model_names()
        return vmodels[0] if vmodels else None

    def resolve_provider(self, cfg: Optional[Dict[str, Any]] = None) -> str:
        cfg = cfg or self.load_config()
        prov = cfg.get("provider", "myai_native")
        if prov == "myai_native":
            return "myai_native"
        if prov == "gemini" and cfg.get("gemini_api_key"):
            return "gemini"
        if prov == "anthropic" and cfg.get("anthropic_api_key"):
            return "anthropic"
        if prov == "openai" and cfg.get("openai_api_key"):
            return "openai"
        if prov == "ollama":
            return "ollama"

        # Auto selection: prefer configured cloud API, else local MY AI Native
        if cfg.get("gemini_api_key"):
            return "gemini"
        if cfg.get("anthropic_api_key"):
            return "anthropic"
        if cfg.get("openai_api_key"):
            return "openai"
        return "myai_native"

    def resolve_models(
        self,
        cfg: Optional[Dict[str, Any]] = None,
        preferred_ollama_model: Optional[str] = None,
        high_precision_vision: bool = False,
    ) -> Tuple[str, str, Optional[str]]:
        """Returns (active_provider, builder_model, vision_model_or_none)."""
        cfg = cfg or self.load_config()
        prov = self.resolve_provider(cfg)
        custom_builder = str(cfg.get("builder_model") or "").strip()
        custom_vision = str(cfg.get("vision_model") or "").strip()

        if prov in DEFAULT_PROVIDER_MODELS:
            valid_prefixes = {
                "gemini": ("gemini", "gemma"),
                "anthropic": ("claude",),
                "openai": ("gpt-", "o1", "o3", "o4"),
            }[prov]
            if custom_builder and (":" in custom_builder or not custom_builder.lower().startswith(valid_prefixes)):
                custom_builder = ""
            if custom_vision and (":" in custom_vision or not custom_vision.lower().startswith(valid_prefixes)):
                custom_vision = ""
            auto_builder = DEFAULT_PROVIDER_MODELS[prov]["builder"]
            auto_vision = DEFAULT_PROVIDER_MODELS[prov]["vision"]
            b_model = custom_builder or auto_builder
            v_model = custom_vision or auto_vision
            return prov, b_model, v_model

        cloud_prefixes = ("gemini", "claude", "gpt-", "o1", "o3", "gemma-4")
        if custom_builder and any(custom_builder.lower().startswith(p) for p in cloud_prefixes):
            custom_builder = ""
        if custom_vision and any(custom_vision.lower().startswith(p) for p in cloud_prefixes):
            custom_vision = ""

        if prov == "myai_native":
            b_model = custom_builder or preferred_ollama_model or "myai-v2-native"
            v_model = custom_vision or self._pick_ollama_vision_model()
            return "myai_native", b_model, v_model

        b_model = custom_builder or self._pick_ollama_builder_model() or preferred_ollama_model or "myai:latest"
        v_model = custom_vision or self._pick_ollama_vision_model()
        return "ollama", b_model, v_model

    def has_vision(self, preferred_ollama_model: Optional[str] = None) -> bool:
        _, _, v_model = self.resolve_models(preferred_ollama_model=preferred_ollama_model)
        return bool(v_model)

    def get_public_status(self, preferred_ollama_model: Optional[str] = None) -> Dict[str, Any]:
        cfg = self.load_config()
        prov, b_model, v_model = self.resolve_models(cfg, preferred_ollama_model=preferred_ollama_model)
        g_key = str(cfg.get("gemini_api_key") or "")
        a_key = str(cfg.get("anthropic_api_key") or "")
        o_key = str(cfg.get("openai_api_key") or "")
        return {
            "configured_provider": cfg.get("provider", "auto"),
            "active_provider": prov,
            "builder_model": b_model,
            "vision_model": v_model or "",
            "vision_available": bool(v_model),
            "custom_builder_model": cfg.get("builder_model", ""),
            "custom_vision_model": cfg.get("vision_model", ""),
            "has_gemini_key": bool(g_key),
            "has_anthropic_key": bool(a_key),
            "has_openai_key": bool(o_key),
            "gemini_key_hint": _mask_key(g_key),
            "anthropic_key_hint": _mask_key(a_key),
            "openai_key_hint": _mask_key(o_key),
            "blender_budget_minutes": cfg.get("blender_budget_minutes", 120),
            "target_quality_score": cfg.get("target_quality_score", 9.3),
            "render_resolution": cfg.get("render_resolution", [1280, 960]),
            "ollama_vision_models": self.ollama.get_vision_model_names() if self.ollama.is_running() else [],
        }

    def _http_post_json(
        self,
        url: str,
        headers: Dict[str, str],
        payload: Dict[str, Any],
        timeout: float = 240.0,
        max_retries: int = 3,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        ev = cancel_event or self.cancel_event
        data_bytes = json.dumps(payload).encode("utf-8")
        req_headers = {"Content-Type": "application/json", **headers}

        max_tries = max(1, int(max_retries))
        for attempt in range(max_tries):
            if ev.is_set():
                raise OllamaCancelledError("Cancelled")
            req = urllib.request.Request(url, data=data_bytes, headers=req_headers, method="POST")
            resp = None
            try:
                resp = urllib.request.urlopen(req, timeout=timeout)
                self._register_resp(resp)
                raw = resp.read().decode("utf-8", errors="replace")
                if ev.is_set():
                    raise OllamaCancelledError("Cancelled")
                return json.loads(raw)
            except urllib.error.HTTPError as exc:
                body = ""
                try:
                    body = exc.read().decode("utf-8", errors="replace")[:600]
                except Exception:
                    pass
                if exc.code in (429, 500, 502, 503, 504) and attempt < max_tries - 1:
                    wait_s = min(15.0, 2.0 ** (attempt + 1))
                    deadline = time.monotonic() + wait_s
                    while time.monotonic() < deadline:
                        if ev.is_set():
                            raise OllamaCancelledError("Cancelled")
                        time.sleep(0.2)
                    continue
                raise ProviderHTTPError(exc.code, f"HTTP {exc.code} from AI provider: {body or exc.reason}") from exc
            except OllamaCancelledError:
                raise
            except Exception as exc:
                if ev.is_set():
                    raise OllamaCancelledError("Cancelled")
                if attempt < max_tries - 1 and isinstance(exc, (urllib.error.URLError, TimeoutError, socket.timeout)):
                    time.sleep(1.5)
                    continue
                raise
            finally:
                if resp is not None:
                    self._unregister_resp(resp)
                    try:
                        resp.close()
                    except Exception:
                        pass
        raise RuntimeError("AI provider request failed after retries")

    def _encode_images(self, image_paths: List[str]) -> List[str]:
        encoded: List[str] = []
        for p in image_paths:
            if p and os.path.isfile(p):
                with open(p, "rb") as f:
                    encoded.append(base64.b64encode(f.read()).decode("ascii"))
        return encoded

    def _call_gemini(
        self,
        api_key: str,
        model: str,
        system: str,
        user_prompt: str,
        image_paths: Optional[List[str]] = None,
        as_json: bool = False,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        cancel_event: Optional[threading.Event] = None,
    ) -> str:
        parts: List[Dict[str, Any]] = [{"text": user_prompt}]
        for b64 in self._encode_images(image_paths or []):
            parts.append({"inlineData": {"mimeType": "image/png", "data": b64}})

        base_order: List[str] = [model] + [m for m in GEMINI_FALLBACK_CHAIN if m != model]
        last_err: Optional[Exception] = None
        ev = cancel_event or self.cancel_event

        round_waits = (4.0, 8.0)
        for round_idx in range(3):
            now_m = time.monotonic()
            active_models = [m for m in base_order if self._model_cooldowns.get(m, 0.0) <= now_m]
            short_cooled = [m for m in base_order if 0.0 < (self._model_cooldowns.get(m, 0.0) - now_m) <= 600.0]
            long_cooled = [m for m in base_order if (self._model_cooldowns.get(m, 0.0) - now_m) > 600.0]
            # Prefer active models + short-cooled models; only retry daily-429 long-cooled models if no other candidate exists
            candidates_order: List[str] = (active_models + short_cooled) or long_cooled
            round_had_transient = False
            round_all_daily_429 = True

            for idx, cand_model in enumerate(candidates_order):
                effective_max = int(max_tokens)
                use_thinking_cfg = (
                    (not cand_model.startswith("gemma"))
                    and ("-lite" not in cand_model)
                    and effective_max >= 1024
                    and round_idx == 0
                )
                if use_thinking_cfg:
                    effective_max = max(effective_max, 8192)

                for try_thinking in ([True, False] if use_thinking_cfg else [False]):
                    gen_cfg: Dict[str, Any] = {
                        "temperature": float(temperature),
                        "maxOutputTokens": effective_max,
                    }
                    if try_thinking:
                        gen_cfg["thinkingConfig"] = {"thinkingBudget": 512 if as_json else 1024}
                    if as_json and not cand_model.startswith("gemma"):
                        gen_cfg["responseMimeType"] = "application/json"

                    req_parts = list(parts)
                    use_gemma = cand_model.startswith("gemma")
                    if system and use_gemma:
                        req_parts[0] = {"text": f"{system}\n\n{user_prompt}"}

                    payload: Dict[str, Any] = {
                        "contents": [{"role": "user", "parts": req_parts}],
                        "generationConfig": gen_cfg,
                    }
                    if system and not use_gemma:
                        payload["systemInstruction"] = {"parts": [{"text": system}]}

                    url = (
                        f"https://generativelanguage.googleapis.com/v1beta/models/"
                        f"{urllib.parse.quote(cand_model, safe='.-_')}:generateContent?key={urllib.parse.quote(api_key, safe='')}"
                    )
                    try:
                        data = self._http_post_json(
                            url,
                            {},
                            payload,
                            timeout=65.0 if round_idx == 0 else 90.0,
                            max_retries=1,
                            cancel_event=ev,
                        )
                        candidates = data.get("candidates") or []
                        if not candidates:
                            raise RuntimeError(f"Gemini ({cand_model}) returned no candidates: {json.dumps(data)[:400]}")
                        out_parts = ((candidates[0].get("content") or {}).get("parts")) or []
                        texts = [
                            p.get("text", "")
                            for p in out_parts
                            if isinstance(p, dict) and p.get("text") and not p.get("thought")
                        ]
                        if not texts:
                            texts = [p.get("text", "") for p in out_parts if isinstance(p, dict) and p.get("text")]
                        self._model_cooldowns.pop(cand_model, None)
                        self.last_model_used = cand_model
                        return "\n".join(texts).strip()
                    except ProviderHTTPError as exc:
                        last_err = exc
                        if try_thinking and exc.status_code in (400, 500, 502, 503, 504):
                            continue
                        if exc.status_code in (404, 429, 500, 502, 503, 504):
                            err_low = str(exc).lower()
                            if exc.status_code == 404:
                                cd = 300.0
                                round_all_daily_429 = False
                            elif exc.status_code == 429:
                                if "per day" in err_low or "free_tier_requests" in err_low:
                                    cd = 3600.0
                                else:
                                    cd = 90.0
                                    round_all_daily_429 = False
                                    round_had_transient = True
                            else:
                                cd = 20.0
                                round_all_daily_429 = False
                                round_had_transient = True
                            self._model_cooldowns[cand_model] = time.monotonic() + cd
                            break
                        raise
                    except (TimeoutError, socket.timeout, urllib.error.URLError, OSError) as exc:
                        last_err = exc
                        if try_thinking:
                            continue
                        round_all_daily_429 = False
                        round_had_transient = True
                        self._model_cooldowns[cand_model] = time.monotonic() + 20.0
                        break

            # Cancellable backoff between rounds for transient 5xx/timeouts; fail fast if all candidates hit daily 429 caps
            if round_all_daily_429:
                break
            wait_sec = 0.0
            if round_had_transient and round_idx < 2:
                wait_sec = round_waits[round_idx]

            if wait_sec > 0.0:
                deadline = time.monotonic() + wait_sec
                while time.monotonic() < deadline:
                    if ev.is_set():
                        raise OllamaCancelledError("Cancelled")
                    time.sleep(0.25)
                continue
            break

        if last_err is not None:
            raise last_err
        raise RuntimeError("Gemini fallback chain exhausted")

    def _call_anthropic(
        self,
        api_key: str,
        model: str,
        system: str,
        user_prompt: str,
        image_paths: Optional[List[str]] = None,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        cancel_event: Optional[threading.Event] = None,
    ) -> str:
        content: List[Dict[str, Any]] = []
        for b64 in self._encode_images(image_paths or []):
            content.append({
                "type": "image",
                "source": {"type": "base64", "media_type": "image/png", "data": b64},
            })
        content.append({"type": "text", "text": user_prompt})

        payload: Dict[str, Any] = {
            "model": model,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "messages": [{"role": "user", "content": content}],
        }
        if system:
            payload["system"] = system

        headers = {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        }
        data = self._http_post_json(
            "https://api.anthropic.com/v1/messages",
            headers,
            payload,
            cancel_event=cancel_event,
        )
        blocks = data.get("content") or []
        texts = [b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"]
        return "\n".join(texts).strip()

    def _call_openai(
        self,
        api_key: str,
        model: str,
        system: str,
        user_prompt: str,
        image_paths: Optional[List[str]] = None,
        as_json: bool = False,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        cancel_event: Optional[threading.Event] = None,
    ) -> str:
        messages: List[Dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})

        if image_paths:
            user_content: List[Dict[str, Any]] = [{"type": "text", "text": user_prompt}]
            for b64 in self._encode_images(image_paths):
                user_content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64}", "detail": "high"},
                })
            messages.append({"role": "user", "content": user_content})
        else:
            messages.append({"role": "user", "content": user_prompt})

        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
        }
        if as_json:
            payload["response_format"] = {"type": "json_object"}

        headers = {"Authorization": f"Bearer {api_key}"}
        data = self._http_post_json(
            "https://api.openai.com/v1/chat/completions",
            headers,
            payload,
            cancel_event=cancel_event,
        )
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"OpenAI returned no choices: {json.dumps(data)[:400]}")
        msg = choices[0].get("message") or {}
        return str(msg.get("content") or "").strip()

    def _prepare_ollama_swap(self, target_model: str) -> None:
        if not self.ollama.is_running():
            self.ollama.ensure_running(timeout=10.0)
        if self._last_ollama_model and self._last_ollama_model != target_model:
            self.ollama.unload_model(self._last_ollama_model)
            time.sleep(0.6)
        self._last_ollama_model = target_model

    def generate_text(
        self,
        system: str,
        user_prompt: str,
        role: str = "builder",
        temperature: float = 0.2,
        max_tokens: int = 4096,
        num_ctx: int = 8192,
        preferred_ollama_model: Optional[str] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> str:
        ev = cancel_event or self.cancel_event
        if ev.is_set():
            raise OllamaCancelledError("Cancelled")

        cfg = self.load_config()
        prov, b_model, v_model = self.resolve_models(cfg, preferred_ollama_model=preferred_ollama_model)
        model = b_model if role == "builder" else (v_model or b_model)

        if prov == "gemini":
            return self._call_gemini(
                cfg["gemini_api_key"], model, system, user_prompt,
                as_json=False, temperature=temperature, max_tokens=max_tokens, cancel_event=ev,
            )
        if prov == "anthropic":
            return self._call_anthropic(
                cfg["anthropic_api_key"], model, system, user_prompt,
                temperature=temperature, max_tokens=max_tokens, cancel_event=ev,
            )
        if prov == "openai":
            return self._call_openai(
                cfg["openai_api_key"], model, system, user_prompt,
                as_json=False, temperature=temperature, max_tokens=max_tokens, cancel_event=ev,
            )

        self._prepare_ollama_swap(model)
        self.last_model_used = model
        return self.ollama.chat_text(
            model=model,
            messages=[{"role": "user", "content": user_prompt}],
            system=system,
            temperature=temperature,
            num_predict=min(int(max_tokens), 2800),
            num_ctx=min(int(num_ctx), 4096),
            keep_alive="5m",
            timeout=300.0,
            cancel_event=ev,
        )

    def generate_json(
        self,
        system: str,
        user_prompt: str,
        json_schema: Optional[Dict[str, Any]] = None,
        role: str = "builder",
        temperature: float = 0.1,
        max_tokens: int = 4096,
        num_ctx: int = 8192,
        preferred_ollama_model: Optional[str] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        ev = cancel_event or self.cancel_event
        if ev.is_set():
            raise OllamaCancelledError("Cancelled")

        cfg = self.load_config()
        prov, b_model, v_model = self.resolve_models(cfg, preferred_ollama_model=preferred_ollama_model)
        model = b_model if role == "builder" else (v_model or b_model)

        if prov == "gemini":
            raw = self._call_gemini(
                cfg["gemini_api_key"], model, system, user_prompt,
                as_json=True, temperature=temperature, max_tokens=max_tokens, cancel_event=ev,
            )
            return extract_json_object(raw)
        if prov == "anthropic":
            raw = self._call_anthropic(
                cfg["anthropic_api_key"],
                model,
                system + "\nReturn strictly valid JSON only with no markdown fences or commentary.",
                user_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                cancel_event=ev,
            )
            return extract_json_object(raw)
        if prov == "openai":
            raw = self._call_openai(
                cfg["openai_api_key"], model, system, user_prompt,
                as_json=True, temperature=temperature, max_tokens=max_tokens, cancel_event=ev,
            )
            return extract_json_object(raw)

        self._prepare_ollama_swap(model)
        self.last_model_used = model
        return self.ollama.chat_json(
            model=model,
            messages=[{"role": "user", "content": user_prompt}],
            system=system,
            json_schema=json_schema,
            temperature=temperature,
            num_predict=min(int(max_tokens), 1800),
            num_ctx=min(int(num_ctx), 4096),
            keep_alive="5m",
            timeout=300.0,
            cancel_event=ev,
        )

    def analyze_images_json(
        self,
        system: str,
        user_prompt: str,
        image_paths: List[str],
        json_schema: Optional[Dict[str, Any]] = None,
        temperature: float = 0.1,
        max_tokens: int = 2400,
        high_precision: bool = False,
        preferred_ollama_model: Optional[str] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        ev = cancel_event or self.cancel_event
        if ev.is_set():
            raise OllamaCancelledError("Cancelled")

        cfg = self.load_config()
        prov, _, v_model = self.resolve_models(
            cfg,
            preferred_ollama_model=preferred_ollama_model,
            high_precision_vision=high_precision,
        )
        if not v_model:
            raise VisionUnavailableError(
                "No cloud API key or local Ollama vision model is configured. "
                "Add a Gemini/Claude/OpenAI key or pull a local vision model (e.g. `ollama pull qwen2.5vl`)."
            )

        if prov == "gemini":
            raw = self._call_gemini(
                cfg["gemini_api_key"], v_model, system, user_prompt,
                image_paths=image_paths, as_json=True, temperature=temperature,
                max_tokens=max_tokens, cancel_event=ev,
            )
            return extract_json_object(raw)
        if prov == "anthropic":
            raw = self._call_anthropic(
                cfg["anthropic_api_key"],
                v_model,
                system + "\nReturn strictly valid JSON only with no markdown fences or commentary.",
                user_prompt,
                image_paths=image_paths,
                temperature=temperature,
                max_tokens=max_tokens,
                cancel_event=ev,
            )
            return extract_json_object(raw)
        if prov == "openai":
            raw = self._call_openai(
                cfg["openai_api_key"], v_model, system, user_prompt,
                image_paths=image_paths, as_json=True, temperature=temperature,
                max_tokens=max_tokens, cancel_event=ev,
            )
            return extract_json_object(raw)

        self._prepare_ollama_swap(v_model)
        return self.ollama.chat_vision(
            model=v_model,
            prompt=user_prompt,
            image_paths=image_paths,
            system=system,
            json_schema=json_schema,
            temperature=temperature,
            num_predict=max_tokens,
            num_ctx=4096,
            keep_alive="0",
            timeout=240.0,
            cancel_event=ev,
            as_json=True,
        )

    def test_connection(self) -> Dict[str, Any]:
        cfg = self.load_config()
        status = self.get_public_status()
        prov = status["active_provider"]
        try:
            reply = self.generate_text(
                system="Reply with exactly: OK",
                user_prompt="Ping",
                role="builder",
                temperature=0.0,
                max_tokens=128,
                num_ctx=512,
            )
            used = (self.last_model_used or status["builder_model"]) if prov == "gemini" else status["builder_model"]
            vision_used = status["vision_model"]
            if prov == "gemini" and not str(cfg.get("vision_model") or "").strip():
                vision_used = used
            return {
                "ok": True,
                "provider": prov,
                "builder_model": used,
                "vision_model": vision_used,
                "vision_available": status["vision_available"],
                "reply": reply[:60],
            }
        except Exception as exc:
            return {
                "ok": False,
                "provider": prov,
                "builder_model": status["builder_model"],
                "vision_model": status["vision_model"],
                "vision_available": status["vision_available"],
                "error": str(exc),
            }
