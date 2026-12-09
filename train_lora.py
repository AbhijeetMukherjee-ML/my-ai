#!/usr/bin/env python3
"""
Clean Anti-Overfit Neural LoRA Fine-Tuning Pipeline on Apple M1 GPU (MLX -> Fused 4-bit Native MLX).
Key features:
  - Uses `--mask-prompt` so training loss only updates on assistant tokens.
  - Resets adapter directory cleanly when `resume=False` so stale overfit checkpoints are never reused.
  - Fuses trained LoRA adapters directly into `~/Library/Application Support/MYAI/models/<target_model>`
    for 100% standalone Apple Silicon MLX inference (with optional `--export-ollama` compatibility).
  - Retrains the from-scratch MLX Neural Intent Router (`myai_router.py --train`).
  - Smoke-tests BOTH concise single-turn Q&A (`len < 80`) AND structured JSON schema output.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Dict

WORKSPACE_DIR = os.path.dirname(os.path.abspath(__file__))
if WORKSPACE_DIR not in sys.path:
    sys.path.insert(0, WORKSPACE_DIR)

from myai_native_client import DEFAULT_NATIVE_MODEL, MODELS_ROOT, NativeMLXClient
from ollama_client import OllamaClient

APP_SUPPORT_MYAI = os.path.expanduser("~/Library/Application Support/MYAI")
TRAIN_PY = os.path.join(APP_SUPPORT_MYAI, "train_venv", "bin", "python")
TRAIN_DIR = os.path.join(APP_SUPPORT_MYAI, "training")
DATA_DIR = os.path.join(TRAIN_DIR, "data")
ADAPTER_DIR = os.path.join(TRAIN_DIR, "adapters")
FUSED_DIR = os.path.join(TRAIN_DIR, "fused_fp16")
MODELFILE_LORA = os.path.join(WORKSPACE_DIR, "Modelfile.lora")
METRICS_PATH = os.path.join(WORKSPACE_DIR, "chroma_db", "lora_metrics.json")

DEFAULT_BASE_MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"


def _resolve_local_base_model(base_model: str) -> str:
    """Resolve HuggingFace repo ID to local cached snapshot path so training runs 100% offline."""
    if os.path.isdir(base_model) and os.path.isfile(os.path.join(base_model, "config.json")):
        return base_model
    if "/" in base_model:
        cache_dir_name = "models--" + base_model.replace("/", "--")
        snap_root = os.path.expanduser(f"~/.cache/huggingface/hub/{cache_dir_name}/snapshots")
        if os.path.isdir(snap_root):
            for entry in sorted(os.listdir(snap_root)):
                cand = os.path.join(snap_root, entry)
                if os.path.isdir(cand) and os.path.isfile(os.path.join(cand, "config.json")):
                    return cand
    return base_model


def _unload_ollama(client: OllamaClient) -> None:
    if not client.is_running():
        return
    for name in client.get_model_names():
        try:
            subprocess.run(
                ["curl", "-s", "http://127.0.0.1:11434/api/generate", "-d", json.dumps({"model": name, "keep_alive": "0"})],
                capture_output=True,
                timeout=5,
            )
        except Exception:
            pass


def _write_modelfile_lora(fused_dir: str) -> None:
    content = (
        f"FROM {fused_dir}\n\n"
        'TEMPLATE """{{- if .Messages }}\n'
        '{{- if .System }}<|im_start|>system\n'
        '{{ .System }}<|im_end|>\n'
        '{{ end }}\n'
        '{{- range $i, $_ := .Messages }}\n'
        '{{- $last := eq (len (slice $.Messages $i)) 1 -}}\n'
        '<|im_start|>{{ .Role }}\n'
        '{{ .Content }}<|im_end|>\n'
        '{{ if $last }}<|im_start|>assistant\n'
        '{{ end }}\n'
        '{{- end }}\n'
        '{{- else }}\n'
        '{{- if .System }}<|im_start|>system\n'
        '{{ .System }}<|im_end|>\n'
        '{{ end }}{{ if .Prompt }}<|im_start|>user\n'
        '{{ .Prompt }}<|im_end|>\n'
        '{{ end }}<|im_start|>assistant\n'
        '{{ end }}{{ .Response }}{{ if .Response }}<|im_end|>{{ end }}"""\n\n'
        "PARAMETER num_ctx 4096\n"
        "PARAMETER temperature 0.1\n"
        "PARAMETER repeat_penalty 1.02\n"
        'PARAMETER stop "<|im_start|>"\n'
        'PARAMETER stop "<|im_end|>"\n'
        'PARAMETER stop "<|endoftext|>"\n\n'
        'SYSTEM """You are MY AI, a private, 100% offline personal assistant running natively on Apple Silicon macOS.\n'
        "Rules:\n"
        "1. Be honest and accurate. Never invent file contents, terminal outputs, hardware specs, or numbers you did not observe.\n"
        "2. Verify macOS commands (`sw_vers`, `sysctl -n machdep.cpu.brand_string`, `hw.memsize`, `df -h /`, `pmset -g batt`).\n"
        "3. When asked for JSON matching a schema, return ONLY compact valid JSON.\n"
        "4. Only read user documents on demand when explicitly requested.\n"
        '5. For math, percentages, and calculations, verify numerically with Python before answering."""\n'
    )
    with open(MODELFILE_LORA, "w", encoding="utf-8") as f:
        f.write(content)


def run_lora_training(
    base_model: str = DEFAULT_BASE_MODEL,
    iters: int = 180,
    num_layers: int = 8,
    max_seq_length: int = 768,
    learning_rate: float = 3e-5,
    resume: bool = False,
    fuse_only: bool = False,
    adapter_dir: str = ADAPTER_DIR,
    data_dir: str = DATA_DIR,
    target_model_name: str = DEFAULT_NATIVE_MODEL,
    val_batches: int = 8,
    steps_per_report: int = 30,
    steps_per_eval: int = 120,
    save_every: int = 180,
    grad_accumulation_steps: int = 2,
    select_best_val_checkpoint: bool = True,
    export_ollama: bool = False,
    retrain_router: bool = True,
) -> Dict[str, Any]:
    if not os.path.isfile(TRAIN_PY):
        raise RuntimeError(f"MLX training python missing at {TRAIN_PY}")
    if not fuse_only and not os.path.isfile(os.path.join(data_dir, "train.jsonl")):
        raise RuntimeError(f"Training dataset missing in {data_dir}; run build_lora_dataset.py first.")

    if not fuse_only and not resume and os.path.isdir(adapter_dir):
        shutil.rmtree(adapter_dir, ignore_errors=True)
    os.makedirs(adapter_dir, exist_ok=True)

    # Free 8 GB unified memory & Metal GPU before training
    native = NativeMLXClient()
    native.unload_model()
    ollama = OllamaClient()
    _unload_ollama(ollama)
    time.sleep(1.0)

    t0 = time.monotonic()
    resolved_base = _resolve_local_base_model(base_model)
    train_env = os.environ.copy()
    train_env["HF_HUB_DISABLE_XET"] = "1"
    train_env["HF_HUB_OFFLINE"] = "1"
    train_env["TRANSFORMERS_OFFLINE"] = "1"
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        train_env.pop(k, None)

    train_losses = []
    val_losses = []
    best_val_iter = None
    best_val_loss = None

    if not fuse_only:
        cmd = [
            TRAIN_PY, "-u", "-m", "mlx_lm", "lora",
            "--model", resolved_base,
            "--train",
            "--data", data_dir,
            "--adapter-path", adapter_dir,
            "--iters", str(iters),
            "--batch-size", "1",
            "--grad-accumulation-steps", str(max(1, int(grad_accumulation_steps))),
            "--num-layers", str(num_layers),
            "--learning-rate", str(learning_rate),
            "--max-seq-length", str(max_seq_length),
            "--val-batches", str(val_batches),
            "--grad-checkpoint",
            "--mask-prompt",
            "--steps-per-report", str(steps_per_report),
            "--steps-per-eval", str(steps_per_eval),
            "--save-every", str(save_every),
        ]
        resume_file = os.path.join(adapter_dir, "adapters.safetensors")
        if resume and os.path.isfile(resume_file):
            cmd += ["--resume-adapter-file", resume_file]

        print(f"=== Starting Clean MLX LoRA Training ({iters} iters, lr={learning_rate}, layers={num_layers}, grad_accum={grad_accumulation_steps}, mask_prompt=True, resume={resume and os.path.isfile(resume_file)}) ===")
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=train_env)
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            clean_line = re.sub(r"\x1b\[[0-9;]*m", "", line)
            if re.search(r"\bnan\b", clean_line.lower()):
                proc.terminate()
                raise RuntimeError(f"Training diverged to NaN: {clean_line.strip()}")
            m_tr = re.search(r"(?:Iter\s+(\d+):\s+Train loss\s+([0-9.]+)|^\s*(\d+)\s+([0-9.]+)\s+[▼▲\-])", clean_line)
            if m_tr:
                it_s = m_tr.group(1) or m_tr.group(3)
                ls_s = m_tr.group(2) or m_tr.group(4)
                train_losses.append({"iter": int(it_s), "loss": float(ls_s)})
            m_val = re.search(r"(?:Iter\s+(\d+):\s+Val loss\s+([0-9.]+)|^\s*(\d+)\s+val\s+([0-9.]+))", clean_line)
            if m_val:
                it_s = m_val.group(1) or m_val.group(3)
                ls_s = m_val.group(2) or m_val.group(4)
                val_losses.append({"iter": int(it_s), "loss": float(ls_s)})

        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"mlx_lm lora failed with exit code {rc}")

        if select_best_val_checkpoint and val_losses:
            candidates = []
            for entry in val_losses:
                it_num = int(entry["iter"])
                if it_num <= 1:
                    continue
                ckpt_file = os.path.join(adapter_dir, f"{it_num:07d}_adapters.safetensors")
                if os.path.isfile(ckpt_file):
                    candidates.append((float(entry["loss"]), it_num, ckpt_file))
            if candidates:
                candidates.sort(key=lambda item: (item[0], -item[1]))
                best_val_loss, best_val_iter, best_ckpt = candidates[0]
                shutil.copy2(best_ckpt, os.path.join(adapter_dir, "adapters.safetensors"))
                print(
                    f"\n=== Selected best-val checkpoint: iter {best_val_iter} "
                    f"(val_loss={best_val_loss:.4f}) from {os.path.basename(best_ckpt)} ==="
                )

    # Fuse directly into standalone 4-bit Native MLX weights directory
    os.makedirs(MODELS_ROOT, exist_ok=True)
    target_dir = os.path.join(MODELS_ROOT, target_model_name)
    staging_dir = f"{target_dir}.staging.{os.getpid()}"
    backup_dir = f"{target_dir}.bak.{os.getpid()}"
    shutil.rmtree(staging_dir, ignore_errors=True)
    shutil.rmtree(backup_dir, ignore_errors=True)

    print(f"\n=== Fusing LoRA weights into 4-bit Native MLX ({target_dir}) ===")
    try:
        fuse_native_cmd = [
            TRAIN_PY, "-u", "-m", "mlx_lm", "fuse",
            "--model", resolved_base,
            "--adapter-path", adapter_dir,
            "--save-path", staging_dir,
        ]
        subprocess.run(fuse_native_cmd, check=True, env=train_env)
        has_cfg = os.path.isfile(os.path.join(staging_dir, "config.json"))
        has_weights = any(fn.endswith(".safetensors") for fn in os.listdir(staging_dir))
        if not (has_cfg and has_weights):
            raise RuntimeError(f"Fused Native MLX model missing config/weights in {staging_dir}")

        native.unload_model()
        time.sleep(0.5)
        if os.path.isdir(target_dir):
            os.replace(target_dir, backup_dir)
        os.replace(staging_dir, target_dir)
        shutil.rmtree(backup_dir, ignore_errors=True)
    except Exception:
        if not os.path.isdir(target_dir) and os.path.isdir(backup_dir):
            os.replace(backup_dir, target_dir)
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    router_meta: Dict[str, Any] = {}
    if retrain_router:
        router_py = os.path.join(WORKSPACE_DIR, "myai_router.py")
        if os.path.isfile(router_py):
            print("\n=== Retraining From-Scratch Neural Intent Router on M1 GPU ===")
            try:
                rproc = subprocess.run(
                    [TRAIN_PY, "-u", router_py, "--train"],
                    capture_output=True, text=True, env=train_env, timeout=180,
                )
                print(rproc.stdout.strip())
                if rproc.returncode == 0:
                    r_weights = os.path.join(MODELS_ROOT, "myai_router.json")
                    if os.path.isfile(r_weights):
                        with open(r_weights, "r", encoding="utf-8") as rf:
                            router_meta = json.load(rf).get("meta") or {}
                else:
                    router_meta = {"error": (rproc.stderr or rproc.stdout or "")[-300:]}
            except Exception as exc:
                router_meta = {"error": str(exc)}

    if export_ollama:
        # Optional legacy Ollama Q4_K_M export
        if os.path.isdir(FUSED_DIR):
            shutil.rmtree(FUSED_DIR, ignore_errors=True)
        os.makedirs(FUSED_DIR, exist_ok=True)
        print("\n=== Optional Export: Fusing & dequantizing LoRA weights for Ollama ===")
        fuse_cmd = [
            TRAIN_PY, "-u", "-m", "mlx_lm", "fuse",
            "--model", resolved_base,
            "--adapter-path", adapter_dir,
            "--save-path", FUSED_DIR,
            "--dequantize",
        ]
        subprocess.run(fuse_cmd, check=True, env=train_env)
        cfg_path = os.path.join(FUSED_DIR, "config.json")
        if os.path.isfile(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as cf:
                cfg = json.load(cf)
            removed = False
            for key in ("quantization", "quantization_config"):
                if key in cfg:
                    cfg.pop(key, None)
                    removed = True
            if removed:
                with open(cfg_path, "w", encoding="utf-8") as cf:
                    json.dump(cfg, cf, indent=2)
        _write_modelfile_lora(FUSED_DIR)
        ollama.ensure_running(timeout=15.0)
        ollama_bin = ollama._find_ollama_binary() or "/opt/homebrew/bin/ollama"
        try:
            subprocess.run([ollama_bin, "create", "myai", "-f", MODELFILE_LORA, "-q", "q4_K_M"], check=True)
        finally:
            shutil.rmtree(FUSED_DIR, ignore_errors=True)

    # Smoke-test fine-tuned Native MLX model
    print(f"\n=== Smoke-testing Native MLX model ({target_model_name}) ===")
    assert native.ensure_running(timeout=25.0), "MY AI Native MLX server failed to start"
    assert native.warmup_model(target_model_name), f"Failed warming up {target_model_name}"
    t_chat0 = time.monotonic()
    ans = native.chat_text(
        target_model_name,
        [{"role": "user", "content": "What is the capital of France? One word."}],
        system="Answer concisely.",
        num_predict=64,
    )
    chat_dt = round(time.monotonic() - t_chat0, 2)
    assert "paris" in ans.lower() and len(ans) < 80, f"Smoke chat repetition/quality check failed: {ans!r}"

    t_json0 = time.monotonic()
    jres = native.chat_json(
        target_model_name,
        [{"role": "user", "content": "A team does 12 tasks/day for 5 days. Write reasoning and print total in Python."}],
        system="You solve math problems carefully. Write reasoning in `reasoning` and executable Python 3 in `python_code` using print(...).",
        json_schema={
            "type": "object",
            "properties": {"reasoning": {"type": "string"}, "python_code": {"type": "string"}},
            "required": ["reasoning", "python_code"],
        },
        temperature=0.0,
        num_predict=200,
    )
    json_dt = round(time.monotonic() - t_json0, 2)

    elapsed = round(time.monotonic() - t0, 1)
    metrics = {
        "engine": "myai-native-mlx",
        "target_model": target_model_name,
        "adapter_dir": adapter_dir,
        "base_model": base_model,
        "iters": iters,
        "num_layers": num_layers,
        "grad_accumulation_steps": grad_accumulation_steps,
        "max_seq_length": max_seq_length,
        "learning_rate": learning_rate,
        "mask_prompt": True,
        "resume": resume,
        "elapsed_sec": elapsed,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "best_val_iter": best_val_iter,
        "best_val_loss": best_val_loss,
        "initial_val_loss": val_losses[0]["loss"] if val_losses else None,
        "final_val_loss": val_losses[-1]["loss"] if val_losses else None,
        "initial_train_loss": train_losses[0]["loss"] if train_losses else None,
        "final_train_loss": train_losses[-1]["loss"] if train_losses else None,
        "router_meta": router_meta,
        "smoke_chat": {"latency_sec": chat_dt, "output": ans},
        "smoke_json": {"latency_sec": json_dt, "output": jres},
    }
    os.makedirs(os.path.dirname(METRICS_PATH), exist_ok=True)
    with open(METRICS_PATH, "w", encoding="utf-8") as mf:
        json.dump(metrics, mf, indent=2)
    print("\nLoRA Metrics Summary:", json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clean MLX LoRA trainer for MY AI Native MLX")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--iters", type=int, default=180)
    parser.add_argument("--num-layers", type=int, default=8)
    parser.add_argument("--max-seq-length", type=int, default=768)
    parser.add_argument("--lr", "--learning-rate", dest="lr", type=float, default=2e-5)
    parser.add_argument("--val-batches", type=int, default=8)
    parser.add_argument("--steps-per-report", type=int, default=30)
    parser.add_argument("--steps-per-eval", type=int, default=120)
    parser.add_argument("--save-every", type=int, default=180)
    parser.add_argument("--grad-accumulation-steps", type=int, default=2)
    parser.add_argument("--no-best-ckpt", action="store_true")
    parser.add_argument("--adapter-dir", default=ADAPTER_DIR)
    parser.add_argument("--data-dir", default=DATA_DIR)
    parser.add_argument("--target-model", default=DEFAULT_NATIVE_MODEL)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fuse-only", action="store_true")
    parser.add_argument("--export-ollama", action="store_true")
    parser.add_argument("--no-router", action="store_true")
    args = parser.parse_args()
    run_lora_training(
        base_model=args.base_model,
        iters=args.iters,
        num_layers=args.num_layers,
        max_seq_length=args.max_seq_length,
        learning_rate=args.lr,
        resume=args.resume,
        fuse_only=args.fuse_only,
        adapter_dir=args.adapter_dir,
        data_dir=args.data_dir,
        target_model_name=args.target_model,
        val_batches=args.val_batches,
        steps_per_report=args.steps_per_report,
        steps_per_eval=args.steps_per_eval,
        save_every=args.save_every,
        grad_accumulation_steps=args.grad_accumulation_steps,
        select_best_val_checkpoint=not args.no_best_ckpt,
        export_ollama=args.export_ollama,
        retrain_router=not args.no_router,
    )
