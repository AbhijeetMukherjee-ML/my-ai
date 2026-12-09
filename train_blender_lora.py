#!/usr/bin/env python3
"""
Dedicated GPU-Safe Blender 5.3 Heavy 3D MLX LoRA Fine-Tuning Pipeline (Apple M1).
Strictly isolated from the general MY AI training pipeline:
  - Dataset:  ~/Library/Application Support/MYAI/training/blender_data
  - Adapters: ~/Library/Application Support/MYAI/training/adapters_blender
  - Target:   ~/Library/Application Support/MYAI/models/myai-blender-3d (or candidate)
  - Metrics:  chroma_db/blender_lora_metrics.json

Includes `wait_for_gpu_free()` so it never contends for Metal 8 GB unified memory
with any active training/evaluation process from another chat.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from typing import Any, Dict, List, Optional

WORKSPACE_DIR = os.path.dirname(os.path.abspath(__file__))
if WORKSPACE_DIR not in sys.path:
    sys.path.insert(0, WORKSPACE_DIR)

from blender_master_builder import extract_python_code, validate_blender_script_safety
from build_blender_lora_dataset import NATIVE_BLENDER_SYSTEM_PROMPT
from myai_native_client import MODELS_ROOT, NativeMLXClient
from ollama_client import OllamaClient

APP_SUPPORT_MYAI = os.path.expanduser("~/Library/Application Support/MYAI")
TRAIN_PY = os.path.join(APP_SUPPORT_MYAI, "train_venv", "bin", "python")
TRAIN_DIR = os.path.join(APP_SUPPORT_MYAI, "training")
DATA_DIR = os.path.join(TRAIN_DIR, "blender_data")
ADAPTER_DIR = os.path.join(TRAIN_DIR, "adapters_blender")
BEST_ADAPTER_DIR = os.path.join(TRAIN_DIR, "adapters_blender_best")
METRICS_PATH = os.path.join(WORKSPACE_DIR, "chroma_db", "blender_lora_metrics.json")
WORKER_SCRIPT = os.path.join(WORKSPACE_DIR, "myai_mlx_worker.py")

DEFAULT_BASE_MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
DEFAULT_BLENDER_MODEL = "myai-blender-3d"
OTHER_GPU_REGEX = r"mlx_lm|train_lora\.py|train_and_eval\.py|eval_myai_offline\.py|eval_hard_stress\.py"


def _resolve_local_base_model(base_model: str) -> str:
    if os.path.isdir(base_model) and os.path.isfile(os.path.join(base_model, "config.json")):
        return base_model
    if "/" in base_model:
        cache_dir_name = "models--" + base_model.replace("/", "--")
        snap_root = os.path.expanduser(
            f"~/.cache/huggingface/hub/{cache_dir_name}/snapshots"
        )
        if os.path.isdir(snap_root):
            for entry in sorted(os.listdir(snap_root)):
                cand = os.path.join(snap_root, entry)
                if os.path.isdir(cand) and os.path.isfile(os.path.join(cand, "config.json")):
                    return cand
    return base_model


def _active_other_gpu_pids() -> List[str]:
    my_pid = str(os.getpid())
    try:
        proc = subprocess.run(
            ["pgrep", "-f", OTHER_GPU_REGEX],
            capture_output=True, text=True, timeout=5,
        )
        pids = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip() and ln.strip() != my_pid]
        return pids
    except Exception:
        return []


def _other_candidate_active() -> bool:
    if not os.path.isdir(MODELS_ROOT):
        return False
    return any(
        os.path.isdir(os.path.join(MODELS_ROOT, d))
        and ".staging" in d
        and not d.startswith("myai-blender-3d")
        for d in os.listdir(MODELS_ROOT)
    )


def _start_isolated_worker(port: int) -> subprocess.Popen:
    env = os.environ.copy()
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        env.pop(k, None)
    proc = subprocess.Popen(
        [TRAIN_PY, "-u", WORKER_SCRIPT, "--host", "127.0.0.1", "--port", str(port)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
    )
    probe = NativeMLXClient(base_url=f"http://127.0.0.1:{port}")
    deadline = time.monotonic() + 25.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Isolated MLX worker exited early on port {port} (rc={proc.returncode})")
        if probe.is_running():
            return proc
        time.sleep(0.4)
    proc.terminate()
    raise RuntimeError(f"Timed out waiting for isolated MLX worker on port {port}")


def _stop_isolated_worker(proc: Optional[subprocess.Popen]) -> None:
    if proc is None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=5)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def wait_for_gpu_free(
    timeout_sec: float = 3600.0,
    poll_sec: float = 15.0,
    wait_for_candidate_clear: bool = False,
) -> None:
    """Waits politely if another chat's MLX training/eval holds the Apple M1 GPU."""
    deadline = time.monotonic() + float(timeout_sec)
    announced = False
    while True:
        pids = _active_other_gpu_pids()
        cand_active = wait_for_candidate_clear and _other_candidate_active()
        if not pids and not cand_active:
            if announced:
                print("=== No active GPU tasks detected; re-checking in 20s to ensure idle... ===")
                time.sleep(20.0)
                if _active_other_gpu_pids() or (wait_for_candidate_clear and _other_candidate_active()):
                    continue
                print("=== M1 GPU confirmed free! Proceeding with Blender 3D training. ===")
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting for active GPU processes to exit: pids={pids} cand_active={cand_active}")
        if not announced:
            print(f"=== Waiting for other chat's MLX GPU pipeline (pids={pids}, candidate_dir={cand_active}) to finish... ===")
            announced = True
        time.sleep(float(poll_sec))


def _unload_ollama(client: OllamaClient) -> None:
    if not client.is_running():
        return
    for name in client.get_model_names():
        try:
            subprocess.run(
                ["curl", "-s", "http://127.0.0.1:11434/api/generate", "-d", json.dumps({"model": name, "keep_alive": "0"})],
                capture_output=True, timeout=5,
            )
        except Exception:
            pass


def run_blender_lora_training(
    base_model: str = DEFAULT_BASE_MODEL,
    iters: int = 260,
    num_layers: int = 8,
    grad_accumulation_steps: int = 2,
    max_seq_length: int = 1536,
    learning_rate: float = 3e-5,
    resume: bool = False,
    fuse_only: bool = False,
    adapter_dir: str = ADAPTER_DIR,
    target_model_name: str = DEFAULT_BLENDER_MODEL,
    val_batches: int = 8,
    steps_per_report: int = 20,
    steps_per_eval: int = 65,
    save_every: int = 130,
    wait_gpu_timeout: float = 2400.0,
    smoke_port: int = 11440,
) -> Dict[str, Any]:
    if not os.path.isfile(TRAIN_PY):
        raise RuntimeError(f"MLX training python missing at {TRAIN_PY}")
    if not fuse_only and not os.path.isfile(os.path.join(DATA_DIR, "train.jsonl")):
        raise RuntimeError(f"Blender dataset missing in {DATA_DIR}; run build_blender_lora_dataset.py first.")

    wait_for_gpu_free(
        timeout_sec=wait_gpu_timeout,
        wait_for_candidate_clear=(target_model_name == "myai-blender-3d-candidate"),
    )

    if not fuse_only and not resume and os.path.isdir(adapter_dir):
        shutil.rmtree(adapter_dir, ignore_errors=True)
    os.makedirs(adapter_dir, exist_ok=True)

    native = NativeMLXClient()
    if not fuse_only:
        native.unload_model()
        _unload_ollama(OllamaClient())
        time.sleep(1.5)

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

    if not fuse_only:
        cmd = [
            TRAIN_PY, "-u", "-m", "mlx_lm", "lora",
            "--model", resolved_base,
            "--train",
            "--data", DATA_DIR,
            "--adapter-path", adapter_dir,
            "--iters", str(iters),
            "--batch-size", "1",
            "--grad-accumulation-steps", str(grad_accumulation_steps),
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

        print(
            f"=== Starting Blender 3D MLX LoRA Training "
            f"(iters={iters}, seq={max_seq_length}, lr={learning_rate}, layers={num_layers}, grad_accum={grad_accumulation_steps}, mask_prompt=True) ==="
        )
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
                train_losses.append({"iter": int(m_tr.group(1) or m_tr.group(3)), "loss": float(m_tr.group(2) or m_tr.group(4))})
            m_val = re.search(r"(?:Iter\s+(\d+):\s+Val loss\s+([0-9.]+)|^\s*(\d+)\s+val\s+([0-9.]+))", clean_line)
            if m_val:
                val_losses.append({"iter": int(m_val.group(1) or m_val.group(3)), "loss": float(m_val.group(2) or m_val.group(4))})

        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"mlx_lm lora failed with exit code {rc}")

    # Select best validation checkpoint if saved on disk
    best_val_iter = None
    best_val_loss = None
    valid_ckpts = []
    for entry in val_losses:
        it = int(entry["iter"])
        if it <= 1:
            continue
        ckpt_path = os.path.join(adapter_dir, f"{it:07d}_adapters.safetensors")
        if os.path.isfile(ckpt_path):
            valid_ckpts.append((float(entry["loss"]), it, ckpt_path))
    if valid_ckpts:
        valid_ckpts.sort(key=lambda item: (item[0], -item[1]))
        best_val_loss, best_val_iter, best_ckpt_path = valid_ckpts[0]
        shutil.copy2(best_ckpt_path, os.path.join(adapter_dir, "adapters.safetensors"))
        print(f"=== Selected best checkpoint iter={best_val_iter} (val_loss={best_val_loss:.4f}) for fusion ===", flush=True)

    # Package base 4-bit model + lossless fp16 LoRA adapter into standalone Native MLX dir
    # (Avoids 4-bit re-quantization degradation from mlx_lm fuse)
    os.makedirs(MODELS_ROOT, exist_ok=True)
    target_dir = os.path.join(MODELS_ROOT, target_model_name)
    staging_dir = f"{target_dir}.staging.{os.getpid()}"
    backup_dir = f"{target_dir}.bak.{os.getpid()}"
    shutil.rmtree(staging_dir, ignore_errors=True)
    shutil.rmtree(backup_dir, ignore_errors=True)

    print(f"\n=== Packaging Lossless Base + FP16 LoRA Adapter into Native MLX ({target_dir}) ===")
    try:
        os.makedirs(staging_dir, exist_ok=True)
        for fn in os.listdir(resolved_base):
            src_fp = os.path.join(resolved_base, fn)
            dst_fp = os.path.join(staging_dir, fn)
            if os.path.isfile(src_fp):
                try:
                    os.link(src_fp, dst_fp)
                except OSError:
                    shutil.copy2(src_fp, dst_fp)
        adapter_dst = os.path.join(staging_dir, "adapter")
        os.makedirs(adapter_dst, exist_ok=True)
        for afn in ("adapter_config.json", "adapters.safetensors"):
            src_a = os.path.join(adapter_dir, afn)
            if os.path.isfile(src_a):
                shutil.copy2(src_a, os.path.join(adapter_dst, afn))

        has_cfg = os.path.isfile(os.path.join(staging_dir, "config.json"))
        has_weights = any(fn.endswith(".safetensors") for fn in os.listdir(staging_dir))
        has_adapter = os.path.isfile(os.path.join(adapter_dst, "adapters.safetensors"))
        if not (has_cfg and has_weights and has_adapter):
            raise RuntimeError(f"Packaged staging dir incomplete: {staging_dir}")
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open("http://127.0.0.1:11439/health", timeout=2.0) as resp:
                info = json.loads(resp.read().decode("utf-8", errors="replace"))
            if info.get("loaded_model") == target_model_name:
                native.unload_model()
                time.sleep(0.5)
        except Exception:
            pass
        if os.path.isdir(target_dir):
            os.replace(target_dir, backup_dir)
        os.replace(staging_dir, target_dir)
        shutil.rmtree(backup_dir, ignore_errors=True)
    except Exception:
        if not os.path.isdir(target_dir) and os.path.isdir(backup_dir):
            os.replace(backup_dir, target_dir)
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    # Smoke test packaged Blender specialist on isolated port so 11439 is undisturbed
    print(f"\n=== Smoke-Testing Native MLX {target_model_name} (port {smoke_port}) ===")
    iso_proc: Optional[subprocess.Popen] = None
    try:
        if int(smoke_port) != 11439:
            iso_proc = _start_isolated_worker(int(smoke_port))
            smoke_client = NativeMLXClient(base_url=f"http://127.0.0.1:{int(smoke_port)}")
        else:
            smoke_client = native
            if not smoke_client.ensure_running(timeout=25.0):
                raise RuntimeError("NativeMLXClient server failed to start for smoke test")
        smoke_client.warmup_model(target_model_name)
        raw = smoke_client.chat_text(
            model=target_model_name,
            messages=[{"role": "user", "content": "User Request: Build a brass hourglass on a walnut base in Blender\nWrite a complete modular Blender 5.3 Python script."}],
            system=NATIVE_BLENDER_SYSTEM_PROMPT,
            temperature=0.1,
            num_predict=1500,
            num_ctx=1600,
            repetition_penalty=1.02,
        )
    finally:
        _stop_isolated_worker(iso_proc)
    code = extract_python_code(raw)
    safety_errs = validate_blender_script_safety(code)
    print(f"Smoke script len={len(code)} safety_errs={safety_errs}")
    if safety_errs:
        raise RuntimeError(f"Smoke test failed safety check: {safety_errs}")

    elapsed = round(time.monotonic() - t0, 2)
    metrics = {
        "model_name": target_model_name,
        "model_dir": target_dir,
        "base_model": resolved_base,
        "iters": iters,
        "num_layers": num_layers,
        "grad_accumulation_steps": grad_accumulation_steps,
        "max_seq_length": max_seq_length,
        "learning_rate": learning_rate,
        "elapsed_sec": elapsed,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "final_train_loss": train_losses[-1]["loss"] if train_losses else None,
        "final_val_loss": val_losses[-1]["loss"] if val_losses else None,
        "best_val_iter": best_val_iter,
        "best_val_loss": best_val_loss,
        "smoke_code_len": len(code),
    }
    os.makedirs(os.path.dirname(METRICS_PATH), exist_ok=True)
    with open(METRICS_PATH, "w", encoding="utf-8") as mf:
        json.dump(metrics, mf, indent=2)
    print(f"\n=== Blender LoRA Training Complete in {elapsed}s (val_loss={metrics['final_val_loss']}) ===")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train dedicated Blender 5.3 Heavy 3D MLX LoRA model")
    parser.add_argument("--iters", type=int, default=260)
    parser.add_argument("--num-layers", type=int, default=8)
    parser.add_argument("--grad-accumulation-steps", type=int, default=2)
    parser.add_argument("--max-seq-length", type=int, default=1536)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fuse-only", action="store_true")
    parser.add_argument("--target-model", default=DEFAULT_BLENDER_MODEL)
    parser.add_argument("--adapter-dir", default=ADAPTER_DIR)
    parser.add_argument("--val-batches", type=int, default=8)
    parser.add_argument("--steps-per-eval", type=int, default=65)
    parser.add_argument("--save-every", type=int, default=130)
    parser.add_argument("--wait-timeout", type=float, default=2400.0)
    args = parser.parse_args()
    run_blender_lora_training(
        iters=args.iters,
        num_layers=args.num_layers,
        grad_accumulation_steps=args.grad_accumulation_steps,
        max_seq_length=args.max_seq_length,
        learning_rate=args.lr,
        resume=args.resume,
        fuse_only=args.fuse_only,
        adapter_dir=args.adapter_dir,
        target_model_name=args.target_model,
        val_batches=args.val_batches,
        steps_per_eval=args.steps_per_eval,
        save_every=args.save_every,
        wait_gpu_timeout=args.wait_timeout,
    )
