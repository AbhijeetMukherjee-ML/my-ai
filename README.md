# MY AI

**MY AI** is a private, **100% offline** local AI assistant for document Q&A/editing (`.docx`, `.pptx`, `.pdf`, `.xlsx`, `.csv`), local automation, RAG, and Blender 3D scripting—supporting both **Windows (Python + Ollama)** and **macOS Apple Silicon (SwiftUI `MY AI.app` + Native MLX)**.

---

## Windows (16 GB RAM Laptop) Quick Start

1. **Clone the repository:**
   ```powershell
   git clone <YOUR_REPO_URL>
   cd my-ai
   ```

2. **Install [Ollama for Windows](https://ollama.com/download/windows)** and run the setup script in PowerShell:
   ```powershell
   .\setup_windows.ps1
   ```
   This creates `.venv`, installs cross-platform dependencies (`pypdf`, `python-docx`, `python-pptx`, `rich`, `pillow`, `xlsxwriter`), stages curated training seeds into `training_data/`, and prompts to pull `qwen3:4b` + `nomic-embed-text`.

3. **Recommended offline Ollama models for 16 GB RAM:**
   ```powershell
   ollama pull qwen3:4b            # Fast, low-hallucination (~2.5 GB RAM)
   ollama pull qwen3:8b            # Higher accuracy on 16 GB RAM (~5.2 GB RAM)
   ollama pull nomic-embed-text    # Local embeddings for RAG
   ```

4. **Run the offline CLI:**
   ```powershell
   .\.venv\Scripts\python.exe cli.py --model qwen3:4b
   ```

---

## Windows vs. macOS Compatibility

| Capability | Windows (16 GB RAM) | macOS (Apple Silicon) |
|---|---|---|
| Document Q&A & editing (`.docx`, `.pptx`, `.pdf`, `.xlsx`, `.csv`) | Supported (`cli.py`, `document_editor.py`, `rag_engine.py`) | Supported (`MY AI.app` & `cli.py`) |
| Local LLM inference & embeddings | Supported via **Ollama** (`qwen3:4b` / `qwen3:8b` + `nomic-embed-text`) | Supported via **Native MLX** (`myai_mlx_worker.py`) or Ollama |
| Training dataset builders & curated seeds (`training_seeds/`) | Supported (`training_data/*.jsonl`) | Supported (`build_lora_dataset.py`, `build_full_24h_dataset.py`) |
| LoRA fine-tuning | Use **PyTorch + PEFT / Unsloth** (NVIDIA CUDA) on `training_seeds/` & import GGUF to Ollama | Supported natively via **Apple MLX** (`train_lora.py`, `train_blender_lora.py`) |
| Native Desktop UI (`native/DocAIApp.swift`) & Accessibility/AppleScript | macOS-only | Supported (`./build_app.sh` → `/Applications/MY AI.app`) |
| Live Blender 5.3 UNIX-socket bridge (`blender_bridge.py`) | macOS/POSIX UNIX socket (`/tmp/docai_blender.sock`) | Supported (`integrations/docai_blender_bridge.py`) |

---

## macOS (Apple Silicon) Quick Start

```bash
# 1. Install venvs, restore training seeds, cache Qwen3-4B-Instruct-2507-4bit, rebuild datasets, & build MY AI.app
chmod +x setup_mac.sh build_app.sh run.sh
./setup_mac.sh

# 2. Launch MY AI.app
./run.sh
```

To run LoRA training on a **16 GB Apple Silicon Mac** (`Qwen3-4B-Instruct-2507-4bit`):

```bash
caffeinate -i .venv/bin/python -u train_lora.py \
  --base-model mlx-community/Qwen3-4B-Instruct-2507-4bit \
  --data-dir "$HOME/Library/Application Support/MYAI/training/data_full_24h" \
  --target-model myai-v2-native \
  --iters 420 --num-layers 12 --max-seq-length 1280 \
  --grad-accumulation-steps 2 --lr 2e-5 --steps-per-eval 60 --save-every 60
```
