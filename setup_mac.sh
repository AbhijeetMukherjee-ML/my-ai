#!/bin/bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
APP_SUPPORT_MYAI="$HOME/Library/Application Support/MYAI"
VENV_DIR="$APP_SUPPORT_MYAI/venv"
TRAIN_VENV_DIR="$APP_SUPPORT_MYAI/train_venv"
DATA_DIR="$APP_SUPPORT_MYAI/training/data"
DATA_24H_DIR="$APP_SUPPORT_MYAI/training/data_full_24h"
BASE_MODEL="mlx-community/Qwen3-4B-Instruct-2507-4bit"

echo "=== MY AI — Apple Silicon macOS Setup ==="

# 1. Pick Python 3.11+
if command -v python3.11 >/dev/null 2>&1; then
    PY_BIN="$(command -v python3.11)"
else
    PY_BIN="$(command -v python3)"
fi
echo "Using Python: $PY_BIN"

mkdir -p "$APP_SUPPORT_MYAI" "$DATA_DIR" "$DATA_24H_DIR"

# 2. App runtime venv + .venv symlink
if [ ! -d "$VENV_DIR" ]; then
    echo "1) Creating runtime venv at $VENV_DIR..."
    "$PY_BIN" -m venv "$VENV_DIR"
fi
ln -sfn "$VENV_DIR" "$DIR/.venv"
"$VENV_DIR/bin/python" -m pip install --upgrade pip
"$VENV_DIR/bin/python" -m pip install "pypdf>=7.1.1" "python-docx>=1.2.0" "python-pptx>=1.0.2" "rich>=15.0.0" "pillow>=11.0.0" "xlsxwriter>=3.2.0"

# 3. Apple Silicon MLX training/inference venv
if [ ! -d "$TRAIN_VENV_DIR" ]; then
    echo "2) Creating MLX train_venv at $TRAIN_VENV_DIR..."
    "$PY_BIN" -m venv "$TRAIN_VENV_DIR"
fi
"$TRAIN_VENV_DIR/bin/python" -m pip install --upgrade pip
"$TRAIN_VENV_DIR/bin/python" -m pip install mlx mlx-lm transformers huggingface_hub hf-xet sentencepiece protobuf numpy

# 4. Restore curated training seeds without overwriting existing local files
echo "3) Restoring curated training seeds..."
for f in curated_round2_extras.jsonl selfplay_verified.jsonl; do
    if [ -f "$DIR/training_seeds/$f" ] && [ ! -f "$DATA_DIR/$f" ]; then
        cp "$DIR/training_seeds/$f" "$DATA_DIR/$f"
    fi
done
if [ -f "$DIR/training_seeds/selfplay_24h.jsonl" ] && [ ! -f "$DATA_24H_DIR/selfplay_24h.jsonl" ]; then
    cp "$DIR/training_seeds/selfplay_24h.jsonl" "$DATA_24H_DIR/selfplay_24h.jsonl"
fi

# 5. Download Qwen3-4B-Instruct-2507-4bit locally for 100% offline use
echo "4) Downloading $BASE_MODEL into local Hugging Face cache..."
"$TRAIN_VENV_DIR/bin/python" -c "from huggingface_hub import snapshot_download; print('Cached:', snapshot_download('$BASE_MODEL'))"

# 6. Rebuild datasets
echo "5) Building datasets..."
"$DIR/.venv/bin/python" "$DIR/build_lora_dataset.py"
"$DIR/.venv/bin/python" "$DIR/build_blender_lora_dataset.py"
"$DIR/.venv/bin/python" "$DIR/build_full_24h_dataset.py"

# 7. Build native MY AI.app + helpers
echo "6) Building MY AI.app..."
"$DIR/build_app.sh"

echo ""
echo "=== Setup Complete ==="
echo "To run 16 GB RAM LoRA training on Qwen3-4B-Instruct-2507-4bit:"
echo "  caffeinate -i .venv/bin/python -u train_lora.py --base-model $BASE_MODEL --data-dir \"$DATA_24H_DIR\" --target-model myai-v2-native --iters 420 --num-layers 12 --max-seq-length 1280 --grad-accumulation-steps 2 --lr 2e-5 --steps-per-eval 60 --save-every 60"
echo "To evaluate:"
echo "  .venv/bin/python -u train_and_eval.py --model myai-v2-native --no-save-status"
