#!/bin/sh
# Setup autonome du module latent — Alpine / Arch / Debian, 100% local.
# Usage:  sh latent/setup.sh
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE"

echo "=== 1/3 Python ==="
PY=python3
command -v $PY >/dev/null || { echo "installez python3 puis relancez"; exit 1; }

echo "=== 2/3 environnement ==="
if [ ! -d .venv ]; then
  $PY -m venv .venv 2>/dev/null || {
    echo "python3-venv manquant (Alpine: apk add py3-pip py3-virtualenv)"
    exit 1
  }
fi
. .venv/bin/activate

echo "=== 3/3 dependances (torch CPU ~200 Mo, une seule fois) ==="
python -m pip install --quiet --upgrade pip
python -c "import torch" 2>/dev/null || \
  python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -c "import transformers, numpy" 2>/dev/null || \
  python -m pip install --quiet "transformers" "numpy" "safetensors"

python - <<'EOF'
import torch, transformers, numpy
print(f"OK  torch={torch.__version__}  transformers={transformers.__version__}")
EOF
echo
echo "Pret. Prochaine commande (autonome, reprise sur interruption) :"
echo "  sh latent/night.sh"
