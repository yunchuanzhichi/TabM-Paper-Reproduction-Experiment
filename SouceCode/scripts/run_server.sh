#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
bootstrap_python="${TABM_PYTHON:-python3}"
device="${TABM_DEVICE:-auto}"
venv="${TABM_VENV:-.venv}"

if [[ ! -x "$venv/bin/python" ]]; then
    "$bootstrap_python" -m venv --system-site-packages "$venv"
fi
python_command="$venv/bin/python"
export PYTHONUNBUFFERED=1

"$python_command" -m pip install -r requirements.txt
"$python_command" -c 'import importlib.metadata as m, torch; print("PyTorch", torch.__version__, "TabM", m.version("tabm"), "CUDA", torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "Using CPU for neural models")'
"$python_command" scripts/download_data.py
"$python_command" scripts/run_all.py --profile smoke --device "$device" --k 1 4
"$python_command" scripts/run_all.py --profile main --device "$device" --include-extras
"$python_command" scripts/summarize.py
"$python_command" scripts/plot_results.py
