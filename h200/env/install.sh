#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 2 ]]; then
  echo "usage: bash h200/env/install.sh /path/to/wheelhouse /path/to/new-venv" >&2; exit 2
fi
wheels=$(cd "$1" && pwd)
root=$(cd "$(dirname "$0")" && pwd)
python_bin=${PYTHON:-python3.11}
"$python_bin" -c 'import platform,sys; assert sys.platform=="linux" and platform.machine()=="x86_64" and sys.version_info[:2]==(3,11), "Expected Linux x86_64, Python 3.11"'
(cd "$wheels" && sha256sum --check --quiet SHA256SUMS)
"$python_bin" -m venv "$2"
"$2/bin/python" -m pip --disable-pip-version-check install --no-index --find-links "$wheels" -r "$root/requirements-linux-x86_64-py311.txt"
"$2/bin/python" -m pip check
"$2/bin/python" -c 'import torch; print("torch",torch.__version__,"CUDA wheel",torch.version.cuda,"available GPUs",torch.cuda.device_count())'
