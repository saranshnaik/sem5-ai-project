#!/bin/sh
# Smoke test: the notebook is valid and every code cell compiles (after IPython magics are transformed),
# the libraries it uses import, and JupyterLab starts and answers on its API. The notebook is not executed:
# it needs a dataset that is not in the repository.
set -eu
export MSYS_NO_PATHCONV=1  # Git Bash on Windows would otherwise rewrite /home/... paths

IMG="${IMG:-nerf-notebook:local}"
NAME="${NAME:-nerf-smoke}"
PORT="${PORT:-8889}"
HERE="$(pwd -W 2>/dev/null || pwd)"
cleanup() { docker rm -f "$NAME" >/dev/null 2>&1 || true; }
trap cleanup EXIT

[ "${SKIP_BUILD:-0}" = "1" ] || docker build -t "$IMG" .

docker run --rm -i -v "$HERE:/home/app/work:ro" "$IMG" python - <<'PY' | grep -q "notebook ok" || { echo "FAIL: notebook check"; exit 1; }
import nbformat
from IPython.core.inputtransformer2 import TransformerManager
nb = nbformat.read("AIProjNew.ipynb", as_version=4)
nbformat.validate(nb)
tm = TransformerManager()
n = 0
for i, c in enumerate(nb.cells):
    if c.cell_type == "code":
        compile(tm.transform_cell(c.source), f"cell {i}", "exec")
        n += 1
import numpy, tensorflow, matplotlib, imageio, skimage, pandas, tqdm, lpips, ipywidgets
print("notebook ok:", n, "code cells compile; libraries import")
PY

cleanup
docker run -d --name "$NAME" -p "$PORT:8888" -e JUPYTER_TOKEN=smoke -v "$HERE:/home/app/work:ro" "$IMG" >/dev/null
i=0
until curl -sf "http://127.0.0.1:$PORT/api?token=smoke" >/dev/null 2>&1; do
  i=$((i + 1)); [ "$i" -le 30 ] || { echo "FAIL: JupyterLab did not start"; docker logs "$NAME" | tail -20; exit 1; }
  sleep 2
done

uid="$(docker exec "$NAME" id -u)"
[ "$uid" != "0" ] || { echo "FAIL: container runs as root"; exit 1; }
echo "PASS: smoke test (uid=$uid)"
