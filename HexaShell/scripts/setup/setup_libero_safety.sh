#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source_root=$(cd "${LIBERO_SAFETY_ROOT:-$root/../LIBERO-Safety}" && pwd)
data="$root/.bench-data/libero-safety"
venv="$root/.venvs/bench-libero-safety"
policy="$root/.venv"
package="$source_root/libero/libero"
assets="$package/assets"

if ! command -v uv >/dev/null; then
    echo "Install uv (https://docs.astral.sh/uv/getting-started/installation/) and add it to PATH." >&2
    exit 1
fi

if [[ -n "${LIBERO_SAFETY_ASSETS:-}" ]]; then
    asset_source=$(cd "$LIBERO_SAFETY_ASSETS" && pwd -P)
    if [[ ! -d "$asset_source/scenes" ]]; then
        echo "LIBERO_SAFETY_ASSETS must point to the extracted assets directory." >&2
        exit 1
    fi
    mkdir -p "$assets"
    for entry in "$asset_source"/*; do
        target="$assets/${entry##*/}"
        [[ -e "$target" || -L "$target" ]] || ln -s "$entry" "$target"
    done
fi
[[ -x "$policy/bin/python" ]] || uv venv --python 3.11 "$policy"
uv pip install --python "$policy/bin/python" -r "$root/requirements.txt"
[[ -x "$venv/bin/python" ]] || uv venv --python 3.10 "$venv"
uv pip install --python "$venv/bin/python" 'torch==2.7.1+cpu' --index https://download.pytorch.org/whl/cpu
uv pip install --python "$venv/bin/python" 'numpy==1.26.4' 'mujoco==3.3.7' 'opencv-python<4.12' \
    bddl==1.0.1 future==0.18.2 cloudpickle==2.1.0 gym==0.25.2 \
    scipy h5py PyYAML wand scikit-image matplotlib easydict usd-core termcolor \
    -e "$source_root" -e "$source_root/third_party/robosuite-1.4"

macros_dir="$source_root/third_party/robosuite-1.4/robosuite"
if [[ ! -e "$macros_dir/macros_private.py" && ! -L "$macros_dir/macros_private.py" ]]; then
    cp "$macros_dir/macros.py" "$macros_dir/macros_private.py"
fi

mkdir -p "$data/config"
"$venv/bin/python" - "$package" "$data/config/config.yaml" <<'PY'
from pathlib import Path
import sys
import sysconfig
import yaml

package, output = map(Path, sys.argv[1:])
# The upstream setup.py does not discover its top-level namespace package.
site = Path(sysconfig.get_path("purelib"))
(site / "libero_safety_checkout.pth").write_text(f"{package.parent.parent}\n")
paths = {
    "benchmark_root": package,
    "assets": package / "assets",
    "bddl_files": package / "bddl_files",
    "init_states": package / "init_files",
    "datasets": package.parent / "datasets",
}
output.write_text(yaml.safe_dump({key: str(path) for key, path in paths.items()}))
PY
printf 'export LIBERO_CONFIG_PATH="%s"\nexport MUJOCO_GL=egl\n' "$data/config" > "$data/env.sh"
egl_vendor_json=${EGL_VENDOR_JSON:-/usr/share/glvnd/egl_vendor.d/10_nvidia.json}
if [[ -r "$egl_vendor_json" ]]; then
    printf 'export __EGL_VENDOR_LIBRARY_FILENAMES="%s"\n' "$egl_vendor_json" >> "$data/env.sh"
fi
printf 'export HEXASHELL_PYTHON="%s"\nexport HEXASHELL_LIBERO_SAFETY_PYTHON="%s"\nexport HEXASHELL_LIBERO_SAFETY_ENV="%s"\n' \
    "$policy/bin/python" "$venv/bin/python" "$data/env.sh" > "$data/runner.sh"
if [[ ! -d "$assets/scenes" ]]; then
    echo "Extract the official LIBERO-Safety assets.zip into $package or rerun with LIBERO_SAFETY_ASSETS." >&2
    exit 1
fi
printf 'source "%s"\n' "$data/runner.sh"
