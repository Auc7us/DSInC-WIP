#!/usr/bin/env bash
set -euo pipefail

DSINC_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HB_ENV=${HB_ENV:-hb}
EGL_VENDOR_JSON=${EGL_VENDOR_JSON:-/usr/share/glvnd/egl_vendor.d/10_nvidia.json}
NVIDIA_GLX_LIBRARY=${NVIDIA_GLX_LIBRARY:-/lib/x86_64-linux-gnu/libGLX_nvidia.so.0}
GLDISPATCH_LIBRARY=${GLDISPATCH_LIBRARY:-/lib/x86_64-linux-gnu/libGLdispatch.so.0}
CONDA_BIN=${CONDA_BIN:-}

for required_path in "${EGL_VENDOR_JSON}" "${NVIDIA_GLX_LIBRARY}" "${GLDISPATCH_LIBRARY}"; do
    if [ ! -e "${required_path}" ]; then
        echo "Required NVIDIA headless-rendering file is missing: ${required_path}" >&2
        exit 1
    fi
done

if [ -z "${CONDA_BIN}" ]; then
    if command -v conda >/dev/null 2>&1; then
        CONDA_BIN="$(command -v conda)"
    elif [ -x /home/chrono-user/miniconda3/bin/conda ]; then
        CONDA_BIN=/home/chrono-user/miniconda3/bin/conda
    else
        echo "Could not find conda; set CONDA_BIN to its executable path." >&2
        exit 1
    fi
fi

CONDA_BASE="$("${CONDA_BIN}" info --base)"
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "${HB_ENV}"

# Habitat-Sim renders RGB/depth/semantic observations through EGL.  A visible
# X display and the policy's visualization overlays are not required.
unset DISPLAY
export __EGL_VENDOR_LIBRARY_FILENAMES="${EGL_VENDOR_JSON}"
headless_preload="${NVIDIA_GLX_LIBRARY}:${GLDISPATCH_LIBRARY}"
export LD_PRELOAD="${headless_preload}${LD_PRELOAD:+:${LD_PRELOAD}}"
export PYTHONPATH="${DSINC_ROOT}/multi-robot-setting:${DSINC_ROOT}/third_party/vlfm${PYTHONPATH:+:${PYTHONPATH}}"

cd "${DSINC_ROOT}"
exec python eval.py "$@"
