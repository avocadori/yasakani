# Source this file (bash) before running YASAKANI Qwen4-35B-A3B on an AMD Radeon AI PRO R9700 (RDNA 4, gfx1201):
#   . tools/hip/r9700_env.sh /path/to/this/checkout /path/to/model/folder
# It points YASAKANI at the HIP build of the Qwen4 engine, the Python package of this checkout and the model folder,
# and lets the GPU planner read the card's VRAM through tools/hip/nvidia-smi-shim.
_root=$(cd "${1:-.}" && pwd)
export YASAKANI_QWEN4_DLL=$_root/build/bin/libyskn_qwen4.so
export PYTHONPATH=$_root/python${PYTHONPATH:+:$PYTHONPATH}
export YASAKANI_NVIDIA_SMI=$_root/tools/hip/nvidia-smi-shim
[ -n "${2:-}" ] && export YASAKANI_MODEL_DIR=$(cd "$2" && pwd)
export HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0}
# 0.7.1's --draft auto turns DFlash2 off after the first turn on the R9700 although it is faster; keep it on.
export YASAKANI_DRAFT=${YASAKANI_DRAFT:-on}
unset _root
