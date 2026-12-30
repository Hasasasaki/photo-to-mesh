#!/usr/bin/env bash
# Install Linux/CUDA dependencies in .venv. No weights are needed for import checks.
#   ./setup.sh core      Python 3.11, PyTorch, SAM 3 and the GUI
#   ./setup.sh routeC    Hunyuan single-view and multi-view shapes, rembg
#   ./setup.sh trellis2  Optional isolated single-image TRELLIS.2 engine
#   ./setup.sh texture   Optional PBR build after routeC (CUDA toolkit required)
#   ./setup.sh routeA    VGGT, Open3D and the turntable renderer
#   ./setup.sh routeB    Route A plus 2DGS (CUDA toolkit required)
#   ./setup.sh download [hunyuan-shape|hunyuan-mini-turbo|hunyuan-mv|hunyuan-mv-turbo|hunyuan-full|trellis2|trellis2-512|vggt]
#   ./setup.sh all       All original routes including texture. TRELLIS.2 is separate.
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

DEFAULT_CUDA_INDEX=https://download.pytorch.org/whl/cu128
CUDA_INDEX="${CUDA_INDEX:-$DEFAULT_CUDA_INDEX}"
PYPI_INDEX="${PYPI_INDEX:-https://pypi.org/simple}"
STAGE="${1:-core}"
H=routeC_feedforward/Hunyuan3D-2.1

VGGT_REF="${VGGT_REF:-a288dd0f14786c93483e45524328726ab7b1b4ce}"
SAM3_REF="${SAM3_REF:-8e451d5eb43c817b64ae7577fb7b9ae223db88a9}"
HUNYUAN_REF="${HUNYUAN_REF:-82920d643c0dc2f7bfd7255f45f62d386edfe60c}"
TWODGS_REF="${TWODGS_REF:-335ad612f2e783a4e57b9cbc4d1e167bd599fc98}"

log() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
fail() { printf 'error: %s\n' "$*" >&2; exit 1; }

pin_repo() {
  # Reuse a local pin offline, but never silently build an unverified fallback.
  if ! git -C "$1" rev-parse --verify --quiet "$2^{commit}" >/dev/null; then
    git -C "$1" fetch --quiet origin "$2"
  fi
  git -C "$1" checkout --quiet --detach "$2"
  git -C "$1" submodule update --init --recursive --quiet
}

require_venv() {
  [ -f .venv/bin/activate ] || fail ".venv missing — run ./setup.sh core first"
  # shellcheck disable=SC1091
  source .venv/bin/activate
  python -c 'import sys; sys.exit(sys.version_info[:2] != (3, 11))' ||
    fail "Route C needs Python 3.11. Move your existing .venv aside and rerun ./setup.sh core."
}

install_deps() {
  # Keep the exact installed CUDA wheels, even when a package depends on torch.
  local torch_version vision_version
  torch_version="$(python -c 'from importlib.metadata import version; print(version("torch"))')"
  vision_version="$(python -c 'from importlib.metadata import version; print(version("torchvision"))')"
  uv pip install --index-url "$PYPI_INDEX" "torch==$torch_version" "torchvision==$vision_version" "$@"
  uv pip check
}

setup_core() {
  if ! command -v uv >/dev/null; then
    log "installing uv"
    curl -LsSf https://astral.sh/uv/install.sh | sh
  fi
  if [ ! -d .venv ]; then
    uv venv --python 3.11 .venv
  fi
  require_venv

  log "installing PyTorch from $CUDA_INDEX"
  if [ "$CUDA_INDEX" = "$DEFAULT_CUDA_INDEX" ]; then
    uv pip install --index-url "$CUDA_INDEX" torch==2.11.0 torchvision==0.26.0
  else
    # Other CUDA wheel indexes offer different torch/torchvision pairs.
    uv pip install --index-url "$CUDA_INDEX" torch torchvision
  fi

  log "installing GUI, mesh tools and SAM 3"
  install_deps -e . "git+https://github.com/facebookresearch/sam3.git@${SAM3_REF}"
  GRADIO_ANALYTICS_ENABLED=False python - <<'PY'
import gradio
import torch
import torchvision
import trimesh
from sam3.model.sam3_image_processor import Sam3Processor
if not torch.cuda.is_available():
    print("Warning: no CUDA device available. Generation needs an NVIDIA GPU and matching driver.")
PY
  log "Core imports passed. Run ./setup.sh routeC for shape generation."
  echo "SAM 3 needs access to facebook/sam3. Use rembg auto for ungated background removal."
}

setup_routeC() {
  require_venv
  log "installing the pinned Hunyuan3D-2.1 shape engine"
  [ -d "$H" ] || git clone https://github.com/tencent-hunyuan/Hunyuan3D-2.1 "$H"
  pin_repo "$H" "$HUNYUAN_REF"
  install_deps -e '.[shape]'
  log "checking both Hunyuan model loaders and rembg before first launch"
  PYTHONPATH="routeC_feedforward:$H/hy3dshape" python - <<'PY'
from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline
from hy3dshape.models.denoisers.hunyuandit import HunYuanDiTPlain
import hy3dgen_compat
from rembg import remove
PY
  log "Route C shape imports passed. Run ./run_gui.sh to generate a mesh."
}

setup_routeA() {
  require_venv
  log "installing VGGT, Open3D and turntable dependencies"
  install_deps -e '.[reconstruction]' "git+https://github.com/facebookresearch/vggt.git@${VGGT_REF}"
  python -c 'import open3d; from vggt.models.vggt import VGGT'
}

require_toolkit() {
  # The pip CUDA runtime alone does not provide nvcc for these extensions.
  if [ -n "${CUDA_HOME:-}" ]; then
    export PATH="$CUDA_HOME/bin:$PATH"
  fi
  command -v nvcc >/dev/null || fail "This optional build needs nvcc. Set CUDA_HOME to a matching CUDA toolkit."
  if [ -z "${TORCH_CUDA_ARCH_LIST:-}" ]; then
    local arch
    arch="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 || true)"
    if [ -n "$arch" ]; then
      export TORCH_CUDA_ARCH_LIST="$arch"
    fi
  fi
}

setup_routeB() {
  require_toolkit
  setup_routeA
  local engine=routeB_2dgs/2d-gaussian-splatting
  [ -d "$engine" ] || git clone https://github.com/hbb1/2d-gaussian-splatting "$engine"
  pin_repo "$engine" "$TWODGS_REF"

  log "building 2DGS CUDA extensions"
  install_deps wheel ninja plyfile mediapy lpips
  install_deps --no-build-isolation "$engine/submodules/diff-surfel-rasterization" "$engine/submodules/simple-knn"
}

setup_texture() {
  require_venv
  [ -d "$H/hy3dpaint" ] || fail "Run ./setup.sh routeC first."
  require_toolkit
  log "installing experimental texture dependencies"
  # BasicSR's build needs the active environment's torch and setuptools.
  install_deps wheel
  install_deps --no-build-isolation-package basicsr -e '.[shape,texture]'
  install_deps --no-build-isolation -e "$H/hy3dpaint/custom_rasterizer"
  ( cd "$H/hy3dpaint/DifferentiableRenderer" && bash compile_mesh_painter.sh )
  PYTHONPATH="$H/hy3dpaint" python - <<'PY'
import torch
import custom_rasterizer_kernel
from DifferentiableRenderer.mesh_inpaint_processor import meshVerticeInpaint
from utils.torchvision_fix import apply_fix
apply_fix()
from textureGenPipeline import Hunyuan3DPaintPipeline
from realesrgan import RealESRGANer
PY

  local ckpt="$H/hy3dpaint/ckpt/RealESRGAN_x4plus.pth"
  mkdir -p "$(dirname "$ckpt")"
  if [ ! -s "$ckpt" ]; then
    curl -fL --retry 2 -o "$ckpt.part" \
      https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth
    mv "$ckpt.part" "$ckpt"
  fi
}

setup_download() {
  require_venv
  case "${1:-hunyuan-shape}" in
    trellis2|trellis2-512) python src/shape_models.py --download "$1" ;;
    hunyuan-shape) python src/shape_models.py --download single ;;
    hunyuan-mv|hunyuan-mini-turbo|hunyuan-mv-turbo)
      python src/shape_models.py --download "${1#hunyuan-}" ;;
    hunyuan-full)
      # Shape and paint use different caches. Match both runtime loaders.
      python src/shape_models.py --download single
      python -c 'from huggingface_hub import snapshot_download; print(snapshot_download("tencent/Hunyuan3D-2.1", allow_patterns=["hunyuan3d-paintpbr-v2-1/*"]))' ;;
    vggt)
      python -c 'from huggingface_hub import snapshot_download; print(snapshot_download("facebook/VGGT-1B"))' ;;
    *) fail "unknown download. Choose hunyuan-shape, hunyuan-mini-turbo, hunyuan-mv, hunyuan-mv-turbo, hunyuan-full, trellis2, trellis2-512 or vggt" ;;
  esac
}

case "$STAGE" in
  core)     setup_core ;;
  routeA)   setup_routeA ;;
  routeB)   setup_routeB ;;
  routeC)   setup_routeC ;;
  trellis2) exec bash scripts/setup_trellis2.sh ;;
  texture)  setup_texture ;;
  download) setup_download "${2:-hunyuan-shape}" ;;
  all)      setup_core; setup_routeC; setup_routeB; setup_texture ;;
  *) fail "usage: ./setup.sh [core|routeA|routeB|routeC|texture|trellis2|download|all]" ;;
esac
log "DONE: '$STAGE'. Activate with: source .venv/bin/activate"
