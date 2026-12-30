#!/usr/bin/env bash
# Optional shape worker. Keep TRELLIS.2's PyTorch, Transformers and compiled
# extensions outside the main GUI's environment, even if it is activated.
set -euo pipefail
cd "$(dirname "$0")/.."

fail() { printf 'TRELLIS.2: %s\n' "$*" >&2; exit 1; }
[ "$(uname -s)" = Linux ] && [ "$(uname -m)" = x86_64 ] || fail "requires Linux x86_64 and NVIDIA CUDA"
if [ -n "${CUDA_HOME:-}" ]; then
  [ -x "$CUDA_HOME/bin/nvcc" ] || fail "CUDA_HOME does not contain bin/nvcc"
  export PATH="$CUDA_HOME/bin:$PATH"
fi
for cmd in git uv nvcc c++; do
  command -v "$cmd" >/dev/null || fail "missing $cmd. Install uv and a CUDA toolkit with a compatible C++ compiler."
done

# Use matching binary xFormers wheels for both dense and sparse attention.
cuda="$(nvcc --version | sed -nE 's/.*release ([0-9]+\.[0-9]+).*/\1/p')"
case "$cuda" in
  12.4) torch=2.6.0; vision=0.21.0; xformers=0.0.29.post3 ;;
  12.6|12.8) torch=2.8.0; vision=0.23.0; xformers=0.0.32.post2 ;;
  *) fail "use CUDA_HOME to select CUDA toolkit 12.4, 12.6 or 12.8 (12.8 for Blackwell)" ;;
esac

env_dir="$PWD/.venv-trellis2"
python="$env_dir/bin/python"
engine=routeC_feedforward/TRELLIS.2
[ ! -L "$env_dir" ] || fail "refusing a symlink at $env_dir"
if [ ! -d "$env_dir" ]; then
  uv venv --python 3.11 "$env_dir"
fi
unset PYTHONPATH PYTHONHOME
export VIRTUAL_ENV="$env_dir" PATH="$env_dir/bin:$PATH"
"$python" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 11))' ||
  fail "expected Python 3.11 in $env_dir. Move the old worker environment aside and rerun setup."

install_worker() { uv pip install --python "$python" "$@"; }
install_worker --index-url "https://download.pytorch.org/whl/cu${cuda/./}" \
  "torch==$torch" "torchvision==$vision" "xformers==$xformers"
"$python" - <<'PY'
import torch
from xformers.ops import memory_efficient_attention
if not torch.cuda.is_available():
    raise SystemExit("TRELLIS.2 needs a visible NVIDIA GPU and a working CUDA driver.")
# A usable xFormers kernel matters more than a successful Python import.
q = torch.zeros((1, 16, 1, 64), device="cuda", dtype=torch.float16)
memory_efficient_attention(q, q, q)
torch.cuda.synchronize()
PY
install_worker setuptools==78.1.0 wheel ninja packaging numpy==1.26.4 'pillow>=10,<12' \
  transformers==4.57.3 huggingface-hub==0.36.2 safetensors opencv-python-headless==4.10.0.84 \
  trimesh==4.4.7 scipy==1.14.1 plyfile==1.1.3 tqdm easydict zstandard

checkout() {
  local project="$1" rev="$2" dest="$3"
  if [ ! -d "$dest" ]; then
    git init --quiet "$dest"
    git -C "$dest" remote add origin "https://github.com/$project.git"
  fi
  [ -d "$dest/.git" ] || fail "expected a Git checkout at $dest"
  if ! git -C "$dest" rev-parse --verify --quiet "$rev^{commit}" >/dev/null; then
    git -C "$dest" fetch --depth=1 origin "$rev"
  fi
  git -C "$dest" checkout --quiet --detach "$rev"
  git -C "$dest" submodule update --init --recursive
}

checkout microsoft/TRELLIS.2 75fbf0183001ed9876c8dbb35de6b68552ee08bd "$engine"
# The shape decoder imports o_voxel, whose __init__ eagerly imports
# nvdiffrast via postprocess. No environment-map renderer or BiRefNet needed.
build="$env_dir/sources"
checkout NVlabs/nvdiffrast 253ac4fcea7de5f396371124af597e6cc957bfae "$build/nvdiffrast"
checkout JeffreyXiang/CuMesh 12289e1062f0603f2f0d0771b02e1395d247f26f "$build/CuMesh"
checkout JeffreyXiang/FlexGEMM 6dd94a859c26ee8246888502eada3dd8ad85532e "$build/FlexGEMM"

# Build sequentially against this torch. o_voxel declares unpinned CuMesh
# and FlexGEMM Git dependencies, so use the local checkouts explicitly.
export MAX_JOBS="${MAX_JOBS:-2}"
for src in "$build/nvdiffrast" "$build/CuMesh" "$build/FlexGEMM" "$engine/o-voxel"; do
  install_worker --no-build-isolation --no-deps "$src"
done
uv pip check --python "$python"
export ATTN_BACKEND=xformers SPARSE_ATTN_BACKEND=xformers SPARSE_CONV_BACKEND=flex_gemm
PYTHONPATH="$engine" "$python" - <<'PY'
import torch
from flex_gemm.ops.spconv import sparse_submanifold_conv3d
from o_voxel.convert import flexible_dual_grid_to_mesh
from trellis2.models.sc_vaes.fdg_vae import FlexiDualGridVaeDecoder
from trellis2.modules.image_feature_extractor import DinoV3FeatureExtractor
from trellis2.pipelines import Trellis2ImageTo3DPipeline
PY
echo "TRELLIS.2 CUDA and import checks passed. Model weights download on first use."
