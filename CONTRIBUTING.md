# Contributing

[GPU compatibility reports](https://github.com/Hasasasaki/photo-to-mesh/issues/new?template=gpu_report.yml)
are particularly helpful. Include the model, card, VRAM, driver, PyTorch version
and whether you used the memory-saving option.

## CPU checks

From the repository root, use a separate environment to avoid changing CUDA wheels.
CI runs the tests on Python 3.11 and 3.12. The Gradio integration test starts a
loopback server, uploads a transparent fixture to two clients and reads back the
downloads. It substitutes known geometry for inference.

```bash
uv venv --python 3.11 .venv-test
uv pip install --python .venv-test/bin/python -r tests/requirements.txt ruff==0.17.8
.venv-test/bin/ruff check .
.venv-test/bin/python -m pytest tests/ -q
shellcheck setup.sh scripts/setup_trellis2.sh run_gui.sh run_pipeline.sh routeB_2dgs/run_2dgs.sh
```

## GPU checks

On Linux with a CUDA device, run `./setup.sh core` and `./setup.sh routeC`.
Use local photos of the same object. Each invocation downloads the selected
weights on first use, generates one mesh, resizes it to 25 cm and checks the
geometry and units in temporary GLB, STL and OBJ files.

```bash
source .venv/bin/activate
python scripts/check_gpu.py --model single --front front.jpg
python scripts/check_gpu.py --model mini-turbo --front front.jpg --low-memory
python scripts/check_gpu.py --model mv --front front.jpg --right right.jpg
python scripts/check_gpu.py --model mv-turbo --front front.jpg --right right.jpg
```

For the optional [TRELLIS.2 setup](README.md#trellis2-single-image-experimental),
use the same cutout and seed for both presets. Peak PyTorch allocation is
reported by the isolated process. Check the mesh from both sides in a slicer.

```bash
python scripts/check_gpu.py --model trellis2-512 --front cutout.png --background none
python scripts/check_gpu.py --model trellis2 --front cutout.png --background none
```

Use `--background none` with a prepared cutout. For prompt masking, use
`--background "SAM 3 prompt" --prompt "the mug"` and check for fallback warnings.
Timing includes downloads and model loading. Inspect the shape in the GUI to
judge resemblance and check printability in a slicer.

## Guidelines

- Match the existing style and use the Ruff settings in `pyproject.toml`.
- Keep PRs focused. For GPU changes, report what hardware you tested on and
  identify any untested paths.
- For new features or reconstruction routes, open an issue first so we can
  agree on scope.
