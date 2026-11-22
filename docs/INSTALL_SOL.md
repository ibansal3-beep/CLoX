# CLoX: verified Sol environment, not a fresh install guarantee

Validated on 2026-11-21, Sol A100-SXM4-80GB GPU allocation with:

- Python **3.7.12**, PyTorch **1.11.0.post202** (CUDA build **11.2**)
- torchvision **0.12.0a0+76b4a42**, NumPy **1.21.6**
- timm **0.6.13** from `$CLOX_BASE/foundationx_timm` (not global timm 0.1.20)
- DINO `MultiScaleDeformableAttention.cpython-37m-x86_64-linux-gnu.so` from `$CLOX_BASE/msda_py37_build`
- CUDA/PyTorch libraries from `/packages/envs/alphapose-cuda-11.3`

The Sol 3.7 environment is a venv with shared package dependencies. The binary DINO extension is compiled separately and is **not** distributed in this repository. Recreating this environment on other systems requires compatible dependencies/toolchains and compilation following Foundation X+/DINO instructions. A `pip freeze` from Sol was generated separately but has not been audited for publication; do not assume the upstream requirements files exactly recreate this state.

## Existing Sol environment

```bash
export CLOX_BASE=/scratch/ibansal3/CSE494/practice2
source scripts/clox_env.sh
"$CLOX_PYTHON" -c 'import torch,timm,MultiScaleDeformableAttention; print(torch.__version__,timm.__version__,torch.cuda.is_available())'
"$CLOX_PYTHON" scripts/audit_inputs.py --base "$CLOX_BASE"
```

Use `salloc`/`sbatch` before checking `torch.cuda.is_available()`; it is false on the login node. `LD_LIBRARY_PATH` matters for loading `libc10.so` and the DINO extension.

## Tests performed on Sol

- CUDA matrix multiplication: **PASS**
- DINO attention CUDA forward matched PyTorch reference: **PASS**
- DINO backward gradients (value/locations/weights) with contiguous `grad_output`: **PASS**
- Following a Python wrapper patch `grad_output = grad_output.contiguous()`, the previously failing `output.sum().backward()` regression: **PASS**
- Foundation X+ basic imports; both training entry points `--help`: **PASS**
- Python syntax: 109 files checked, 0 errors after patch; previous discovery found 129 files before excluding build directories

These are synthetic and import tests, **not** successful CANDID-PTX model inference/reproduction. The revised wrapper is bundled here and was tested separately on Sol.
