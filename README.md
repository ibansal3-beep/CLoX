# CLoX: Joint Classification and Localization for Pneumothorax Detection

**Research code organization and evaluation resources for** *CLoX: Investigating Joint Classification and Localization for Pneumothorax Detection in Chest X-rays.*

Authors: Ishita Bansal, Shafaq Siddiqui, Carlos Mauro · Arizona State University.

> **Status:** Real source files transferred from the ASU Sol working directory on 21 November 2026. This repository has been organized without retraining models. Strict study-disjoint localization evaluation and bootstrap were **reproduced on ASU Sol from existing prediction exports** on 21 November 2026; fresh inference from checkpoint was not conducted. Source code includes configurable CANDID-PTX paths; some historical upstream paths and original Slurm scripts remain machine-specific.

## Research question

CLoX compares standalone classification and localization against joint classification–localization on CANDID-PTX using the **existing** Foundation X+ architecture. It does **not** claim a new backbone or the first joint classification–localization method.

## Key reported results

| Test | Teacher standalone | Teacher joint | Difference |
|---|---:|---:|---:|
| Classification ROC AUC, original test (3,910 images) | 96.59% (E13) | 96.26% (E30) | −0.33 pp |
| Localization AP@IoU 0.50, original test | 36.40% (E10) | 41.25% (E30) | +4.85 pp |
| Localization AP@IoU 0.50, train+validation-study-disjoint (3,606 images) | 32.94% (E10) | 37.26% (E30) | +4.32 pp |

Paired study-clustered bootstrap, 1,000 repetitions, on the strict study-disjoint subset: **95% CI [1.11, 7.97] percentage points**. The compared checkpoints have **unequal training epochs**, so these data do **not** establish a causal effect of joint learning. Study disjointness does not establish patient disjointness.

## Repository layout

```text
Foundation_X/Foundation_X+/      Upstream-derived Foundation X+ code with CLoX modifications
CANDIDPTX_Study_Disjoint/        Original study-aware AP and bootstrap analysis scripts
CANDIDPTX_Full_Export/          Original COCO metric verification and bootstrap scripts
CANDIDPTX_BBox_Comparison/      Original evaluation/plot scripts (no patient images)
run_CANDIDPTX_JOINT_*.sbatch    Original Sol training and resume scripts
paper/CLoX_report.pdf           Manuscript
results/reported_metrics.csv     Manuscript-reported results only
docs/                            Code map, setup, reproducibility cautions
```

**Original relative layout is preserved intentionally:** some scripts assume the ASU Sol directory `/scratch/ibansal3/CSE494/practice2` and relative `Foundation_X/Foundation_X+` paths. Moving these scripts into arbitrary folders can break their imports.

## Original training entry points

- Joint CANDID-PTX: `Foundation_X/Foundation_X+/main_CANDIDPTX_JOINT.py`
- Main Foundation X+ pretraining/classification: `Foundation_X/Foundation_X+/main_Consolidated.py`
- Localization and COCO evaluation: `Foundation_X/Foundation_X+/engine.py`, `datasets/coco_eval.py` and DINO modules.
- Original Sol batch jobs: `run_CANDIDPTX_JOINT_30epochs.sbatch`, `run_CANDIDPTX_JOINT_resume_E12.sbatch`, `run_CANDIDPTX_JOINT_resume_E22.sbatch`.

The `.sbatch` files are historical **recorded commands**. They point to cluster-specific dataset and checkpoint paths, a class account and an environment; **do not run them unchanged**.

## Sol-verified runtime and portability package (2026-11-21)

The current package adds [CANDID-PTX preparation](docs/CANDID_PTX_PREPARATION.md), [portable checkpoint evaluation](scripts/evaluate_checkpoint_portable.sh), [split validation](scripts/validate_candid_splits.py), and [Sol installation notes](docs/INSTALL_SOL.md), [historical and configurable joint training commands](docs/TRAINING_COMMANDS.md), [dataset/evaluation inputs](docs/DATA_EVALUATION.md), and a [path-portability status report](docs/PORTABILITY_STATUS.md). A synthetic A100 test validated DINO forward and backward after adding a contiguous-gradient guard in the wrapper. Strict study-disjoint mAP and bootstrap were rerun successfully from saved prediction exports. Actual CANDID-PTX checkpoint inference has **not** been repeated.

For recovered historical CANDID-PTX localization evaluation, export provenance, and unresolved student/teacher weight-selection differences, see [Historical experiment commands](docs/HISTORICAL_EXPERIMENT_COMMANDS.md).

## Reproduced analysis and publication readiness

See [Verified reproduction](docs/VERIFIED_REPRODUCTION.md), [checkpoint inventory](docs/CHECKPOINT_MANIFEST.md), [release checklist](docs/RELEASE_CHECKLIST.md) and [`NOTICE`](NOTICE) for provenance and publication constraints. For evaluation on a compute node, use `scripts/run_strict_evaluation.sh` with an authorized Sol environment and prediction exports.

## Code verification status

The legacy `load_weights.py` utility was corrected for source-level errors (indentation, undefined identifiers, head construction). See [`docs/CODE_VERIFICATION.md`](docs/CODE_VERIFICATION.md). A dependency-free check can be run using `python scripts/verify_python_syntax.py`. These checks do not validate a training run or prove compatibility with a particular `timm` release.

## Reproducing the analysis

1. Consult the upstream [Foundation X repository](https://github.com/jlianglab/Foundation_X) and `Foundation_X/Foundation_X+/README.md`. Read `LICENSE` before using or redistributing code.
2. Prepare a compatible environment using upstream requirements; `requirements_pip.txt` and `requirements_conda.txt` are environment snapshots, not a tested install specification on current platforms. DINO custom CUDA extensions require compilation.
3. Obtain CANDID-PTX with appropriate authorization and prepare the configured splits/annotations. No imaging data, predictions or model weights are distributed here.
4. Set `CLOX_CANDID_ROOT`, `CLOX_SPLITS_DIR`, `CLOX_CANDID_ANNOTATIONS`, `CLOX_COCO_PATH`, `CLOX_BACKBONE` as detailed in the preparation guide; other upstream datasets may still require path configuration.
5. For the original reported comparisons obtain the E10 localization, E13 classification and E30 joint teacher checkpoints, and re-export predictions with matching image identifiers.
6. Run the COCO verifier and study-disjoint evaluation after placing expected private annotation and `teacher_fixed.jsonl` exports in the original expected layout; inspect each script before running.
7. See `docs/REPRODUCIBILITY.md` for evaluation controls and missing artifacts.

## Data protection and publication

Raw medical images, DICOM/NIfTI, split JSON files potentially containing identifiers, inference JSONL exports, compiled binaries, training checkpoints and environment directories were **excluded**. Inspect all code for internal paths, credentials, third-party content and license restrictions before making a public repository. Repository files are not a substitute for clinical interpretation.

## Attribution and license

CLoX experiments use [Foundation X+](https://github.com/jlianglab/Foundation_X) developed by the original authors. The included `Foundation_X/Foundation_X+/LICENSE` is the original license. **It is not replaced with an MIT license.** The original license restricts use/redistribution to academic and other non-commercial research and requires attribution and modification notices. A `NOTICE` file records package modifications. Review all third-party licensing and distribution permissions before a public release. Cite Foundation X and the other related work in `paper/CLoX_report.pdf`.

## Paper

[`paper/CLoX_report.pdf`](paper/CLoX_report.pdf) contains methodology, quantitative comparisons, data-integrity audit, uncertainty estimates and supplementary figures.
