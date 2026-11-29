# CLoX: Joint Classification and Localization for Pneumothorax Detection

**Research code organization, reproducibility resources, and evaluation results for** *CLoX: Investigating Joint Classification and Localization for Pneumothorax Detection in Chest X-rays*.

**Authors:** Ishita Bansal, Shafaq Siddiqui, Carlos Mauro · Arizona State University.

> **Verification status (28 November 2026):** Existing standalone E10 and joint E30 localization checkpoints were rerun on all 3,910 CANDID-PTX test images on ASU Sol, **without retraining**. Independent fresh EMA-teacher prediction exports reproduced the historical COCO AP@IoU 0.50 exactly on the 3,606-image strict localization subset. Ground-truth boxes, image dimensions, coverage, and study-level separation from the classification training and validation splits were independently audited. Standalone E13 and joint E30 independent classification results were checked against saved evaluation logs, configurations, and test-loader source. See the [November 28 verification report](docs/VERIFICATION_2026-11-28.md) and [fresh checkpoint verification record](results/verification/fresh_checkpoint_verification_2026-11-27.md). The original classification splits are image-disjoint **but not study-disjoint**; patient-level separation has not been established.

## Research question

CLoX compares standalone classification and localization against joint classification–localization on CANDID-PTX using the **existing** Foundation X+ architecture. It does **not** claim a new backbone or the first joint classification–localization method.

## Key verified results

| Evaluation | EMA teacher standalone | EMA teacher joint | Joint minus standalone |
|---|---:|---:|---:|
| Classification ROC AUC, original 3,910-image test split | 96.59% (E13) | 96.26% (E30) | −0.33 percentage points |
| Localization COCO AP@IoU 0.50, original 3,910-image test split | 36.40% (E10) | 41.25% (E30) | +4.85 percentage points |
| **Localization COCO AP@IoU 0.50, strict 3,606-image test subset** | **32.94% (E10)** | **37.26% (E30)** | **+4.32 percentage points** |

**Primary localization comparison:** The strict subset contains **3,606 images, 3,576 unique imaging studies, and 564 bounding-box annotations**, with **zero study overlap** against the *classification* training and validation splits, as established using `SOPInstanceUID` → `StudyInstanceUID` mappings from CANDID-PTX reports. Both freshly generated EMA-teacher exports matched every image and ground-truth box in that subset. The AP@0.50 difference was **+0.04321044** (4.32 percentage points). An **earlier** paired study-clustered bootstrap (1,000 repetitions) reported a **95% CI of +1.11 to +7.97 percentage points** and approximate **p = 0.014**. The bootstrap was not rerun on the fresh exports.

**Interpretation and limitations:** The standalone and joint checkpoints had **different training durations** (E10 versus E30 for localization; E13 versus E30 for classification). Observed differences therefore **do not establish a causal benefit or cost of joint training**. The original classification test split is image-disjoint but shares **272 studies with training** and **32 with validation**, which may affect the classification AUCs. The training and validation splits also share **123 studies**. Study disjointness does not establish patient disjointness. No clinical or external-dataset validation is claimed.

The independent-test classification EMA-teacher ROC AUCs were **0.9659133174545272 (E13)** and **0.9625864572380891 (E30)**; both used the full **3,910-image** test list with **163 batches at batch size 24**, including the last partial batch.

## Repository layout

```text
Foundation_X/Foundation_X+/      Upstream-derived Foundation X+ code with CLoX modifications
CANDIDPTX_Study_Disjoint/        Original study-aware AP and bootstrap analysis scripts
CANDIDPTX_Full_Export/          Original COCO metric verification and bootstrap scripts
CANDIDPTX_BBox_Comparison/      Original evaluation/plot scripts (no patient images)
run_CANDIDPTX_JOINT_*.sbatch    Original Sol training and resume scripts
paper/CLoX_report.pdf           Manuscript
results/reported_metrics.csv     Manuscript-reported results only
results/verification/           Fresh checkpoint verification record
docs/                            Code map, setup, audits, verification, cautions
scripts/                         Portable evaluation and verification scripts
```

**Original relative layout is preserved intentionally:** some scripts assume the ASU Sol directory `/scratch/ibansal3/CSE494/practice2` and relative `Foundation_X/Foundation_X+` paths. Moving these scripts into arbitrary folders can break their imports.

## Original training entry points

- Joint CANDID-PTX: `Foundation_X/Foundation_X+/main_CANDIDPTX_JOINT.py`
- Main Foundation X+ pretraining/classification: `Foundation_X/Foundation_X+/main_Consolidated.py`
- Localization and COCO evaluation: `Foundation_X/Foundation_X+/engine.py`, `datasets/coco_eval.py`, and DINO modules.
- Original Sol batch jobs: `run_CANDIDPTX_JOINT_30epochs.sbatch`, `run_CANDIDPTX_JOINT_resume_E12.sbatch`, `run_CANDIDPTX_JOINT_resume_E22.sbatch`.

The `.sbatch` files are historical **recorded commands**. They point to cluster-specific dataset and checkpoint paths, a class account, and an environment; **do not run them unchanged**.

## Sol verification and portability (21–28 November 2026)

The portability package includes [CANDID-PTX preparation](docs/CANDID_PTX_PREPARATION.md), [portable checkpoint evaluation](scripts/evaluate_checkpoint_portable.sh), [split validation](scripts/validate_candid_splits.py), [Sol installation notes](docs/INSTALL_SOL.md), [training commands](docs/TRAINING_COMMANDS.md), [dataset/evaluation inputs](docs/DATA_EVALUATION.md), and [path-portability status](docs/PORTABILITY_STATUS.md).

A synthetic A100 test previously validated DINO forward and backward after adding a contiguous-gradient guard in the wrapper. On **28 November 2026**, actual E10 standalone and E30 joint localization **checkpoint inference was completed**, followed by strict-subset AP reproduction and ground-truth consistency checks. This supersedes earlier repository notes that said fresh checkpoint inference had not been run.

See [historical experiment commands](docs/HISTORICAL_EXPERIMENT_COMMANDS.md) for recovered evaluation commands, export provenance, and historical student/teacher selection questions. For the most recent independently checked results, use the [November 28 verification report](docs/VERIFICATION_2026-11-28.md). The older reports remain part of the historical record and should be read in the context of this newer verification.

## Reproduced analysis and publication readiness

See [verified reproduction](docs/VERIFIED_REPRODUCTION.md), [checkpoint inventory](docs/CHECKPOINT_MANIFEST.md), [release checklist](docs/RELEASE_CHECKLIST.md), and [`NOTICE`](NOTICE) for provenance and publication constraints. For evaluation on a compute node, use `scripts/run_strict_evaluation.sh` with an authorized Sol environment and prediction exports. The repository also includes a [local checkpoint smoke-evaluation helper](scripts/evaluate_checkpoint_smoke_local.sh). Check each script's expected arguments and paths before running it.

## Code verification status

The legacy `load_weights.py` utility was corrected for source-level errors (indentation, undefined identifiers, head construction). See [`docs/CODE_VERIFICATION.md`](docs/CODE_VERIFICATION.md). A dependency-free check can be run using `python scripts/verify_python_syntax.py`. These checks do not validate a new training run or prove compatibility with a particular `timm` release.

## Reproducing the analysis

1. Consult the upstream [Foundation X repository](https://github.com/jlianglab/Foundation_X) and `Foundation_X/Foundation_X+/README.md`. Read `LICENSE` before using or redistributing code.
2. Prepare a compatible environment using upstream requirements; `requirements_pip.txt` and `requirements_conda.txt` are environment snapshots, not a tested install specification on current platforms. DINO custom CUDA extensions require compilation.
3. Obtain CANDID-PTX with appropriate authorization and prepare the configured splits/annotations. No imaging data, prediction JSONL files, or model weights are distributed here.
4. Set `CLOX_CANDID_ROOT`, `CLOX_SPLITS_DIR`, `CLOX_CANDID_ANNOTATIONS`, `CLOX_COCO_PATH`, and `CLOX_BACKBONE` as detailed in the preparation guide; other upstream datasets may still require path configuration.
5. For original reported comparisons obtain the E10 localization, E13 classification, and E30 joint teacher checkpoints, and re-export predictions with matching image identifiers.
6. Run the COCO verifier and strict study-disjoint evaluation after placing the expected private annotations and `teacher_fixed.jsonl` exports in the original expected layout; inspect each script before running.
7. Consult [the final verification report](docs/VERIFICATION_2026-11-28.md) for image/study overlap audits, exact metrics, and limitations, and [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for further evaluation controls and missing artifacts.

## Data protection and publication

Raw medical images, DICOM/NIfTI, split JSON files potentially containing identifiers, inference JSONL exports, compiled binaries, training checkpoints, and environment directories were **excluded**. Inspect all code for internal paths, credentials, third-party content, and license restrictions before making a public repository. Repository files are not a substitute for clinical interpretation.

## Attribution and license

CLoX experiments use [Foundation X+](https://github.com/jlianglab/Foundation_X) developed by the original authors. The included `Foundation_X/Foundation_X+/LICENSE` is the original license. **It is not replaced with an MIT license.** The original license restricts use/redistribution to academic and other non-commercial research and requires attribution and modification notices. A `NOTICE` file records package modifications. Review all third-party licensing and distribution permissions before a public release. Cite Foundation X and related work in `paper/CLoX_report.pdf`.

## Paper

[`paper/CLoX_report.pdf`](paper/CLoX_report.pdf) contains the manuscript's methodology, quantitative comparisons, data-integrity audit, uncertainty estimates, and supplementary figures. Consult the [November 28 verification report](docs/VERIFICATION_2026-11-28.md) for the latest independently checked evaluation status if any manuscript statements reflect an earlier verification stage.
