# Fresh checkpoint verification — 2026-11-27

Slurm job: 2525287
Node: sg008
GPU: NVIDIA A100-SXM4-80GB

## E13 standalone classification
[CANDID-PTX] Loaded checkpoint epoch: 13
[CANDID-PTX] Test images: 3910
Validation/Test AUC = 0.9639767468474849
Validation/Test AUC = 0.9659081765122417
[CANDID-PTX] Independent test evaluation complete

## E30 joint classification
[CANDID-PTX] Loaded checkpoint epoch: 30
[CANDID-PTX] Test images: 3910
Validation/Test AUC = 0.9570541327811513
Validation/Test AUC = 0.9625864572380891
[CANDID-PTX] Independent test evaluation complete

## Localization verification
e10:
[CANDID-PTX] Independent localization test evaluation complete
e30:
[CANDID-PTX] Independent localization test evaluation complete

Localization tests used --debug (10 batches per evaluation pass).
Classification tests used --debug; full-batch coverage requires code review.
