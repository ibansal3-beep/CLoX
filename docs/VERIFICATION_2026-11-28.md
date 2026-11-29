# CLoX: Experimental Verification Report

Verification date: 2026-11-28

## Scope

Pneumothorax classification and localization on CANDID-PTX,
comparing standalone and joint Foundation X+ checkpoints.

All reported localization metrics were reproduced through fresh
checkpoint inference without retraining.

## Dataset splits

Classification:
- Train: 13,389 images
- Validation: 1,938 images
- Test: 3,910 images

All three splits have zero duplicate filenames and zero
cross-split filename overlap.

Study-level overlap in the original classification splits:
- Train vs validation: 123 shared studies
- Train vs test: 272 shared studies
- Validation vs test: 32 shared studies

Therefore, the original classification evaluation is
image-disjoint but NOT study-disjoint.

## Strict localization evaluation

Filtered test subset:
- 3,606 images
- 3,576 unique studies
- 564 bounding-box annotations
- 0 studies shared with classification training
- 0 studies shared with classification validation

Study identifiers were mapped using SOPInstanceUID and
StudyInstanceUID from Pneumothorax_reports.csv.

Patient-level disjointness was not established.

## Localization results

Metric: EMA teacher COCO AP at IoU = 0.50

- Standalone E10: 0.32943127053191545
- Joint E30: 0.3726417069142984
- Difference: +0.04321043638238295
  (approximately +4.32 percentage points)

Previously computed study-cluster bootstrap:
- Replicates: 1,000
- 95% CI for AP difference: [0.01110818, 0.07969553]
- Approximate p-value: 0.013986

The confidence interval and p-value are from the existing
bootstrap analysis; the bootstrap was not independently rerun
on the fresh exports.

## Localization reproducibility

Both checkpoint evaluations:
- Completed on the full 3,910-image test set
- Reproduced historical strict-subset AP values exactly
- Included all 3,606 strict evaluation image IDs
- Had zero duplicate IDs in the strict subset
- Had zero missing strict-subset images
- Had zero ground-truth bounding-box mismatches
- Had zero image-dimension mismatches

Checkpoints:
- Standalone: ckpt_E10_TH10.pth
- Joint: ckpt_E30_TH10.pth

## Classification results

Independent-test EMA teacher ROC AUC:
- Standalone E13: 0.9659133174545272
- Joint E30: 0.9625864572380891

Independent-test student ROC AUC:
- Standalone E13: 0.9639762998090253
- Joint E30: 0.9570541327811513

Both evaluations used:
- eval=True
- cyclictask=candidptxCLS
- batch size 24
- 3,910-image classification test split
- 163 test batches
- Evaluation loader retaining the final incomplete batch

The original classification test set has known study overlap
with the training and validation sets.

## Limitations

1. Checkpoint epochs differ (E10 vs E30 for localization;
   E13 vs E30 for classification).
2. Performance differences are not controlled causal
   estimates of the effect of joint training.
3. Original classification splits are not study-disjoint.
4. Patient-level separation has not been independently verified.
5. No external clinical validation is claimed.

## Release policy

Do not commit raw patient images, source datasets, restricted
annotations, local checkpoint files, credentials, or tokens.

This document records experimental verification and does
not imply that the underlying datasets can be redistributed.
