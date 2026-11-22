# Release checklist — honest current status

## Confirmed on original ASU Sol environment (2026-11-21)

- [x] Corrected legacy `load_weights.py` syntax and import; 109 non-build Python files syntax-checked.
- [x] Python 3.7.12 / torch 1.11.0.post202 / timm 0.6.13 environment imports.
- [x] DINO CUDA synthetic forward matches PyTorch reference; backward gradients pass.
- [x] DINO non-contiguous gradient regression resolved by wrapper patch.
- [x] Both Foundation X+ primary training entry points accept `--help`.
- [x] E13 classification, E10 localization and E30 joint checkpoint files found on Sol.
- [x] 3,606-image strict localization COCO AP reproduced from frozen exports.
- [x] 1,000-iteration study-bootstrap matched previously saved JSON exactly.

## Package prepared; not yet independently confirmed on Sol

- [ ] Run new `scripts/run_strict_evaluation.sh` in a complete Sol checkout or
      adjust `CLOX_BASE` to point at the original working tree.
- [ ] Clean installation on an independently provisioned environment (upstream
      package dependencies and compiled DINO extension are not bundled).
- [ ] Confirm complete standalone classification E13 and localization E10 *training* invocation.
- [ ] Verify effective teacher/student export head and checkpoint provenance.
- [ ] Rerun model checkpoint inference and classification AUC from checkpoint.
- [x] Add configurable CANDID-PTX dataset/split paths and evaluation preview (local dry-run tested).
- [ ] Review remaining upstream absolute paths and validate new overrides on Sol (not fully portable).
- [ ] Confirm CANDID-PTX dataset eligibility, preparation, and patient-disjoint claims.
- [ ] Establish permitted external access for data/model weights (none bundled).
- [ ] Independently review third-party copyrights, license obligations and source
      redistribution rights. The bundled Foundation X+ license is non-commercial
      with explicit modification notice and attribution obligations.
- [ ] Review source and git history for account identifiers, internal directory
      names, credentials and protected medical information before making public.
- [x] GitHub repository created and `main` branch pushed to https://github.com/ibansal3-beep/CLoX (user-confirmed).
- [ ] Confirm repository remains private until redistribution/licensing approval.

**Release posture:** technically usable *research-source release candidate*;
**not** a fully independently reproducible public release. Do not claim complete
end-to-end reproducibility from checkpoints based only on saved-export analysis.
