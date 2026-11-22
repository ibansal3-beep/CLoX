# Checkpoint manifest (Sol inventory only)

| Role | Local Sol checkpoint | Status |
|---|---|---|
| Standalone classification E13 | `FX_CANDIDPTX_Training/ckpt_E13_TH9.pth` | Found, 1,749,162,722 bytes |
| Standalone localization E10 | `FX_CANDIDPTX_LOC_SmokeTest/ckpt_E10_TH10.pth` | Found, ~1.8 GB |
| Joint classification/localization E30 | `FX_CANDIDPTX_JOINT_30Epochs/ckpt_E30_TH10.pth` | Found, ~1.8 GB |

Local files are not public download URLs. No checkpoints are distributed, no
per-file SHA256 hashes have been recorded, and permission to redistribute has
not been established. Historical evaluation source selected the E10 and E30
localization checkpoints using `--foundationX`; its custom code loads both
`model` and `teacher_model` in dedicated evaluation branches. Confirm exact
weight provenance for the published JSONL predictions before claiming fresh
inference or providing public weights.
