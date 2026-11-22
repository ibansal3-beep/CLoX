# CLoX packaging modification (2026-11-21): CLOX_BASE portability; see NOTICE.
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("CLOX_BASE", str(Path(__file__).resolve().parents[1]))).expanduser().resolve()
sys.path.insert(0, str(ROOT / "Foundation_X/Foundation_X+"))

from datasets.pycocotools.coco import COCO
from datasets.pycocotools.cocoeval import COCOeval

OUT = ROOT / "CANDIDPTX_Full_Export"
N_BOOT = 1000
SEED = 42

def xywh(box):
    x1, y1, x2, y2 = map(float, box)
    return [x1, y1, max(0, x2-x1), max(0, y2-y1)]

def prepare(model):
    path = OUT / model / "teacher_fixed.jsonl"
    with path.open() as f:
        records = [json.loads(x) for x in f if x.strip()]

    records = [
        r for r in records
        if int(r["image_id"]) in FILTERED_IDS
    ]
    images, annotations, predictions = [], [], []
    aid = 1

    for r in records:
        iid = int(r["image_id"])
        images.append({
            "id": iid,
            "width": int(r["width"]),
            "height": int(r["height"])
        })

        for box in r["ground_truth"]:
            b = xywh(box)
            annotations.append({
                "id": aid, "image_id": iid,
                "category_id": 1, "bbox": b,
                "area": b[2]*b[3], "iscrowd": 0
            })
            aid += 1

        for box, score, label in zip(
            r["boxes"], r["scores"], r["labels"]
        ):
            if int(label) == 1:
                predictions.append({
                    "image_id": iid, "category_id": 1,
                    "bbox": xywh(box), "score": float(score)
                })

    gt = COCO()
    gt.dataset = {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": 1, "name": "pneumothorax"}],
        "info": {}, "licenses": []
    }
    gt.createIndex()

    dt = gt.loadRes(predictions)
    ev = COCOeval(gt, dt, "bbox")
    ev.evaluate()
    ev.accumulate()

    t = int(np.argmin(abs(ev.params.iouThrs - 0.5)))
    precision = ev.eval["precision"][t, :, :, 0, 2]
    valid = precision[precision >= 0]
    original_ap = float(valid.mean())

    area_all = tuple(ev.params.areaRng[0])
    by_id = {}

    for e in ev.evalImgs:
        if e is None or tuple(e["aRng"]) != area_all:
            continue

        iid = int(e["image_id"])
        scores = np.asarray(e["dtScores"][:100], dtype=float)
        matches = np.asarray(
            e["dtMatches"][t, :len(scores)] != 0,
            dtype=bool
        )
        ignored = np.asarray(
            e["dtIgnore"][t, :len(scores)],
            dtype=bool
        )

        keep = ~ignored
        by_id[iid] = (
            scores[keep],
            matches[keep],
            int(np.count_nonzero(
                np.asarray(e["gtIgnore"]) == 0
            ))
        )

    ids = sorted(r["image_id"] for r in records)
    if len(ids) != 3606 or len(set(ids)) != 3606:
        raise RuntimeError("Expected 3606 unique images")

    empty = (np.array([]), np.array([], dtype=bool), 0)
    data = [by_id.get(int(i), empty) for i in ids]

    return ids, data, original_ap

def compute_ap(data, indices):
    scores = []
    matches = []
    n_gt = 0

    for i in indices:
        s, m, ng = data[int(i)]
        if len(s):
            scores.append(s)
            matches.append(m)
        n_gt += ng

    if n_gt == 0:
        return float("nan")
    if not scores:
        return 0.0

    scores = np.concatenate(scores)
    matches = np.concatenate(matches)

    order = np.argsort(-scores, kind="mergesort")
    tp = np.cumsum(matches[order], dtype=float)
    fp = np.cumsum(~matches[order], dtype=float)

    recall = tp / n_gt
    precision = tp / (tp + fp + np.spacing(1))
    precision = np.maximum.accumulate(precision[::-1])[::-1]

    thresholds = np.linspace(0, 1, 101)
    positions = np.searchsorted(recall, thresholds, side="left")

    sampled_precision = np.zeros(101)
    valid = positions < len(precision)
    sampled_precision[valid] = precision[positions[valid]]

    return float(sampled_precision.mean())


import csv
from collections import defaultdict

filtered_path = (
    ROOT / "CANDIDPTX_Study_Disjoint"
    / "CANDID_PTX_test_train_val_disjoint.json"
)

with open(filtered_path) as f:
    filtered = json.load(f)

FILTERED_IDS = {int(im["id"]) for im in filtered["images"]}

csv_path = Path(os.environ.get("CLOX_REPORTS_CSV", ""))
if not os.environ.get("CLOX_REPORTS_CSV"):
    raise RuntimeError("Set CLOX_REPORTS_CSV to the authorized Pneumothorax_reports.csv path")

with csv_path.open(encoding="utf-8-sig", newline="") as f:
    study_by_sop = {
        row["SOPInstanceUID"]: row["StudyInstanceUID"]
        for row in csv.DictReader(f)
    }

study_by_id = {
    int(im["id"]): study_by_sop[Path(im["file_name"]).stem]
    for im in filtered["images"]
}

print("Preparing standalone detections...", flush=True)
ids_a, a, reported_a = prepare("standalone")

print("Preparing joint detections...", flush=True)
ids_b, b, reported_b = prepare("joint")

if ids_a != ids_b:
    raise RuntimeError("Model image IDs do not match")

indices = np.arange(len(ids_a))

check_a = compute_ap(a, indices)
check_b = compute_ap(b, indices)

print("\\n=== EVALUATION VERIFICATION ===")
print("Standalone COCO mAP:", reported_a)
print("Standalone cached mAP:", check_a)
print("Joint COCO mAP:", reported_b)
print("Joint cached mAP:", check_b)

if abs(check_a - reported_a) > 1e-6:
    raise RuntimeError("Standalone AP reproduction failed")

if abs(check_b - reported_b) > 1e-6:
    raise RuntimeError("Joint AP reproduction failed")

groups = defaultdict(list)
for index, image_id in enumerate(ids_a):
    groups[study_by_id[int(image_id)]].append(index)

study_indices = list(groups.values())

print("Images:", len(ids_a))
print("Unique studies:", len(study_indices))

rng = np.random.RandomState(SEED)
differences = []

print("\\nRunning study-clustered bootstrap...", flush=True)

for run in range(N_BOOT):
    selected = rng.randint(
        0, len(study_indices), size=len(study_indices)
    )

    sampled_indices = [
        index
        for study_position in selected
        for index in study_indices[study_position]
    ]

    ap_a = compute_ap(a, sampled_indices)
    ap_b = compute_ap(b, sampled_indices)

    differences.append(ap_b - ap_a)

    if (run + 1) % 100 == 0:
        print("Completed:", run + 1, "/", N_BOOT, flush=True)

differences = np.asarray(differences)
observed = reported_b - reported_a
ci = np.percentile(differences, [2.5, 97.5])

tail_low = (
    np.count_nonzero(differences <= 0) + 1
) / (N_BOOT + 1)

tail_high = (
    np.count_nonzero(differences >= 0) + 1
) / (N_BOOT + 1)

p_approx = min(1.0, 2 * min(tail_low, tail_high))

summary = {
    "images": len(ids_a),
    "studies": len(study_indices),
    "bootstrap_iterations": N_BOOT,
    "seed": SEED,
    "standalone_map50": reported_a,
    "joint_map50": reported_b,
    "observed_difference": observed,
    "ci95_low": float(ci[0]),
    "ci95_high": float(ci[1]),
    "approximate_bootstrap_p": float(p_approx),
    "resampling_unit": "study"
}

destination = (
    ROOT / "CANDIDPTX_Study_Disjoint"
    / "localization_train_val_disjoint_bootstrap_results.json"
)

destination.write_text(json.dumps(summary, indent=2))

print("\\n=== FINAL RESULTS ===")
print("Standalone mAP@0.5: {:.4f}%".format(reported_a * 100))
print("Joint mAP@0.5:      {:.4f}%".format(reported_b * 100))
print("Difference:         {:+.4f} pp".format(observed * 100))
print("95% study CI:       [{:+.4f}, {:+.4f}] pp".format(
    ci[0] * 100, ci[1] * 100
))
print("Approx. bootstrap p:", p_approx)
print("Saved:", destination)
