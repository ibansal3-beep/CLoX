# CLoX portability modification: CLOX_BASE environment override; see NOTICE.
import json
import sys
import os
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("CLOX_BASE", str(Path(__file__).resolve().parents[1]))).expanduser().resolve()
sys.path.insert(0, str(ROOT / "Foundation_X/Foundation_X+"))

from datasets.pycocotools.coco import COCO
from datasets.pycocotools.cocoeval import COCOeval


def load_records(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def xyxy_to_xywh(box):
    x1, y1, x2, y2 = map(float, box)
    return [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)]


def evaluate(records):
    images = []
    annotations = []
    predictions = []
    annotation_id = 1

    for record in records:
        image_id = int(record["image_id"])

        images.append({
            "id": image_id,
            "width": int(record["width"]),
            "height": int(record["height"])
        })

        for box in record["ground_truth"]:
            bbox = xyxy_to_xywh(box)
            annotations.append({
                "id": annotation_id,
                "image_id": image_id,
                "category_id": 1,
                "bbox": bbox,
                "area": bbox[2] * bbox[3],
                "iscrowd": 0
            })
            annotation_id += 1

        for box, score, label in zip(
            record["boxes"],
            record["scores"],
            record["labels"]
        ):
            if int(label) != 1:
                continue

            predictions.append({
                "image_id": image_id,
                "category_id": 1,
                "bbox": xyxy_to_xywh(box),
                "score": float(score)
            })

    coco_gt = COCO()
    coco_gt.dataset = {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": 1, "name": "pneumothorax"}],
        "info": {},
        "licenses": []
    }
    coco_gt.createIndex()

    coco_dt = coco_gt.loadRes(predictions)

    evaluator = COCOeval(coco_gt, coco_dt, "bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    precision = evaluator.eval["precision"]
    thresholds = evaluator.params.iouThrs

    index = int(np.argmin(np.abs(thresholds - 0.5)))
    values = precision[index, :, :, 0, 2]
    values = values[values >= 0]

    return float(np.mean(values)) if len(values) else float("nan")


for model in ("standalone", "joint"):
    path = (
        ROOT / "CANDIDPTX_Full_Export"
        / model / "teacher_fixed.jsonl"
    )

    records = load_records(path)
    print("\nMODEL:", model)
    print("Images:", len(records))
    print("Recomputed mAP@0.5:", evaluate(records))
