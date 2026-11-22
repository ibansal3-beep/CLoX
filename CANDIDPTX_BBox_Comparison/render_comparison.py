import os
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

work = Path(os.environ["WORK"])
repo = Path(os.environ["REPO"])

def read_predictions(path):
    result = {}
    with open(path) as f:
        for line in f:
            item = json.loads(line)
            result[item["image_id"]] = item
    return result

standalone = read_predictions(work / "standalone" / "teacher.jsonl")
joint = read_predictions(work / "joint" / "teacher.jsonl")

annotation_file = Path(
    "/data/jliang12/bmalamut/CANDID-PTX/"
    "annotations/CANDID_PTX_test_1.json"
)

with open(annotation_file) as f:
    coco = json.load(f)

image_info = {
    int(item["id"]): item
    for item in coco["images"]
}

image_root = Path(
    "/data/jliang12/bmalamut/CANDID-PTX/png"
)

common = sorted(set(standalone) & set(joint))

# Prefer images with annotated pneumothorax.
positive = [
    image_id for image_id in common
    if standalone[image_id]["ground_truth"]
]

selected = positive[:12]

if not selected:
    selected = common[:12]

def draw_boxes(ax, boxes, color, scores=None, threshold=0.25):
    count = 0

    for i, box in enumerate(boxes):
        if scores is not None:
            if scores[i] < threshold:
                continue
            if count >= 5:
                break

        x1, y1, x2, y2 = box

        rect = patches.Rectangle(
            (x1, y1),
            max(0, x2 - x1),
            max(0, y2 - y1),
            linewidth=2,
            edgecolor=color,
            facecolor="none"
        )

        ax.add_patch(rect)

        if scores is not None:
            ax.text(
                x1, max(0, y1 - 4),
                "{:.2f}".format(scores[i]),
                color="white",
                fontsize=8,
                bbox=dict(facecolor=color, alpha=0.8, pad=1)
            )

        count += 1

for image_id in selected:
    info = image_info[image_id]
    image_path = image_root / info["file_name"]

    if not image_path.exists():
        print("Missing image:", image_path)
        continue

    img = Image.open(str(image_path)).convert("RGB")

    s = standalone[image_id]
    j = joint[image_id]

    fig, axes = plt.subplots(1, 3, figsize=(15, 6))

    titles = [
        "Ground Truth",
        "Standalone Teacher",
        "Joint Teacher"
    ]

    for ax, title in zip(axes, titles):
        ax.imshow(img)
        ax.set_title(title)
        ax.axis("off")

    draw_boxes(
        axes[0],
        s["ground_truth"],
        "lime"
    )

    draw_boxes(
        axes[1],
        s["boxes"],
        "red",
        s["scores"]
    )

    draw_boxes(
        axes[2],
        j["boxes"],
        "cyan",
        j["scores"]
    )

    fig.suptitle(
        "CANDID-PTX Test Set — Image {}".format(image_id),
        fontsize=13
    )

    fig.tight_layout()

    destination = work / "figures" / (
        "comparison_{}.png".format(image_id)
    )

    fig.savefig(str(destination), dpi=180)
    plt.close(fig)

    print("Saved:", destination)

print("Finished generating comparison figures.")
