#!/usr/bin/env python3
"""Read-only, metadata-only CANDID-PTX split validation (no patient data printed)."""
import argparse
import json
import sys
from pathlib import Path

NAMES = {"train":"CANDIDPTX_cls_train.txt", "val":"CANDIDPTX_cls_val.txt", "test":"CANDIDPTX_cls_test.txt"}

def read_split(p):
    lines = [line.strip() for line in p.read_text().splitlines() if line.strip()]
    if not lines:
        raise ValueError("Empty split: " + str(p))
    return lines

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits-dir", type=Path, required=True)
    parser.add_argument("--strict-json", type=Path, help="Optional preexisting strict COCO annotation JSON; read only")
    parser.add_argument("--expected-train",type=int,default=13389)
    parser.add_argument("--expected-val",type=int,default=1938)
    parser.add_argument("--expected-test",type=int,default=3910)
    a=parser.parse_args()
    splits={}; counts={"train":a.expected_train,"val":a.expected_val,"test":a.expected_test}
    ok=True
    for name,filename in NAMES.items():
        p=a.splits_dir/filename
        if not p.is_file():
            print("MISSING",p);return 2
        lines=read_split(p);splits[name]=set(lines)
        dupe=len(lines)-len(splits[name]); same=len(lines)==counts[name]
        print("%s rows=%d unique_lines=%d duplicate_lines=%d expected_rows=%d match=%s" % (name,len(lines),len(splits[name]),dupe,counts[name],same))
        ok &= same and dupe==0
    for left,right in [("train","val"),("train","test"),("val","test")]:
        n=len(splits[left]&splits[right]);print("%s/%s identical_line_overlap=%d" % (left,right,n));ok &= n==0
    if a.strict_json:
        data=json.loads(a.strict_json.read_text());images=data.get("images",[])
        study_count="not checked (requires authorized study mapping)"
        print("strict_annotation_images=%d unique_image_ids=%d" % (len(images),len({str(x["id"]) for x in images})))
        ok &= len(images)==3606 and len({str(x["id"]) for x in images})==3606
        print("strict study disjointness:",study_count)
    print("LINE-LEVEL SPLIT VALIDATION:","PASS" if ok else "FAIL")
    print("NOTE: line-level comparison is not image-, study-, or patient-disjoint proof; inspect split schema and run separate identity audit.")
    return 0 if ok else 1

if __name__=="__main__":sys.exit(main())
