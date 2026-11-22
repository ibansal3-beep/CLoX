#!/usr/bin/env python3
"""Metadata-only audit. Does not read image or checkpoint bytes."""
import argparse
import os
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--base', default=os.environ.get('CLOX_BASE', str(Path(__file__).resolve().parents[1])))
a=p.parse_args()
root=Path(a.base).expanduser().resolve()
print('Base:',root)
for label,rel in [('classification splits','candidptx_splits'),('study filters','CANDIDPTX_Study_Disjoint'),('prediction exports','CANDIDPTX_Full_Export')]:
 d=root/rel
 print('\n{}: {}'.format(label,'FOUND' if d.is_dir() else 'MISSING'))
 if d.is_dir():
  for f in sorted(d.iterdir()):
   if f.is_file() and f.suffix in ('.txt','.json','.jsonl'):
    print(' ',f.name, '[present; contents not validated]')
for label,rel in [('classification training','FX_CANDIDPTX_Training'),('joint training','FX_CANDIDPTX_JOINT_30Epochs'),('standalone localization E10 (evaluation script)','FX_CANDIDPTX_LOC_SmokeTest')]:
 d=root/rel
 print('\n{}: {}'.format(label,'FOUND' if d.is_dir() else 'MISSING'))
 if d.is_dir():
  names=[x.name for x in d.glob('ckpt_E*.pth') if x.is_file()]
  print('  {} epoch checkpoints'.format(len(names)))

print('\nHistorical E10 checkpoint path:')
e10=root/'FX_CANDIDPTX_LOC_SmokeTest'/'ckpt_E10_TH10.pth'
print('  {}: {}'.format(e10, 'FOUND' if e10.is_file() else 'MISSING'))
for stream in ('standalone','joint'):
 for filename in ('teacher.jsonl','teacher_fixed.jsonl'):
  f=root/'CANDIDPTX_Full_Export'/stream/filename
  print('  {}: {}'.format(f.relative_to(root), ('{} bytes'.format(f.stat().st_size)) if f.is_file() else 'MISSING'))
