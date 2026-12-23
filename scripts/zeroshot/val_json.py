"""ultralytics val on the 300 mirror with save_json → convert its predictions to our jsonl → score with metrics.py."""
import json, sys
from pathlib import Path
import torch
torch.set_num_threads(6)
from ultralytics import YOLO
S = Path(sys.argv[1])
m = YOLO(str(S.parent / 'diag' / 'ep1_best.pt'))
r = m.val(data=str(S / 'd300.yaml'), split='val', imgsz=960, device='cpu', batch=4, workers=2, plots=False, save_json=True,
          project=str(S / 'out'), name='valjson', exist_ok=True, verbose=False)
print('val', [round(float(x), 4) for x in r.mean_results()])
preds = json.load(open(S / 'out' / 'valjson' / 'predictions.json'))
by = {}
for p in preds:
    by.setdefault(p['image_id'], []).append(p)
names = [Path(l).name for l in (S / 'val_300.txt').read_text().split('\n') if l]
import cv2
out = []
for n in names:
    ps = by.get(Path(n).stem, [])
    h, w = cv2.imread(str(S / 'mirror' / 'images' / 'val' / n)).shape[:2]
    out.append({'img': n, 'shape': [h, w], 'boxes': [[p['bbox'][0], p['bbox'][1], p['bbox'][0] + p['bbox'][2], p['bbox'][1] + p['bbox'][3]] for p in ps],
                'scores': [p['score'] for p in ps], 'cls': [p['category_id'] for p in ps], 'raw': [p['category_id'] for p in ps]})
with open(S / 'out' / 'pre' / 'ours_valjson_300.jsonl', 'w') as f:
    for o in out: f.write(json.dumps(o) + '\n')
print('cats', sorted({p['category_id'] for p in preds})[:12], 'n', len(preds))
