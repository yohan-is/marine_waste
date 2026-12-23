"""Which input preprocessing makes model.predict() match model.val()? (our 11-class model, CPU)

modes:
  area_square : resize longest side to 960 with INTER_AREA (as the val/train loader does), then predict(imgsz=960, rect=False)
  area_valpad : INTER_AREA to 960, pad 16 px gray on every side, predict(imgsz=<padded long side>) -> same tensor as val rect batch
"""
import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from common import image_list, write_preds  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--mode', required=True, choices=['area_square', 'area_valpad'])
ap.add_argument('--weights', required=True)
ap.add_argument('--list', required=True)
ap.add_argument('--n', type=int, default=300)
ap.add_argument('--out', required=True)
args = ap.parse_args()
torch.set_num_threads(6)
from ultralytics import YOLO  # noqa: E402

model = YOLO(args.weights)
records, t0 = [], time.time()
for path in image_list(args.list, args.n):
    im = cv2.imread(path)
    h0, w0 = im.shape[:2]
    r = 960 / max(h0, w0)
    im = cv2.resize(im, (round(w0 * r), round(h0 * r)), interpolation=cv2.INTER_AREA)
    pad = 0
    if args.mode == 'area_valpad':
        pad = 16
        im = cv2.copyMakeBorder(im, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    res = model.predict(im, imgsz=max(im.shape[:2]), conf=0.001, iou=0.7, max_det=300, device='cpu', verbose=False,
                        rect=args.mode == 'area_valpad')[0]
    b = res.boxes
    xyxy = (b.xyxy.float() - pad) / r
    records.append({'img': Path(path).name, 'shape': [h0, w0], 'boxes': [[round(v, 1) for v in x] for x in xyxy.tolist()],
                    'scores': [round(v, 5) for v in b.conf.tolist()], 'cls': b.cls.long().tolist(),
                    'raw': b.cls.long().tolist()})
write_preds(args.out, records)
print(f'done {len(records)} images in {time.time() - t0:.0f}s -> {args.out}')
