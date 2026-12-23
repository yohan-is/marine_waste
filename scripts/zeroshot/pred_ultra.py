"""Run an Ultralytics model (our 11-class YOLO / COCO YOLO / YOLOE with text prompts) on the eval subset (CPU).

python pred_ultra.py --kind yolo|coco|yoloe --weights W --list val_s.txt --n 500 --out preds.jsonl [--prompts plain|desc]
"""
import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
import torch  # noqa: E402

from common import image_list, prompt_list, write_preds  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--kind', required=True, choices=['yolo', 'coco', 'yoloe', 'pf'])
ap.add_argument('--weights', required=True)
ap.add_argument('--list', required=True)
ap.add_argument('--n', type=int, default=500)
ap.add_argument('--out', required=True)
ap.add_argument('--prompts', default='plain')
ap.add_argument('--imgsz', type=int, default=960)
ap.add_argument('--threads', type=int, default=6)
ap.add_argument('--rect', type=int, default=0, help='1 = ultralytics predict default (minimal padding, 960x640); 0 = square 960x960 letterbox')
args = ap.parse_args()
torch.set_num_threads(args.threads)
assert not torch.cuda.is_available(), 'GPU must stay free'

from torchvision.ops import batched_nms  # noqa: E402
from ultralytics import YOLO, YOLOE  # noqa: E402

PF_MAP = {'buoy': 0, 'float': 0, 'rope': 1, 'bottle': 2, 'net': 3, 'fishing net': 3, 'can': 4, 'beer can': 4,
          'spray can': 4, 'foam': 5, 'glass bottle': 6, 'beer bottle': 6, 'wine bottle': 6, 'plastic': 7,
          'plastic bag': 7, 'bag': 7}
images = image_list(args.list, args.n)
if args.kind == 'yoloe':
    model = YOLOE(args.weights)
    prompts, pcls = prompt_list(args.prompts)
    model.set_classes(prompts)
    cmap = pcls
    print('prompts:', list(zip(prompts, pcls)))
else:
    model = YOLO(args.weights)
    names = model.names
    if args.kind == 'coco':
        cmap = [2 if names[i] == 'bottle' else -1 for i in range(len(names))]
    elif args.kind == 'pf':  # prompt-free YOLOE (4585-name built-in vocabulary): keyword map of its names
        cmap = [PF_MAP.get(names[i], -1) for i in range(len(names))]
        print('pf map:', {names[i]: c for i, c in enumerate(cmap) if c >= 0})
    else:
        cmap = list(range(len(names)))
cmap_t = torch.tensor(cmap)

records, t0 = [], time.time()
for i, path in enumerate(images):  # one image at a time: a list source pre-reads images (phone photos are 3024x3024)
    res = model.predict(source=path, imgsz=args.imgsz, conf=0.001, iou=0.7, max_det=300, device='cpu', verbose=False,
                        retina_masks=False, rect=bool(args.rect))[0]
    b = res.boxes
    xyxy, conf, raw = b.xyxy.float(), b.conf.float(), b.cls.long()
    cls = cmap_t[raw]
    if args.kind == 'yoloe' and len(conf):  # several prompts per class -> merge duplicates of the same class
        keep = batched_nms(xyxy, conf, cls + 1, 0.7)
        xyxy, conf, cls, raw = xyxy[keep], conf[keep], cls[keep], raw[keep]
    records.append({'img': Path(res.path).name, 'shape': list(res.orig_shape),
                    'boxes': [[round(v, 1) for v in box] for box in xyxy.tolist()],
                    'scores': [round(v, 5) for v in conf.tolist()], 'cls': cls.tolist(), 'raw': raw.tolist()})
    if (i + 1) % 50 == 0:
        print(f'{i + 1}/{len(images)} {(time.time() - t0) / (i + 1):.2f}s/img', flush=True)
write_preds(args.out, records)
print(f'done {len(records)} images in {time.time() - t0:.0f}s -> {args.out}')
