"""Score prediction files (jsonl from pred_ultra.py / pred_hf.py) against the YOLO labels of the same images.

Class-aware: per-class AP50 / AP50-95 over the 11 classes (Ultralytics ap_per_class + greedy matching, like `model.val`).
Class-agnostic: every box (any class, also unmapped COCO/prompt classes) vs every GT box, after agnostic NMS 0.7.

python metrics.py --list val_s.txt --n 500 preds_a.jsonl [preds_b.jsonl ...] --json out.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import NAMES, image_list, read_preds  # noqa: E402
from torchvision.ops import box_iou, nms  # noqa: E402
from ultralytics.utils.metrics import ap_per_class  # noqa: E402

IOUV = np.linspace(0.5, 0.95, 10)


def load_gt(path, shape):
    h, w = shape
    lab = Path(path.replace('/images/', '/labels/')).with_suffix('.txt')
    rows = [l.split() for l in lab.read_text().split('\n') if l.strip()]
    if not rows:
        return np.zeros(0, int), np.zeros((0, 4))
    a = np.array(rows, float)
    x, y, bw, bh = a[:, 1] * w, a[:, 2] * h, a[:, 3] * w, a[:, 4] * h
    return a[:, 0].astype(int), np.stack([x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2], 1)


def match(pred_cls, true_cls, iou):
    """Ultralytics DetectionValidator.match_predictions (greedy, use_scipy=False). iou: (gt, pred), preds by conf desc."""
    correct = np.zeros((len(pred_cls), len(IOUV)), bool)
    if not len(pred_cls) or not len(true_cls):
        return correct
    iou = iou * (true_cls[:, None] == pred_cls[None])
    matched = np.zeros((iou.shape[0], len(IOUV)), bool)
    for j in np.flatnonzero((iou >= IOUV.min()).any(0)):
        available = np.where(matched, 0, iou[:, j, None])
        k = available.argmax(0)
        correct[j] = available[k, range(len(IOUV))] >= IOUV
        matched[k, range(len(IOUV))] |= correct[j]
    return correct


def score(images, preds, agnostic=False, keep_classes=None):
    tps, confs, pcls, tcls = [], [], [], []
    for path in images:
        r = preds[Path(path).name]
        gcls, gbox = load_gt(path, r['shape'])
        box = np.array(r['boxes'], float).reshape(-1, 4)
        conf = np.array(r['scores'], float)
        cls = np.array(r['cls'], int)
        if agnostic:
            if len(conf):
                keep = nms(torch.tensor(box), torch.tensor(conf), 0.7).numpy()
                box, conf = box[keep], conf[keep]
            cls, gcls = np.zeros(len(conf), int), np.zeros(len(gcls), int)
        else:
            m = cls >= 0 if keep_classes is None else np.isin(cls, keep_classes)
            box, conf, cls = box[m], conf[m], cls[m]
        order = np.argsort(-conf, kind='stable')
        box, conf, cls = box[order], conf[order], cls[order]
        iou = box_iou(torch.tensor(gbox), torch.tensor(box)).numpy() if len(gbox) and len(box) else np.zeros((len(gbox), len(box)))
        tps.append(match(cls, gcls, iou))
        confs.append(conf)
        pcls.append(cls)
        tcls.append(gcls)
    tp, conf, pc, tc = (np.concatenate(x, 0) for x in (tps, confs, pcls, tcls))
    out = ap_per_class(tp, conf, pc, tc, names={i: n for i, n in enumerate(NAMES)})
    p, r, ap, ucls = out[2], out[3], out[5], out[6]
    res = {'P': float(p.mean()), 'R': float(r.mean()), 'mAP50': float(ap[:, 0].mean()), 'mAP50-95': float(ap.mean()),
           'n_gt': int(len(tc)), 'n_pred': int(len(conf))}
    if agnostic:
        tp50 = tp[:, 0]
        res['max_recall50'] = float(tp50.sum() / max(1, len(tc)))
        for thr in (0.1, 0.25):
            res[f'recall50@conf{thr}'] = float(tp50[conf >= thr].sum() / max(1, len(tc)))
            res[f'precision50@conf{thr}'] = float(tp50[conf >= thr].mean()) if (conf >= thr).any() else 0.0
    else:
        res['per_class'] = {NAMES[c]: {'AP50': float(ap[i, 0]), 'AP50-95': float(ap[i].mean()), 'P': float(p[i]),
                                       'R': float(r[i]), 'n_gt': int((tc == c).sum())} for i, c in enumerate(ucls)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--list', required=True)
    ap.add_argument('--n', type=int, default=500)
    ap.add_argument('preds', nargs='+')
    ap.add_argument('--json')
    args = ap.parse_args()
    images = image_list(args.list, args.n)
    out = {}
    for f in args.preds:
        preds = read_preds(f)
        missing = [p for p in images if Path(p).name not in preds]
        assert not missing, f'{f}: {len(missing)} images without predictions'
        res = {'cls': score(images, preds), 'agnostic': score(images, preds, agnostic=True)}
        out[Path(f).stem] = res
        c, a = res['cls'], res['agnostic']
        print(f"{Path(f).stem:28s} mAP50 {c['mAP50']:.3f} mAP50-95 {c['mAP50-95']:.3f} P {c['P']:.3f} R {c['R']:.3f} | "
              f"agn AP50 {a['mAP50']:.3f} maxR {a['max_recall50']:.3f} R@.25 {a['recall50@conf0.25']:.3f}")
        print('   ', ' '.join(f"{k[:10]}={v['AP50']:.2f}" for k, v in c['per_class'].items()))
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
