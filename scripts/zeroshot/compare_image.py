"""2x2 side-by-side from saved predictions: GT | ours | COCO YOLO26m | YOLOE-26l (best prompt set). conf >= 0.25.

python compare_image.py LIST N OUT ours.jsonl coco.jsonl yoloe.jsonl [image_name]
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import NAMES, image_list, read_preds  # noqa: E402

lst, n, out = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
ours, coco, yoloe = (read_preds(p) for p in sys.argv[4:7])
want = sys.argv[7] if len(sys.argv) > 7 else None
FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
COLORS = [(255, 59, 48), (255, 149, 0), (52, 199, 89), (0, 122, 255), (175, 82, 222), (255, 45, 85), (90, 200, 250),
          (255, 204, 0), (88, 86, 214), (162, 132, 94), (48, 176, 199)]
CONF = 0.25


def gt(path, shape):
    h, w = shape
    lab = Path(path.replace('/images/', '/labels/')).with_suffix('.txt')
    rows = [l.split() for l in lab.read_text().split('\n') if l.strip()]
    return [(int(r[0]), (float(r[1]) - float(r[3]) / 2) * w, (float(r[2]) - float(r[4]) / 2) * h,
             (float(r[1]) + float(r[3]) / 2) * w, (float(r[2]) + float(r[4]) / 2) * h) for r in rows]


images = image_list(lst, n)
if want:
    pick = next(p for p in images if Path(p).name == want)
else:  # many objects, many classes, drone tile
    def score(p):
        g = gt(p, ours[Path(p).name]['shape'])
        return (len({c for c, *_ in g}) >= 4) * len(g) if ours[Path(p).name]['shape'] == [800, 1200] else 0
    pick = max(images, key=score)
name = Path(pick).name
base = Image.open(pick).convert('RGB')
font = ImageFont.truetype(FONT, 30)
small = ImageFont.truetype(FONT, 20)


def panel(title, boxes):
    im = base.copy()
    d = ImageDraw.Draw(im)
    for c, x1, y1, x2, y2, label in boxes:
        color = COLORS[c] if c >= 0 else (200, 200, 200)
        d.rectangle([x1, y1, x2, y2], outline=color, width=4)
        tw = d.textlength(label, font=small)
        d.rectangle([x1, max(0, y1 - 26), x1 + tw + 8, max(0, y1 - 26) + 26], fill=color)
        d.text((x1 + 4, max(0, y1 - 26)), label, fill=(255, 255, 255), font=small)
    d.rectangle([0, 0, im.width, 48], fill=(20, 20, 20))
    d.text((12, 6), title, fill=(255, 255, 255), font=font)
    return im


def pred_boxes(preds, coco_names=False):
    r = preds[name]
    out = []
    for (x1, y1, x2, y2), s, c, raw in zip(r['boxes'], r['scores'], r['cls'], r['raw']):
        if s >= CONF:
            label = (NAMES[c] if c >= 0 else f'COCO#{raw}') + f' {s:.2f}'
            out.append((c, x1, y1, x2, y2, label))
    return out


g = [(c, x1, y1, x2, y2, NAMES[c]) for c, x1, y1, x2, y2 in gt(pick, ours[name]['shape'])]
coco_boxes = pred_boxes(coco)
if len(sys.argv) > 8:  # COCO checkpoint → real class names for the unmapped (grey) boxes
    import torch
    coco_names = torch.load(sys.argv[8], map_location='cpu', weights_only=False)['model'].names
    coco_boxes = [(c, x1, y1, x2, y2, (label if c >= 0 else coco_names[int(label.split('#')[1].split()[0])] + ' ' + label.split()[-1]))
                  for c, x1, y1, x2, y2, label in coco_boxes]
panels = [panel(f'정답 (GT) {len(g)}개', g), panel(f'우리 모델 YOLO26m 미세조정 ({len(pred_boxes(ours))}개)', pred_boxes(ours)),
          panel(f'COCO YOLO26m 그대로 ({len(coco_boxes)}개, bottle 외는 회색)', coco_boxes),
          panel(f'YOLOE-26l 텍스트 프롬프트 ({len(pred_boxes(yoloe))}개)', pred_boxes(yoloe))]
w, h = base.size
sheet = Image.new('RGB', (2 * w + 12, 2 * h + 12), (255, 255, 255))
for k, p in enumerate(panels):
    sheet.paste(p, ((k % 2) * (w + 12), (k // 2) * (h + 12)))
scale = 1800 / sheet.width
sheet = sheet.resize((1800, int(sheet.height * scale)), Image.LANCZOS)
out.parent.mkdir(parents=True, exist_ok=True)
sheet.save(out, quality=88)
print('image', name, 'gt', len(g), '->', out)
