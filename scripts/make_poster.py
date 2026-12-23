"""포스터 양식(A0 세로)에 영문 내용을 채워 docs/Poster_ForMaster_EN.pptx 를 만든다. 원본 양식은 건드리지 않는다.

python scripts/make_poster.py <양식.pptx>     # 미리보기(글자 넘침 점검용 근사): docs/poster_assets/preview.png
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Pt

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / 'docs/poster_assets'
NAVY, GREY, TXT = '1B365D', '5A5F66', '222222'
PX = 20  # 미리보기 px/cm
cm = lambda v: Emu(int(v * 360000))
prs = Presentation(sys.argv[1])
slide = prs.slides[0]
shapes = list(slide.shapes)
canvas = Image.new('RGB', (int(84.1 * PX), int(118.9 * PX)), 'white')
draw = ImageDraw.Draw(canvas)
FONTS = {}


def font(pt, bold):
    key = (pt, bold)
    if key not in FONTS:
        FONTS[key] = ImageFont.truetype(f'/usr/share/fonts/opentype/noto/NotoSansCJK-{"Bold" if bold else "Regular"}.ttc',
                                        max(4, round(pt / 72 * 2.54 * PX)), index=1)
    return FONTS[key]


def box(x, y, w, h, fill=None, line=None, shape=MSO_SHAPE.RECTANGLE):
    s = slide.shapes.add_shape(shape, cm(x), cm(y), cm(w), cm(h))
    s.shadow.inherit = False
    if fill:
        s.fill.solid(); s.fill.fore_color.rgb = RGBColor.from_string(fill)
    else:
        s.fill.background()
    if line:
        s.line.color.rgb = RGBColor.from_string(line); s.line.width = Pt(0.7)
    else:
        s.line.fill.background()
    draw.rectangle([x * PX, y * PX, (x + w) * PX, (y + h) * PX], fill='#' + fill if fill else None,
                   outline='#' + line if line else None)
    return s


def text(x, y, w, h, paras, anchor='top', name=''):
    """paras: [(runs, size, align, space_before_pt)], runs = str | [(text, bold, color)]"""
    tb = slide.shapes.add_textbox(cm(x), cm(y), cm(w), cm(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = {'top': MSO_ANCHOR.TOP, 'middle': MSO_ANCHOR.MIDDLE}[anchor]
    lines = []  # 미리보기용 (runs, size, align, before)
    for i, (runs, size, align, before) in enumerate(paras):
        if isinstance(runs, str):
            runs = [(runs, False, TXT)]
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = {'l': PP_ALIGN.LEFT, 'c': PP_ALIGN.CENTER}[align]
        p.space_before = Pt(before)
        p.line_spacing = 1.1
        for t, bold, color in runs:
            r = p.add_run()
            r.text = t
            r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = RGBColor.from_string(color)
        lines.append((runs, size, align, before))
    # 미리보기: 글자 단위 줄바꿈으로 높이 추정
    cy, total = y * PX, 0
    rendered = []
    for runs, size, align, before in lines:
        cur, curw, out = [], 0, []
        for t, bold, color in runs:
            f = font(size, bold)
            import re
            for word in re.findall(r'\n|[^\s]+[ \t]*', t):
                if word == '\n':
                    out.append(cur); cur, curw = [], 0
                    continue
                ww = draw.textlength(word.rstrip(), font=f)
                if curw + ww > w * PX and cur:
                    out.append(cur); cur, curw = [], 0
                for ch in word:
                    cw = draw.textlength(ch, font=f)
                    cur.append((ch, f, color, cw)); curw += cw
        out.append(cur)
        rendered.append((out, size, align, before))
        total += before / 72 * 2.54 * PX + len(out) * size / 72 * 2.54 * PX * 1.1 * 1.2
    if anchor == 'middle':
        cy += max(0, (h * PX - total) / 2)
    for out, size, align, before in rendered:
        cy += before / 72 * 2.54 * PX
        lh = size / 72 * 2.54 * PX * 1.1 * 1.2
        for ln in out:
            lw = sum(c[3] for c in ln)
            cx = x * PX + ((w * PX - lw) / 2 if align == 'c' else 0)
            for ch, f, color, cw in ln:
                draw.text((cx, cy), ch, font=f, fill='#' + color); cx += cw
            cy += lh
    if total > h * PX * 1.02:
        print(f'넘침 {name or paras[0][0]!r:.40}: {total / PX:.1f}cm > {h}cm')
    return tb


def pic(path, x, y, w=None, h=None):
    im = Image.open(path)
    if w is None:
        w = h * im.width / im.height
    if h is None:
        h = w * im.height / im.width
    slide.shapes.add_picture(str(path), cm(x), cm(y), cm(w), cm(h))
    canvas.paste(im.convert('RGB').resize((int(w * PX), int(h * PX))), (int(x * PX), int(y * PX)))


def B(label, body):  # 굵은 머리말 + 본문 글머리표
    return [('• ', False, NAVY), (label, True, NAVY), (body, False, TXT)]


def b(body):
    return [('• ', False, NAVY), (body, False, TXT)]


def set_runs(par, value, size=None):
    for r in par.runs[1:]:
        r._r.getparent().remove(r._r)
    par.runs[0].text = value
    if size:
        par.runs[0].font.size = Pt(size)


# ── 양식의 자리표시 내용 제거 (머리말·구역 제목·배경·로고는 유지) ──
KEEP = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15}
for i, s in enumerate(shapes):
    if i in KEEP:
        if s.shape_type != 13 and i in (0, 2, 13):
            draw.rectangle([s.left / 360000 * PX, s.top / 360000 * PX, (s.left + s.width) / 360000 * PX,
                            (s.top + s.height) / 360000 * PX], fill='#F4F5F7')
    else:
        s._element.getparent().remove(s._element)
for i in (1, 3, 14):
    s = shapes[i]
    draw.rectangle([s.left / 360000 * PX, s.top / 360000 * PX, (s.left + s.width) / 360000 * PX,
                    (s.top + s.height) / 360000 * PX], fill='#' + NAVY)
for i, t in ((8, 'Introduction'), (9, 'System'), (15, 'Results')):
    set_runs(shapes[i].text_frame.paragraphs[0], t)
    draw.text((shapes[i].left / 360000 * PX + 6, shapes[i].top / 360000 * PX), t, font=font(45, True), fill='white')

# ── Header ──
set_runs(shapes[4].text_frame.paragraphs[0], 'Drone-Based Marine Debris Detection & Collection-Priority Dashboard', 60)
ps = shapes[5].text_frame.paragraphs
set_runs(ps[0], 'Detecting 11 debris types in unseen coastal surveys')
set_runs(ps[1], 'Team ForMaster | Yohan Jeon | Seonjun Park')
set_runs(ps[2], 'Division of Computer Engineering and Artificial Intelligence')
draw.text((17.8 * PX, 1.0 * PX), 'Drone-Based Marine Debris Detection &\nCollection-Priority Dashboard', font=font(60, True), fill='#' + NAVY)
draw.text((18.2 * PX, 8.8 * PX), 'Detecting 11 debris types in unseen coastal surveys\nTeam ForMaster | Yohan Jeon | Seonjun Park\n'
          'Division of Computer Engineering and Artificial Intelligence', font=font(44.8, False), fill='#' + TXT)

# ── Introduction: three columns + highlight band ──
X, W, Y = [4.6, 30.2, 55.8], 23.4, 21.4
H = lambda t: ([(t, True, NAVY)], 46, 'l', 0)
text(X[0], Y, W, 23, [
    H('Background'),
    (b('Coastal debris surveys are done on foot and recorded by eye.'), 36, 'l', 26),
    (b('On long coastlines there is little evidence for deciding where to clean first.'), 36, 'l', 20),
    (b('Drone photos pile up, but nobody has time to analyse them.'), 36, 'l', 20),
], name='intro1')
text(X[1], Y, W, 23, [
    H('Goals'),
    (b('Detect 11 types of marine debris in drone photos automatically.'), 36, 'l', 26),
    (b('Count each object only once in video.'), 36, 'l', 20),
    (b('Rank collection sites using risk scores that each agency sets itself.'), 36, 'l', 20),
], name='intro2')
text(X[2], Y, W, 23, [
    H('Key results'),
    ([('0.701', True, NAVY)], 80, 'l', 10),
    ('mAP50 on capture sessions never seen in training', 28, 'l', 0),
    ([('46.6 FPS', True, NAVY)], 80, 'l', 14),
    ('video tracking and counting speed', 28, 'l', 0),
    ([('11 types', True, NAVY)], 80, 'l', 14),
    ('buoys, nets, ropes, styrofoam and more', 28, 'l', 0),
], name='intro3')
box(4.2, 45.6, 75.4, 4.9, fill='DDE8F2', line='31537F', shape=MSO_SHAPE.ROUNDED_RECTANGLE)
text(5.2, 45.6, 73.4, 4.9, [([('98.7% of the official validation images come from the same capture sessions as training. ', True, NAVY),
                              ('We re-split by session and report performance on unseen sites only.', True, TXT)], 30, 'c', 0)],
     anchor='middle', name='band')

# ── System ──
text(4.6, 56.8, 34.2, 13.2, [
    (B('Data  ', '360k drone images of coastal debris (AI Hub)'), 30, 'l', 0),
    (B('Split  ', 'by capture session: 47 train / 30 val / 24 test'), 30, 'l', 10),
    (B('Model  ', 'YOLO26l, 960 px input, Objects365 pretraining'), 30, 'l', 10),
    (B('Training  ', 'overlapping tiles removed (41% kept), low learning rate'), 30, 'l', 10),
    (B('Hardware  ', 'one RTX 5060 Ti 16 GB, 15 hours'), 30, 'l', 10),
], name='system')
box(4.2, 70.7, 34.9, 17.1, fill='FFFFFF', line='BEC2C7')
text(5.0, 71.3, 30, 1.2, [('Figure 1. System pipeline', 24, 'l', 0)])
BX = [5.0, 16.85, 28.7]
titles = ['Drone photos\nand video', 'YOLO26l\ndetection\n+ tracking', 'Risk\ndashboard']
subs = ['split into 1200×800 tiles', '11 classes, each object counted once', 'collection priority per site']
for i in range(3):
    box(BX[i], 73.6, 9.6, 8.6, fill='DDE8F2', line='31537F', shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    text(BX[i] + 0.2, 73.6, 9.2, 8.6, [([(titles[i], True, NAVY)], 30, 'c', 0)], anchor='middle', name='pipe')
    text(BX[i], 82.9, 9.6, 4.6, [([(subs[i], False, GREY)], 24, 'c', 0)], name='pipe-sub')
    if i < 2:
        box(BX[i] + 9.95, 77.1, 1.55, 1.6, fill=NAVY, shape=MSO_SHAPE.RIGHT_ARROW)
box(4.2, 88.4, 34.9, 20.0, fill='FFFFFF', line='BEC2C7')
pic(A / 'risk_tab_en.png', 4.8, 89.2, h=18.4)
text(29.0, 89.6, 9.6, 18, [
    ([('Figure 2. Risk settings tab', True, NAVY)], 24, 'l', 0),
    ('Changing a class score (0–10) or dragging the order recalculates site risk and collection ranking at once.', 22, 'l', 12),
    ('Five presets, e.g. fishing gear or microplastics. (Labels translated for this poster; the interface is in Korean.)', 22, 'l', 12),
], name='fig2')

# ── Results ──
RX = 44.6
text(RX, 56.5, 34.8, 1.3, [('Table 1. Off-the-shelf model vs. our model (same 300 validation images)', 24, 'l', 0)], name='table1')
CW, CX = [7.7, 15.6, 11.5], [RX, RX + 7.7, RX + 23.3]
for j, t in enumerate(['Method', 'Detections', 'Accuracy']):
    box(CX[j], 58.3, CW[j], 2.5, fill='E2E9EE', line='BEC2C7')
    text(CX[j], 58.3, CW[j], 2.5, [([(t, True, TXT)], 28, 'c', 0)], anchor='middle')
rows = [('No training', '(YOLOE-26l, text prompts)', 'det_yoloe_en.jpg', '0.182', '0.123', GREY),
        ('Ours', '(YOLO26l, fine-tuned)', 'det_ours_en.jpg', '0.729', '0.562', NAVY)]
for i, (a, sub, img, m50, m95, col) in enumerate(rows):
    y = 60.8 + i * 10.6
    for j in range(3):
        box(CX[j], y, CW[j], 10.6, fill='F0F5F9' if j == 0 else 'FFFFFF', line='BEC2C7')
    text(CX[0] + 0.2, y, CW[0] - 0.4, 10.6, [([(a, True, TXT)], 28, 'c', 0), ([(sub, False, GREY)], 20, 'c', 6)], anchor='middle', name='row')
    pic(A / img, CX[1] + 0.15, y + 0.2, w=15.3)
    text(CX[2] + 0.3, y, CW[2] - 0.6, 10.6, [
        ([('mAP50', False, GREY)], 22, 'c', 0), ([(m50, True, col)], 60, 'c', 0),
        ([('mAP50-95', False, GREY)], 22, 'c', 10), ([(m95, True, col)], 60, 'c', 0)], anchor='middle', name='score')
text(RX, 82.3, 34.8, 1.2, [('Figure 3. Detections on the same photo (confidence ≥ 0.25; an example with a large gap)', 22, 'l', 0)], name='fig3')
text(RX, 84.3, 34.8, 13.0, [
    (B('Test  ', '24 unseen sessions, 33,973 images: mAP50 0.701, mAP50-95 0.561'), 28, 'l', 0),
    (B('Model choice  ', 'picked on validation over YOLO26m (test 0.675 / 0.531)'), 28, 'l', 10),
    (B('Strong classes  ', 'metal 0.90, glass 0.85, plastic buoy 0.84 (AP50)'), 28, 'l', 10),
    (B('Weak classes  ', 'rope 0.45, styrofoam box 0.45'), 28, 'l', 10),
    (B('Overseas beaches  ', 'class-agnostic AP50 0.65–0.69 on nadir drone images'), 28, 'l', 10),
], name='results')
cols = [('Limitations', ['Only 47 training capture sessions', 'Weak on thin objects (rope, net)', 'No GPS in the data; map is illustrative', 'Video demo is simulated from still photos']),
        ('Future work', ['Data: new capture sessions with GPS', 'GPU: larger model, 1280 px input', 'Time: longer training, tuning', 'Validate tracking on real drone video'])]
for i, (title, items) in enumerate(cols):
    x = RX + i * 17.6
    box(x, 97.9, 17.2, 13.2, fill='FFFFFF', line='BEC2C7', shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    text(x + 0.7, 98.5, 15.8, 12.2, [([(title, True, NAVY)], 30, 'l', 0)] + [(b(t), 24, 'l', 10) for t in items], name=title)

out = ROOT / 'docs/Poster_ForMaster_EN.pptx'
prs.save(out)
canvas.save(A / 'preview_en.png')
print('saved:', out)
