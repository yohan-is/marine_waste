import json, os, sys, collections
OUT="/sessions/funny-gracious-gauss/mnt/outputs2/agg"; os.makedirs(OUT, exist_ok=True)
files = json.load(open("/sessions/funny-gracious-gauss/mnt/outputs2/filelist2.json"))
i0, i1 = int(sys.argv[1]), int(sys.argv[2])
recs = []
for path, cat, grp in files[i0:i1]:
    try:
        with open(path, encoding='utf-8') as fh: d = json.load(fh)
    except Exception:
        continue
    shapes = d.get("shapes", []) or []
    area = 0.0; cls = collections.Counter(); org = collections.Counter(); st = collections.Counter()
    for s in shapes:
        cls[s.get("label")] += 1
        org[s.get("origin") or "NA"] += 1
        stype = s.get("shape_type"); st[stype] += 1
        pts = s.get("points") or []
        if stype == "rectangle" and len(pts) == 2:
            (x1,y1),(x2,y2) = pts
            area += abs(x2-x1) * abs(y2-y1)
        elif len(pts) >= 3:
            a = 0.0
            for k in range(len(pts)):
                x1,y1 = pts[k]; x2,y2 = pts[(k+1) % len(pts)]
                a += x1*y2 - x2*y1
            area += abs(a) / 2
    recs.append({
        "cat": cat, "grp": grp, "f": os.path.basename(d.get("imagePath") or ""),
        "w": d.get("imageWidth"), "h": d.get("imageHeight"),
        "date": d.get("date"), "time": d.get("time"), "dev": d.get("device"),
        "cam": d.get("camera"), "alt": d.get("altitude"),
        "lat": d.get("lat"), "lon": d.get("lon"), "gtype": d.get("gtype"),
        "n": len(shapes), "area": area, "cls": dict(cls), "origins": dict(org), "st": dict(st),
        "path": path,
    })
json.dump(recs, open(f"{OUT}/shard_{i0}_{i1}.json", "w"), ensure_ascii=False)
print("done", i0, i1, len(recs))
