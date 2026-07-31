import json, os, glob
ROOT="/sessions/funny-gracious-gauss/mnt/2026 K-DS hakerton/data/해안 오염물질 데이터/01. 학습 데이터/01. 라벨링 데이터"
FLOAT = os.path.join(ROOT, "01. 부유쓰레기(Bbox)")
COAST = os.path.join(ROOT, "02. 해안쓰레기(Bbox)")
out=[]
for cat, base in [("float",FLOAT), ("coast",COAST)]:
    for grp in sorted(os.listdir(base)):
        gp = os.path.join(base, grp)
        if not os.path.isdir(gp): continue
        for f in glob.glob(os.path.join(gp, "*.json")):
            out.append([f, cat, grp])
print("total", len(out))
print("float", sum(1 for x in out if x[1]=="float"))
print("coast", sum(1 for x in out if x[1]=="coast"))
json.dump(out, open("/sessions/funny-gracious-gauss/mnt/outputs2/filelist2.json","w"), ensure_ascii=False)
