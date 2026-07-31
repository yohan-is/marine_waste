import json, os, sys
OUT="/sessions/funny-gracious-gauss/mnt/outputs2/agg_u"; os.makedirs(OUT,exist_ok=True)
files=json.load(open("/sessions/funny-gracious-gauss/mnt/outputs2/samplelist2.json"))
i0,i1=int(sys.argv[1]),int(sys.argv[2])
def union_area(rects):
    if not rects: return 0.0
    xs=sorted({x for r in rects for x in (r[0],r[2])}); tot=0.0
    for k in range(len(xs)-1):
        x0,x1=xs[k],xs[k+1]; w=x1-x0
        if w<=0: continue
        iv=sorted((r[1],r[3]) for r in rects if r[0]<=x0 and r[2]>=x1)
        cy=-1e18; h=0.0
        for a,b in iv:
            if b<=cy: continue
            a=max(a,cy); h+=b-a; cy=b
        tot+=w*h
    return tot
out=[]
for f in files[i0:i1]:
    try:
        with open(f,encoding='utf-8') as fh: d=json.load(fh)
    except Exception: out.append(0.0); continue
    rects=[]
    for s in d.get("shapes") or []:
        p=s.get("points") or []
        if len(p)==2:
            (x1,y1),(x2,y2)=p; rects.append((min(x1,x2),min(y1,y2),max(x1,x2),max(y1,y2)))
        elif len(p)>=3:
            xs=[q[0] for q in p]; ys=[q[1] for q in p]
            rects.append((min(xs),min(ys),max(xs),max(ys)))
    out.append(round(union_area(rects),1))
json.dump(out,open(f"{OUT}/u_{i0}_{i1}.json","w"))
print("done",i0,i1,len(out))
