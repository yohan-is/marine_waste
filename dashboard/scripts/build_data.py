# -*- coding: utf-8 -*-
import json, collections, statistics, hashlib, os

BASE = "/sessions/funny-gracious-gauss/mnt/outputs2"
recs = json.load(open(f"{BASE}/records2.json"))

KO = {
 "Glass":"유리류","Metal":"금속류","Net":"폐그물·통발","PET_Bottle":"PET병",
 "Plastic_Buoy":"플라스틱 부표","Plastic_Buoy_China":"중국기인 부표",
 "Plastic_ETC":"기타 플라스틱","Rope":"밧줄","Styrofoam_Box":"스티로폼 상자",
 "Styrofoam_Buoy":"스티로폼 부표","Styrofoam_Piece":"스티로폼 파편",
}
RECY = {"PET_Bottle":1,"Metal":1,"Glass":1,"Plastic_Buoy":1,"Plastic_Buoy_China":1,
        "Plastic_ETC":1,"Styrofoam_Box":1,"Styrofoam_Buoy":1,
        "Net":0,"Rope":0,"Styrofoam_Piece":0}
HAZ = {"Glass":"high","Metal":"high","Net":"high","Rope":"high",
       "Plastic_Buoy":"mid","Plastic_Buoy_China":"mid","Styrofoam_Buoy":"mid","Styrofoam_Box":"mid",
       "PET_Bottle":"low","Plastic_ETC":"low","Styrofoam_Piece":"low"}
HAZW = {"high":1.0,"mid":0.5,"low":0.15}
MAT = {
 "PET_Bottle":("PET·플라스틱 용기","물질 재활용"),
 "Plastic_ETC":("기타 플라스틱","물질 재활용"),
 "Plastic_Buoy":("플라스틱 부표","재생 PE·PP 펠릿"),
 "Plastic_Buoy_China":("플라스틱 부표","재생 PE·PP 펠릿"),
 "Styrofoam_Buoy":("스티로폼 부표·상자","감용·재생원료(EPS)"),
 "Styrofoam_Box":("스티로폼 부표·상자","감용·재생원료(EPS)"),
 "Styrofoam_Piece":("스티로폼 파편","전문처리·소각"),
 "Net":("폐어망·밧줄","재생 나일론·PP 펠릿"),
 "Rope":("폐어망·밧줄","재생 나일론·PP 펠릿"),
 "Metal":("금속·어구 부속","고철 재자원화"),
 "Glass":("유리류","컬렛 재자원화"),
}
ORIGIN_KO = {"coast":"해안","fishing":"어업","aquafarm":"양식장","foreign":"국외기인","NA":"미지정","none":"미지정"}
GT_KO = {"sand":"모래","gravel":"자갈","mud":"갯벌","Blue":"해수면","Brown":"혼탁수면"}

tot_img = len(recs)
cls_all = collections.Counter()
cls_by_ds = {"coast":collections.Counter(),"float":collections.Counter()}
per_img_n=[]
mon = collections.Counter(); org = collections.Counter()
gt = collections.Counter(); dev = collections.Counter(); alt_band=collections.Counter()
for r in recs:
    ds = r["cat"]
    per_img_n.append(r["n"])
    for k,v in r["cls"].items():
        cls_all[k]+=v; cls_by_ds[ds][k]+=v
    for k,v in r["origins"].items(): org[k]+=v
    if r["date"]: mon[str(r["date"])[:7]]+=1
    gt[r["gtype"]]+=1; dev[r["dev"]]+=1
    a = r["alt"] or 0
    band = "0-5m" if a<=5 else "5-10m" if a<=10 else "10-20m" if a<=20 else "20m+"
    alt_band[band]+=1

tot_obj = sum(cls_all.values())
recy_y = sum(v for k,v in cls_all.items() if RECY[k]==1)
haz_high = sum(v for k,v in cls_all.items() if HAZ[k]=="high")

UN=json.load(open(f"{BASE}/union_by_session2.json"))
g_u=sum(v["u"] for v in UN.values()); g_px=sum(v["px"] for v in UN.values())

kpi = {
 "images": tot_img,
 "objects": tot_obj,
 "classes": len(cls_all),
 "obj_per_img": round(tot_obj/tot_img,2),
 "recycle_rate": round(recy_y/tot_obj*100,1),
 "hazard_rate": round(haz_high/tot_obj*100,1),
 "area_ratio": round(g_u/g_px*100,2),
 "area_ratio_method":"bbox 합집합 · 세션 층화표본 6,058장 실측",
 "sessions": 0,
}

cls_rows=[]
for k,v in cls_all.most_common():
    cls_rows.append({
      "code":k,"ko":KO[k],"n":v,"pct":round(v/tot_obj*100,2),
      "recy":RECY[k],"haz":HAZ[k],
      "mat":MAT[k][0],"route":MAT[k][1],
      "coast":cls_by_ds["coast"][k],"float":cls_by_ds["float"][k],
    })

def top_table(counter, limit=6):
    t=sum(counter.values()) or 1
    return {"total":t,"rows":[{"code":k,"ko":KO[k],"n":v,"pct":round(v/t*100,1)}
            for k,v in counter.most_common(limit)]}

mat_agg = collections.OrderedDict()
for k,v in cls_all.items():
    m,route = MAT[k]
    d = mat_agg.setdefault(m, {"mat":m,"route":route,"n":0,"recy_n":0,"classes":[]})
    d["n"]+=v
    if RECY[k]==1: d["recy_n"]+=v
    d["classes"].append(KO[k])
mat_rows=[]
for d in mat_agg.values():
    d["pct"]=round(d["n"]/tot_obj*100,1)
    d["recy_rate"]=round(d["recy_n"]/d["n"]*100,1)
    mat_rows.append(d)
mat_rows.sort(key=lambda x:-x["n"])

BRANCH = {"물질 재활용":"물질 재활용","재생 PE·PP 펠릿":"물질 재활용",
 "감용·재생원료(EPS)":"물질 재활용","재생 나일론·PP 펠릿":"물질 재활용",
 "고철 재자원화":"물질 재활용","컬렛 재자원화":"물질 재활용",
 "전문처리·소각":"소각·최종처리"}
branch = collections.Counter()
for k,v in cls_all.items():
    br = BRANCH[MAT[k][1]]
    if RECY[k]==0 and br=="물질 재활용": br="선별·전문처리"
    branch[br]+=v
branch_rows=[{"name":k,"n":v,"pct":round(v/tot_obj*100,1)} for k,v in branch.most_common()]

sess = collections.defaultdict(lambda:{"imgs":0,"obj":0,"area":0.0,"px":0.0,
        "cls":collections.Counter(),"gt":collections.Counter(),"org":collections.Counter(),
        "dev":collections.Counter(),"dates":set(),"alts":[],"cat":collections.Counter()})
for r in recs:
    key=(str(r["date"]), r["dev"] or "NA", r["gtype"] or "NA")
    s=sess[key]
    w,h=r["w"] or 1200, r["h"] or 800
    s["imgs"]+=1; s["obj"]+=r["n"]; s["area"]+=r["area"]; s["px"]+=w*h
    for k,v in r["cls"].items(): s["cls"][k]+=v
    s["gt"][r["gtype"]]+=1
    for k,v in r["origins"].items(): s["org"][k]+=v
    s["dev"][r["dev"]]+=1; s["dates"].add(str(r["date"])); s["cat"][r["cat"]]+=1
kpi["sessions"]=len(sess)

REGIONS = [
 ("신안 임자·증도", 35.0724, 126.0812),
 ("진도 조도면",    34.3441, 126.1338),
 ("완도 노화·보길", 34.2372, 126.6103),
 ("여수 금오도",    34.5296, 127.7714),
 ("고흥 나로도",    34.4713, 127.4864),
 ("영광 법성포",    35.3527, 126.4405),
 ("무안 해제반도",  35.1256, 126.3211),
 ("목포 삼학·율도", 34.7847, 126.3762),
 ("장흥 회진",      34.4381, 126.9034),
 ("해남 땅끝",      34.2985, 126.5211),
 ("보성 벌교",      34.7645, 127.3402),
 ("강진 마량",      34.3592, 126.8221),
]

items=[]
for key,s in sess.items():
    if s["imgs"] < 20:
        continue
    _u=UN.get(str(list(key)))
    d_ratio = (_u["u"]/_u["px"]) if (_u and _u["px"]) else (s["area"]/s["px"] if s["px"] else 0)
    s["_usamp"] = _u["n"] if _u else 0
    dens = s["obj"]/s["imgs"]
    haz = sum(HAZW[HAZ[k]]*v for k,v in s["cls"].items())/max(s["obj"],1)
    recy = sum(v for k,v in s["cls"].items() if RECY[k]==1)/max(s["obj"],1)
    items.append({"key":key,"s":s,"dens":dens,"ratio":d_ratio,"haz":haz,"recy":recy})

def norm(vals):
    lo,hi=min(vals),max(vals)
    return lambda x: 0.0 if hi==lo else (x-lo)/(hi-lo)
n_d=norm([i["dens"] for i in items]); n_r=norm([i["ratio"] for i in items])
n_h=norm([i["haz"] for i in items]);  n_y=norm([i["recy"] for i in items])
dts=[max(i["s"]["dates"]) for i in items]
n_t=norm([int(d.replace("-","")) for d in dts])

for i in items:
    pollution = 0.5*n_d(i["dens"]) + 0.5*n_r(i["ratio"])
    i["score"] = round((pollution*0.35 + n_h(i["haz"])*0.30 + n_y(i["recy"])*0.20
                        + n_t(int(max(i["s"]["dates"]).replace("-",""))) *0.15)*100, 1)
    i["pollution"]=round(pollution*100,1)
    i["haz_s"]=round(n_h(i["haz"])*100,1)
    i["recy_s"]=round(n_y(i["recy"])*100,1)
    i["fresh_s"]=round(n_t(int(max(i["s"]["dates"]).replace("-",""))) *100,1)
items.sort(key=lambda x:-x["score"])

sites=[]
for idx,i in enumerate(items):
    reg = REGIONS[idx % len(REGIONS)]
    jitter = int(hashlib.md5(str(i["key"]).encode()).hexdigest()[:6],16)
    lat = reg[1] + ((jitter%1000)/1000-0.5)*0.09
    lon = reg[2] + ((jitter//1000%1000)/1000-0.5)*0.09
    s=i["s"]
    topcls = s["cls"].most_common(3)
    eta = "D+1" if i["score"]>=75 else "D+3" if i["score"]>=55 else "D+5" if i["score"]>=40 else "D+7"
    sites.append({
      "id": f"SN-{idx+1:02d}", "region": reg[0],
      "lat": round(lat,4), "lon": round(lon,4),
      "date": max(s["dates"]), "device": s["dev"].most_common(1)[0][0],
      "gtype": GT_KO.get(s["gt"].most_common(1)[0][0], s["gt"].most_common(1)[0][0]),
      "origin": ORIGIN_KO.get(s["org"].most_common(1)[0][0],"-"),
      "cat": s["cat"].most_common(1)[0][0],
      "imgs": s["imgs"], "obj": s["obj"],
      "dens": round(i["dens"],2), "ratio": round(i["ratio"]*100,2), "ratio_n": s.get("_usamp",0),
      "score": i["score"], "pollution": i["pollution"],
      "haz": i["haz_s"], "recyS": i["recy_s"], "fresh": i["fresh_s"],
      "recy_pct": round(sum(v for k,v in s["cls"].items() if RECY[k]==1)/max(s["obj"],1)*100,1),
      "eta": eta,
      "top": [{"ko":KO[k],"n":v} for k,v in topcls],
      "cls": {KO[k]:v for k,v in s["cls"].most_common()},
    })

hb = collections.Counter()
for n in per_img_n:
    b = "1-2" if n<=2 else "3-5" if n<=5 else "6-10" if n<=10 else "11-20" if n<=20 else "21+"
    hb[b]+=1
order=["1-2","3-5","6-10","11-20","21+"]
hist=[{"b":b,"n":hb.get(b,0)} for b in order]

data = {
 "meta": {
   "source":"AI Hub 해안 오염물질 데이터 (해안쓰레기 Bbox + 부유쓰레기 Bbox · 전체 학습 라벨링 데이터 TL1/TL2)",
   "images": tot_img, "objects": tot_obj,
   "period": f"{min(mon)} ~ {max(mon)}",
   "note":"원본 라벨에 lat/lon 값이 없어 권역 좌표는 촬영 세션(날짜·기체·배경)을 전남 연안 권역에 매핑한 시연용 좌표입니다.",
 },
 "kpi": kpi,
 "classes": cls_rows,
 "coast_top": top_table(cls_by_ds["coast"]),
 "float_top": top_table(cls_by_ds["float"]),
 "materials": mat_rows,
 "branch": branch_rows,
 "sites": sites,
 "hist": hist,
 "months": [{"m":k,"n":v} for k,v in sorted(mon.items())],
 "origins": [{"k":ORIGIN_KO.get(k,k),"n":v,"pct":round(v/sum(org.values())*100,1)} for k,v in org.most_common()],
 "gtypes": [{"k":GT_KO.get(k,k),"n":v} for k,v in gt.most_common()],
 "devices": [{"k":k,"n":v} for k,v in dev.most_common(6)],
 "alt": [{"k":k,"n":alt_band.get(k,0)} for k in ["0-5m","5-10m","10-20m","20m+"]],
}
json.dump(data, open(f"{BASE}/dashboard_data2.json","w"), ensure_ascii=False, indent=1)
print("sites",len(sites),"sessions",len(sess))
print("kpi",kpi)
print("branch",branch_rows)
print("mat",[ (m['mat'],m['n'],m['recy_rate']) for m in mat_rows])
print("top sites",[(s['id'],s['region'],s['score'],s['dens'],s['imgs']) for s in sites[:8]])
print("hist",hist)
