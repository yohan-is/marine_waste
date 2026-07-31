# -*- coding: utf-8 -*-
import json
BASE="/sessions/funny-gracious-gauss/mnt/outputs2"
P=f"{BASE}/dashboard_data2.json"
d=json.load(open(P,encoding='utf-8'))

OFF_COAST={'Glass':120912,'Metal':290598,'Net':24075,'PET_Bottle':576247,
 'Plastic_Buoy':100633,'Plastic_Buoy_China':22805,'Plastic_ETC':265922,
 'Rope':121245,'Styrofoam_Box':15523,'Styrofoam_Buoy':86515,'Styrofoam_Piece':151767}
OFF_FLOAT={'Glass':13742,'Metal':21918,'Net':19149,'PET_Bottle':41287,
 'Plastic_Buoy':107386,'Plastic_Buoy_China':6017,'Plastic_ETC':10656,
 'Rope':34565,'Styrofoam_Box':2733,'Styrofoam_Buoy':4099,'Styrofoam_Piece':14506}
OFF_IMG={'coast_bbox':356726,'float_bbox':48120,'coast_poly':18800,'float_poly':2600,'total':426246}

tc=sum(OFF_COAST.values()); tf=sum(OFF_FLOAT.values()); tt=tc+tf
smp_c=sum(c['coast'] for c in d['classes']); smp_f=sum(c['float'] for c in d['classes'])

for c in d['classes']:
    k=c['code']
    c['off_coast']=OFF_COAST[k]; c['off_float']=OFF_FLOAT[k]
    c['off_n']=OFF_COAST[k]+OFF_FLOAT[k]
    c['off_pct']=round(c['off_n']/tt*100,2)
    c['off_coast_pct']=round(OFF_COAST[k]/tc*100,2)
    c['off_float_pct']=round(OFF_FLOAT[k]/tf*100,2)
    c['smp_coast_pct']=round(c['coast']/smp_c*100,2) if smp_c else 0
    c['smp_float_pct']=round(c['float']/smp_f*100,2) if smp_f else 0
    c['dev_coast']=round(c['smp_coast_pct']-c['off_coast_pct'],2)
    c['dev_float']=round(c['smp_float_pct']-c['off_float_pct'],2)

mat_map={}
for c in d['classes']: mat_map.setdefault(c['mat'],{'route':c['route'],'codes':[]})['codes'].append(c)
off_mat=[]
for m,v in mat_map.items():
    n=sum(c['off_n'] for c in v['codes'])
    ry=sum(c['off_n'] for c in v['codes'] if c['recy']==1)
    off_mat.append({'mat':m,'route':v['route'],'n':n,'pct':round(n/tt*100,1),
                    'recy_rate':round(ry/n*100,1),'classes':[c['ko'] for c in v['codes']]})
off_mat.sort(key=lambda x:-x['n'])

BR={}
for c in d['classes']:
    br='물질 재활용' if c['recy']==1 else ('소각·최종처리' if c['mat']=='스티로폼 파편' else '선별·전문처리')
    BR[br]=BR.get(br,0)+c['off_n']
off_branch=[{'name':k,'n':v,'pct':round(v/tt*100,1)} for k,v in sorted(BR.items(),key=lambda x:-x[1])]

off_recy=sum(c['off_n'] for c in d['classes'] if c['recy']==1)
off_haz=sum(c['off_n'] for c in d['classes'] if c['haz']=='high')

d['official']={
 'doc':'데이터설명서.pdf p.2 데이터셋 통계 (구축 규모 및 분포)',
 'images':OFF_IMG, 'coast_obj':tc, 'float_obj':tf, 'total_obj':tt,
 'recycle_rate':round(off_recy/tt*100,1), 'hazard_rate':round(off_haz/tt*100,1),
 'materials':off_mat, 'branch':off_branch,
 'coast_top':{'total':tc,'rows':sorted(
    [{'code':c['code'],'ko':c['ko'],'n':c['off_coast'],'pct':c['off_coast_pct'],'smp':c['smp_coast_pct'],'dev':c['dev_coast']}
     for c in d['classes']],key=lambda x:-x['n'])[:6]},
 'float_top':{'total':tf,'rows':sorted(
    [{'code':c['code'],'ko':c['ko'],'n':c['off_float'],'pct':c['off_float_pct'],'smp':c['smp_float_pct'],'dev':c['dev_float']}
     for c in d['classes']],key=lambda x:-x['n'])[:6]},
}

coast_img_s, coast_img_t = 15933, OFF_IMG['coast_bbox']
float_img_s, float_img_t = 15539, OFF_IMG['float_bbox']
d['coverage']={
 'coast_img':{'s':coast_img_s,'t':coast_img_t,'p':round(coast_img_s/coast_img_t*100,1)},
 'float_img':{'s':float_img_s,'t':float_img_t,'p':round(float_img_s/float_img_t*100,1)},
 'all_img':{'s':coast_img_s+float_img_s,'t':coast_img_t+float_img_t,
            'p':round((coast_img_s+float_img_s)/(coast_img_t+float_img_t)*100,1)},
 'coast_obj':{'s':smp_c,'t':tc,'p':round(smp_c/tc*100,1)},
 'float_obj':{'s':smp_f,'t':tf,'p':round(smp_f/tf*100,1)},
 'max_dev_coast':max(abs(c['dev_coast']) for c in d['classes']),
 'max_dev_float':max(abs(c['dev_float']) for c in d['classes']),
}
d['limits']=[
 ['좌표 결측','설명서상 lat·lon은 필수(Y) 항목이나 보유 라벨 31,472건 전부 null. 원본 JPG의 EXIF·XMP에도 GPS 없음(표본 120장 전수 확인).'],
 ['표본 범위',f"보유분은 바운딩박스 전체 404,846장 중 {d['coverage']['all_img']['s']:,}장({d['coverage']['all_img']['p']}%). 해안 {d['coverage']['coast_img']['p']}% / 부유 {d['coverage']['float_img']['p']}%."],
 ['표본 대표성',f"해안·부유 모두 클래스 구성비가 공식 통계 대비 최대 {max(d['coverage']['max_dev_coast'],d['coverage']['max_dev_float'])}%p 이내로 안정적입니다 (해안 최대 {d['coverage']['max_dev_coast']}%p, 부유 최대 {d['coverage']['max_dev_float']}%p). 표본 기반 지표를 전체 추정에 활용 가능합니다."],
 ['면적비 산출','탐지 면적비는 bbox 합집합 기준(PRD 8.3). 전수 재계산 비용 때문에 세션별 층화표본 6,058장(세션당 최대 110장)에서 직접 측정했습니다.'],
 ['중량 미산출','설명서·라벨에 중량·부피 근거가 없어 톤 단위 환산은 제공하지 않음 (PRD 8.3).'],
]
json.dump(d,open(P,'w',encoding='utf-8'),ensure_ascii=False,indent=1)
print('official total',tt,'coast',tc,'float',tf)
print('recycle',d['official']['recycle_rate'],'hazard',d['official']['hazard_rate'])
print('coverage',json.dumps(d['coverage'],ensure_ascii=False))
print('branch',off_branch)
