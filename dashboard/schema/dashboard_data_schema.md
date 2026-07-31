# 대시보드 입력 스펙 — `dashboard_data.json`

`marine_debris_dashboard.html`이 실제로 읽어들이는 파일은 이 JSON 하나뿐입니다.
HTML 안에 `const D = __DATA__;`로 통째로 박혀 있고, 모든 탭·표·그래프·지도가
여기서 값을 꺼내 씁니다. 지금은 `dashboard/scripts/build_data.py` +
`add_official.py`가 라벨 데이터를 읽어 이 파일을 자동 생성하지만, **모델이든 다른
파이프라인이든 이 스키마대로 JSON을 만들어 template.html에 삽입하면 대시보드는
그대로 동작합니다.** 앞서 드린 `model_output_schema.md`가 "원재료"라면, 이 문서는
대시보드가 실제로 소비하는 "완제품" 스펙입니다.

**17개 최상위 키가 전부 필요합니다.** template.html이 방어 코드 없이 `D.official`,
`D.coverage` 등을 바로 참조하기 때문에, 하나라도 빠지면 그 탭이 깨집니다.

---

## 최상위 키 목록

| 키 | 용도 |
|---|---|
| `meta` | 헤더 요약 문구, 출처 표기 |
| `kpi` | 상단 KPI 카드 6개 |
| `classes` | 01·02·통합현황 탭의 클래스별 표·막대그래프 (11종) |
| `coast_top`, `float_top` | 01 탭 "상위 클래스" 막대 |
| `materials` | 02 탭 재질별 표 |
| `branch` | 02 탭 자원순환 시나리오 3단 막대 |
| `sites` | 03 탭 지도 마커 + 우선순위 표 (권역 단위) |
| `hist` | 통합현황 "이미지당 객체 수" 막대 |
| `months` | 통합현황 "촬영 시기" 막대 |
| `origins`, `gtypes`, `devices`, `alt` | 통합현황 하단 3분할 패널 |
| `official` | 공식 전체 통계 (표본과 별도) |
| `coverage` | 표본이 전체 대비 몇 %인지 |
| `limits` | 상단 "데이터 제약" 배너에 표시되는 항목 |

---

## 1. `meta`

```json
{
  "source": "설명 문구 (헤더에 그대로 노출)",
  "images": 31472,
  "objects": 165859,
  "period": "2021-07 ~ 2021-10",
  "note": "지도 하단 안내문에 쓰이는 자유 텍스트"
}
```

## 2. `kpi`

```json
{
  "images": 31472,
  "objects": 165859,
  "classes": 11,
  "obj_per_img": 5.27,
  "recycle_rate": 78.6,
  "hazard_rate": 32.2,
  "area_ratio": 9.33,
  "area_ratio_method": "산출 방식 설명 (KPI 카드 하단 회색 텍스트)",
  "sessions": 97
}
```

## 3. `classes[]` — 클래스당 1개 원소, 11개 고정

```json
{
  "code": "PET_Bottle",
  "ko": "PET병",
  "n": 38612,          // 표본 객체 수
  "pct": 23.28,         // 표본 구성비 (%)
  "recy": 1,             // 0 또는 1
  "haz": "low",          // "high" | "mid" | "low"
  "mat": "PET·플라스틱 용기",
  "route": "물질 재활용",
  "coast": 26214,        // 표본 중 해안 데이터셋 건수
  "float": 12398,        // 표본 중 부유 데이터셋 건수
  "off_coast": 576247,   // 공식 전체 해안 건수
  "off_float": 41287,    // 공식 전체 부유 건수
  "off_n": 617534,       // 공식 전체 합계
  "off_pct": 30.09,
  "off_coast_pct": 32.44,
  "off_float_pct": 14.96,
  "smp_coast_pct": 33.46,
  "smp_float_pct": 14.17,
  "dev_coast": 1.02,     // smp_coast_pct − off_coast_pct
  "dev_float": -0.79
}
```

`code`는 반드시 `Glass, Metal, Net, PET_Bottle, Plastic_Buoy, Plastic_Buoy_China,
Plastic_ETC, Rope, Styrofoam_Box, Styrofoam_Buoy, Styrofoam_Piece` 11개여야 정렬·매트릭스
로직(02 탭)이 정상 동작합니다.

## 4. `coast_top`, `float_top`

```json
{
  "total": 1776242,
  "rows": [
    { "code": "PET_Bottle", "ko": "PET병", "n": 576247, "pct": 32.44, "smp": 33.46, "dev": 1.02 }
    // 상위 6개
  ]
}
```

## 5. `materials[]` — 재질 계열 단위 (보통 8개)

```json
{
  "mat": "PET·플라스틱 용기",
  "route": "물질 재활용",
  "n": 617534,
  "recy_n": 617534,
  "classes": ["PET병"],
  "pct": 30.1,
  "recy_rate": 100.0
}
```

## 6. `branch[]` — 자원순환 분기, 최대 3개

```json
[
  { "name": "물질 재활용", "n": 1686993, "pct": 82.2 },
  { "name": "선별·전문처리", "n": 199034, "pct": 9.7 },
  { "name": "소각·최종처리", "n": 166273, "pct": 8.1 }
]
```

## 7. `sites[]` — 03 탭 권역(수거 후보 지점), 몇 개든 가능

```json
{
  "id": "SN-01",
  "region": "신안 임자·증도",
  "lat": 35.1104, "lon": 126.0846,
  "demo": true,          // true=시연 좌표, false=입력·원본 실좌표
  "date": "2021-10-06",
  "device": "Phantom4Pro",
  "gtype": "자갈",
  "origin": "해안",
  "cat": "coast",
  "imgs": 238, "obj": 1266,
  "dens": 5.32,          // 이미지당 객체 수 (원 크기)
  "ratio": 13.87,        // 탐지 면적비 (%)
  "ratio_n": 110,        // 면적비 계산에 쓴 표본 수
  "score": 77.3,         // 우선순위 점수 0~100 (색 농도)
  "pollution": 46.9, "haz": 100.0, "recyS": 84.8, "fresh": 92.6,
  "recy_pct": 89.2,
  "eta": "D+1",
  "top": [{ "ko": "금속류", "n": 887 }],   // 상위 3개
  "cls": { "금속류": 887, "밧줄": 120 }     // 전체 클래스 분포
}
```

`lat`/`lon`을 실좌표로 채우고 `demo`를 `false`로 설정하면 지도가 실좌표 배지를
표시합니다. "실좌표 CSV 적용" 기능으로 브라우저에서 좌표와 `demo` 상태를 바꿀 수도
있습니다.

## 8. `hist[]`, `months[]`

```json
"hist": [{ "b": "1-2", "n": 764 }, { "b": "3-5", "n": 21438 }, ...],
"months": [{ "m": "2021-07", "n": 12 }, { "m": "2021-08", "n": 2020 }, ...]
```

## 9. `origins[]`, `gtypes[]`, `devices[]`, `alt[]`

```json
"origins": [{ "k": "해안", "n": 85477, "pct": 51.5 }],
"gtypes":  [{ "k": "모래", "n": 13021 }],
"devices": [{ "k": "Phantom4Pro", "n": 14323 }],   // 상위 6개
"alt":     [{ "k": "0-5m", "n": 12000 }, { "k": "5-10m", "n": 8000 },
            { "k": "10-20m", "n": 5000 }, { "k": "20m+", "n": 1000 }]  // 정확히 4구간
```

## 10. `official`

```json
{
  "doc": "출처 문구",
  "images": { "coast_bbox": 356726, "float_bbox": 48120, "coast_poly": 18800, "float_poly": 2600, "total": 426246 },
  "coast_obj": 1776242, "float_obj": 276058, "total_obj": 2052300,
  "recycle_rate": 82.2, "hazard_rate": 31.5,
  "materials": [ /* materials[]와 동일 구조, 공식 전체 기준 */ ],
  "branch": [ /* branch[]와 동일 구조, 공식 전체 기준 */ ],
  "coast_top": { "total": 1776242, "rows": [ /* coast_top과 동일 구조 */ ] },
  "float_top": { "total": 276058, "rows": [ /* float_top과 동일 구조 */ ] }
}
```

## 11. `coverage`

```json
{
  "coast_img": { "s": 15933, "t": 356726, "p": 4.5 },
  "float_img": { "s": 15539, "t": 48120, "p": 32.3 },
  "all_img":   { "s": 31472, "t": 404846, "p": 7.8 },
  "coast_obj": { "s": 78347, "t": 1776242, "p": 4.4 },
  "float_obj": { "s": 87512, "t": 276058, "p": 31.7 },
  "max_dev_coast": 1.25, "max_dev_float": 0.79
}
```
`s`=표본(sample), `t`=전체(total), `p`=비율(%). `max_dev_*`는 KPI 카드와
01 탭 "표본 편차" 문구의 임계값(2%p) 판정에 쓰입니다.

## 12. `limits[]` — `[제목, 설명]` 튜플 배열, 상단 배너에 그대로 나열

```json
[
  ["좌표 결측", "설명 텍스트..."],
  ["표본 범위", "설명 텍스트..."]
]
```

---

## 최소 입력으로 줄이고 싶다면

지금 구조는 "표본 vs 공식 전체 통계"를 나란히 보여주는 게 핵심 설계라
`official`/`coverage`가 없으면 여러 탭이 깨집니다. 모델이 항상 새 데이터를
실시간으로 밀어 넣는 라이브 대시보드로 바꾸고 싶다면:

1. `official`은 데이터설명서 공식 통계처럼 고정값이면 계속 재사용 가능 (모델 출력과 무관)
2. `coverage`/`limits`는 표본 크기가 바뀔 때마다 재계산이 필요 — 지금은 이 부분도
   `add_official.py`가 자동 계산
3. `classes[].n`, `sites[]`, `hist`, `months` 등 표본 실측치만 모델 출력에서 갱신하면 됨

즉 실무적으로는 **모델 출력을 직접 이 JSON 형식으로 짜맞추기보다, 지금처럼
`build_data.py`/`add_official.py` 파이프라인의 입력(`records.json`)만 모델
출력으로 갈아끼우는 쪽이 훨씬 적은 작업**입니다. 이 파일 스펙은 "최종적으로
무엇이 만들어져야 하는가"를 검증하는 용도로 보시면 됩니다.
