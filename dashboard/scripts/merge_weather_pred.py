# -*- coding: utf-8 -*-
"""
predict_debris_density.ipynb의 예측 결과를 dashboard_data.json의 sites[]에 병합한다.

predict_debris_density.ipynb 10번 섹션 "아직 구현 안 한 것"에 남아있던 작업.
weather_density_pred.json(실측)이 있으면 그걸 쓰고, 없으면 _SYNTHETIC판으로
대체하되 반드시 그 사실을 남긴다 — 대시보드 쪽에서 실측/합성을 구분 없이
보여주면 안 되기 때문이다.

이 스크립트는 우선순위 점수(score) 공식은 건드리지 않는다. weather_risk를
그 공식에 반영할지는 predict_debris_density.ipynb가 이미 명시한 대로 별도
정책 결정이 필요한 사안이라 데이터 병합만 한다.
"""
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DASHBOARD_DATA = PROJECT_ROOT / "dashboard" / "dashboard_data.json"
FEATURES_DIR = PROJECT_ROOT / "data" / "features"
REAL_PRED = FEATURES_DIR / "weather_density_pred.json"
SYNTHETIC_PRED = FEATURES_DIR / "weather_density_pred_SYNTHETIC.json"

MERGE_FIELDS = ["dens_pred", "weather_risk", "wind_onshore",
                 "wind_speed_mean", "wave_sig_mean", "match_confidence"]


def main():
    if REAL_PRED.exists():
        pred_path = REAL_PRED
    elif SYNTHETIC_PRED.exists():
        pred_path = SYNTHETIC_PRED
        print("[경고] 실측 예측 파일이 없어 SYNTHETIC판을 씁니다 — "
              "predict_debris_density.ipynb를 실측 데이터로 재실행하세요.")
    else:
        print("[안내] 예측 결과 파일이 없습니다 — predict_debris_density.ipynb를 먼저 실행하세요.")
        return

    with open(pred_path, encoding="utf-8") as f:
        pred = json.load(f)
    with open(DASHBOARD_DATA, encoding="utf-8") as f:
        dash = json.load(f)

    pred_by_site = {(s["id"], s["date"], s["region"]): s for s in pred["sites"]}

    merged = 0
    for site in dash["sites"]:
        p = pred_by_site.get((site["id"], site["date"], site["region"]))
        if not p:
            continue
        for field in MERGE_FIELDS:
            if field in p:
                site[field] = p[field]
        site["weather_is_synthetic"] = bool(pred["meta"]["is_synthetic"])
        merged += 1

    dash["meta"]["weather_pred"] = {
        "source": pred_path.name,
        "is_synthetic": bool(pred["meta"]["is_synthetic"]),
        "model": pred["meta"]["model"],
        "metrics": pred["meta"]["metrics"],
        "n_samples": pred["meta"]["n_samples"],
        "caveat": ("합성 데이터 기반 데모 값입니다. 실제 예측이 아닙니다."
                   if pred["meta"]["is_synthetic"] else
                   "실측 매칭 기반이지만 R²가 낮아(참고: metrics.R2) 설명력이 "
                   "제한적입니다 — 우선순위 결정의 단독 근거로 쓰지 마세요."),
    }

    with open(DASHBOARD_DATA, "w", encoding="utf-8") as f:
        json.dump(dash, f, ensure_ascii=False, indent=1)

    print(f"병합 완료: {merged}/{len(dash['sites'])}개 사이트")
    print(f"사용한 예측 파일: {pred_path} (is_synthetic={pred['meta']['is_synthetic']})")
    print(f"모델: {pred['meta']['model']}, MAE={pred['meta']['metrics']['MAE']}, "
          f"R2={pred['meta']['metrics']['R2']}")
    print(f"저장: {DASHBOARD_DATA}")


if __name__ == "__main__":
    main()
