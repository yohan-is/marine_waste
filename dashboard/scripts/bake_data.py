# -*- coding: utf-8 -*-
"""
dashboard_data.json을 template.html의 `const D = __DATA__;` 자리에 구워 넣어
dashboard/deploy/index.html을 다시 만든다.

template.html과 index.html은 그 한 줄만 다르다(직접 diff로 확인됨) — 데이터를
갱신할 때마다(좌표 목업 재생성, 예측 결과 병합 등) 이 스크립트를 실행해야
실제 배포 파일에 반영된다.
"""
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = PROJECT_ROOT / "dashboard" / "scripts" / "template.html"
DASHBOARD_DATA = PROJECT_ROOT / "dashboard" / "dashboard_data.json"
OUTPUTS = [
    PROJECT_ROOT / "dashboard" / "index.html",
    PROJECT_ROOT / "dashboard" / "marine_debris_dashboard.html",
    PROJECT_ROOT / "dashboard" / "deploy" / "index.html",
]

PLACEHOLDER = "const D = __DATA__;"


def main():
    with open(DASHBOARD_DATA, encoding="utf-8") as f:
        data = json.load(f)
    tpl = TEMPLATE.read_text(encoding="utf-8")

    if PLACEHOLDER not in tpl:
        raise SystemExit(f"[오류] template.html에 '{PLACEHOLDER}'가 없습니다 — 템플릿이 바뀌었는지 확인하세요.")

    baked = tpl.replace(PLACEHOLDER, f"const D = {json.dumps(data, ensure_ascii=False, separators=(',', ':'))};")
    for path in OUTPUTS:
        path.write_text(baked, encoding="utf-8")
    print(f"저장: {len(OUTPUTS)}개 대시보드 ({len(baked):,}자, 사이트 {len(data['sites'])}개)")


if __name__ == "__main__":
    main()
