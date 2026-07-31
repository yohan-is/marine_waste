# 지능형 해양쓰레기 관리시스템 · 결과 열람용 대시보드

정적 대시보드 파일입니다. 이미지·영상 분석은 모델 API와 함께 실행할 때 동작합니다.

## 배포

### A. 드래그 앤 드롭 (가장 간단)
1. https://vercel.com/new 접속
2. 이 `deploy` 폴더를 통째로 드래그
3. Deploy 클릭

### B. CLI
```bash
npm i -g vercel
cd deploy
vercel          # 프리뷰
vercel --prod   # 프로덕션
```

## 구성
- `index.html` — 대시보드 (데이터 인라인, 외부 의존성은 Leaflet CDN + OSM 타일뿐)
- `upload.html` — 이미지·영상 분석 입력 화면
- `real_coords_template.csv` — 본선 실좌표 적용용 템플릿 (`site_id,lat,lon`)
- `vercel.json` — 정적 서빙 설정

## 주의
- 지도 타일과 Leaflet은 CDN에서 로드됩니다. 오프라인 환경에서는 좌표 그리드로 자동 폴백합니다.
- 권역 좌표는 시연용입니다. 상세는 대시보드 상단 데이터 제약 배너 참조.
- 새 파일을 분석하려면 저장소 루트에서 `python scripts/dashboard_server.py`를 실행하고 `http://127.0.0.1:8000`으로 접속합니다.
