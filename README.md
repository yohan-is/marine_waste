# Marine Waste MVP

## 데이터 준비

```powershell
python scripts/prepare_detection.py
```

결과는 `data/processed/detection/`에 생성된다. 정상 부표 ignore 박스가 있는
깨끗한 해상 이미지는 일반 YOLO 학습에서 음성으로 오인되지 않도록 제외한다.

해안쓰레기 데이터는 라벨 형식을 확인한 뒤 같은 매니페스트에 추가한다.

## Colab GPU 학습

```powershell
python scripts/prepare_detection.py --colab-bundle
```

VS Code의 Google Colab 확장에서 `train_colab.ipynb`를 열고 GPU 서버를 선택한다.
`data/processed/colab_detection` 폴더를 우클릭해 Colab에 업로드한 뒤 노트북을 실행한다.

## V3 Fold1 예선 모델 → 대시보드

Fold1 체크포인트는 `models/marine_waste_v3_fold1_best.pt`에 둔다.

```powershell
pip install ultralytics
python scripts/predict_to_schema.py
```

테스트 444장을 추론하고 confidence 25 이상 탐지만 후처리하여
`dashboard/index.html`과 `dashboard/deploy/index.html`을 갱신한다.

## 영상 업로드 대시보드

```powershell
python scripts/dashboard_server.py
```

브라우저에서 `http://127.0.0.1:8000`을 열면 입력 전용 페이지가 나온다. 분석이
끝나면 결과 대시보드(`/index.html`)로 자동 이동한다. 초기 KPI는 모두 0이며 업로드
후 Fold1 모델 출력으로 갱신된다. 이미지·영상은 한 번에 최대 20개(합계 500MB)이며,
영상은 기본 1초당 1프레임, 영상별 최대 300프레임을 분석한다.
촬영일시·장비·고도와 선택 입력한 현장명·위경도는 결과 JSON과 지도에 반영된다.
