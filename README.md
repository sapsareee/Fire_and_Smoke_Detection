# EV Fire and Smoke Detection

이 프로젝트는 학습된 YOLO 모델을 사용해 전기차 화재 영상 또는 이미지에서 `fire`, `smoke` 객체를 감지하기 위한 예제입니다.

주요 실행 파일은 `detect_ev_fire.py`입니다. 기본 설정으로 실행하면 `weights/best.pt` 모델을 불러와 `ev_fire_video.mp4` 영상을 분석하고, 감지 결과가 표시된 영상을 `runs/detect_ev_fire/` 아래에 저장합니다.

## 구성

- `detect_ev_fire.py`: 화재/연기 감지 실행 스크립트
- `detect_ev_fire_realtime.py`: Intel RealSense 카메라 실시간 감지 스크립트
- `weights/best.pt`: 감지에 사용하는 YOLO 모델 가중치
- `ev_fire_video.mp4`: 기본 입력 영상
- `requirements.txt`: 필요한 Python 패키지 목록
- `setup_venv.sh`: 가상환경 생성 및 패키지 설치 스크립트

## 환경 설정

프로젝트 폴더에서 가상환경을 만들고 필요한 패키지를 설치합니다.

```bash
cd fire_and_smoke_detection_ws
./setup_venv.sh
. .venv/bin/activate
```

CPU 환경에서는 PyTorch CPU 버전이 설치되며, 실행 시 `--device cpu` 옵션을 사용하면 됩니다.

## 실행 방법

기본 영상으로 감지를 실행합니다.

```bash
python detect_ev_fire.py --device cpu
```

기본값은 다음과 같습니다.

- 모델 가중치: `weights/best.pt`
- 입력 영상: `ev_fire_video.mp4`
- 결과 저장 위치: `runs/detect_ev_fire/`

실행이 끝나면 감지 박스가 그려진 결과 영상이 `runs/detect_ev_fire/` 폴더에 저장됩니다.

## RealSense 실시간 실행

Intel RealSense 카메라를 연결한 뒤 다음 명령으로 실시간 화재/연기 감지를 실행합니다.

```bash
python detect_ev_fire_realtime.py --device cpu
```

기본 컬러 스트림 설정은 `640x480`, `30 FPS`입니다. 필요하면 다음처럼 변경할 수 있습니다.

```bash
python detect_ev_fire_realtime.py --width 1280 --height 720 --fps 30 --device cpu
```

미리보기 창에서 `q` 또는 `Esc`를 누르면 종료됩니다.

## 다른 입력 사용

다른 영상이나 이미지 파일을 사용하려면 `--source` 옵션을 지정합니다.

```bash
python detect_ev_fire.py --source path/to/video.mp4 --device cpu
```

웹캠을 사용하려면 다음처럼 실행할 수 있습니다.

```bash
python detect_ev_fire.py --source 0 --device cpu
```

## 자주 쓰는 옵션

감지 신뢰도 기준을 변경합니다.

```bash
python detect_ev_fire.py --conf 0.4 --device cpu
```

IoU 기준을 변경합니다.

```bash
python detect_ev_fire.py --iou 0.6 --device cpu
```

감지 결과를 YOLO 라벨 파일로 함께 저장합니다.

```bash
python detect_ev_fire.py --save-txt --save-conf --device cpu
```

실행 중 결과 화면을 띄웁니다. GUI 환경에서만 정상 동작합니다.

```bash
python detect_ev_fire.py --show --device cpu
```

## 참고

`weights/best.pt` 모델을 처음 불러올 때 `dill` 패키지가 필요하다는 경고가 나올 수 있습니다. Ultralytics가 자동으로 설치할 수 있지만, 미리 설치하려면 다음 명령을 사용하면 됩니다.

```bash
pip install dill
```
