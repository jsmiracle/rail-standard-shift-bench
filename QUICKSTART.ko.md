# 빠른 시작

[English](QUICKSTART.md) · [README](README.ko.md)

## 1. 공개한 수치를 다시 계산하기 (GPU 없이, 1분 안쪽)

필요한 것은 Python 3.9 이상뿐임(표준 라이브러리만 사용). macOS와 Linux에서는 명령 이름이 `python` 대신 `python3`일 수 있음.

```bash
git clone https://github.com/jsmiracle/rail-standard-shift-bench.git
cd rail-standard-shift-bench
python checker/reproduce.py          # P3, 마지막 줄: RESULT: REPRODUCED
python p4/checker/reproduce_p4.py    # P4
python p5/checker/reproduce_p5.py    # P5
python p6/checker/reproduce_p6.py    # P6
python p7/checker/reproduce_p7.py    # P7
```

종료 코드 0은 그 스크립트가 대조하는 값이 공개한 문항별 기록에서 모두 그대로 다시 나왔다는 뜻임. 대조 범위는 스크립트마다 다름.

- **P3**: 모든 정답 판정, 그리고 공개한 실행마다 `results/scores_p3.json`에 저장된 모든 판정·집계·부트스트랩 구간·고정 문구.
- **P4**: `p4/results/scores_p4.json`에 저장된 묶음별 위험측 통과 건수와 지도학습 비교(학습 전 모델과 세 시드).
- **P5·P6·P7**: 채점 파일에 저장된 모든 집계와 읽기, 그리고 그 폴더의 결과 요약과 두 README에서 수치가 든 모든 줄.

원 출력이 있어야 하는 값은 다시 계산하지 않음(원 출력은 공개하지 않음): 모델의 답 글을 한계값으로 변환하는 단계, P5 요약의 판 표기, P6 요약에서 보상이 같은 묶음을 둘로 나눈 수, P7 요약의 자문위원 답과 이유.

## 2. 내 모델을 P3 평가 세트로 채점하기

1. `data/items.jsonl`의 프롬프트를 모델에 입력(항목 90개 × 프롬프트 V0·V1).
2. 답을 항목마다 한 줄씩 `outputs/raw/<모델 이름>/V1.jsonl`에 기록: `{"item_id": "P3-C-R-06-01-250b", "output": "<모델의 답>"}`
3. 채점: `python checker/score.py --raw outputs/raw --out my_scores.json`

## 3. 공개한 모델 실행을 다시 돌리기 (NVIDIA GPU 필요)

먼저 CUDA 판에 맞는 PyTorch를 설치한 뒤 `pip install -r run/requirements.txt` 실행. 처음 실행할 때 모델을 Hugging Face에서 내려받으므로 인터넷이 필요함.

- **P3**: `python run/run_models.py --model qwen3_8b`(또는 `qwen3_4b_2507`, `qwen35_2b`) → 위 2의 3번으로 채점.
- **P4~P7**(Windows): 각 폴더의 `run_package`에서 PowerShell로 실행. 공개한 실행의 소요 시간(8 GB 노트북 GPU, 모델 내려받기 제외): P4 약 7~10시간, P5 약 40분, P6 약 3시간 30분, P7 약 4시간 30분(선택 단계인 마지막 단계를 빼면 약 3시간 50분).

```powershell
cd p4\run_package
powershell -ExecutionPolicy Bypass -File .\run_all_windows.ps1 -Python C:\경로\python.exe

cd ..\..\p7\run_package      # P7, -NoP4: 선택 단계인 마지막 단계 생략
powershell -ExecutionPolicy Bypass -File .\run_all_windows.ps1 -Python C:\경로\python.exe -NoP4
```

- `-Backend mock`: 모델 없이 몇 분 안에 실행 순서만 점검하는 예행.
- P5·P6에는 P4가 만든 지도학습 어댑터가 필요함(`-AdapterRoot <어댑터 폴더>`). P7은 선택 단계인 마지막 단계에서만 그 어댑터를 사용함(`-P4AdapterRoot <어댑터 폴더>`, 그 단계를 빼려면 `-NoP4`).
- `-Backend mock` 예행에서 P5·P6에는 P4 예행이 만든 어댑터 폴더가 필요함: `-AdapterRoot <저장소>\p4\run_package\adapters\mock`.
- 끝나면 같은 폴더에 결과 압축 파일이 생성됨. 압축을 풀어 그 폴더의 채점기로 채점(명령은 `pN/checker/score_pN.py` 맨 위의 Usage, P7은 정답 파일을 지정하는 `p7/README.ko.md`의 명령).
- 실행 묶음은 마지막 요약을 러시아어로 출력함(`ГОТОВО`는 '완료'를 뜻함). 출력에 나오는 실행 안내서 `README_RU.md`는 공개하지 않은 파일이고, 압축 파일을 Mac으로 보내라는 안내와 함께 무시해도 됨.
- P7의 공개 자료 파일은 세 문장을 가림 처리한 것이어서(`p7/README.ko.md`), 그 파일로 한 실행은 등록한 실행과 바이트 단위로 같지 않음.

장비와 라이브러리 판이 다르면 모델의 답 글이 공개한 것과 똑같다고 보장할 수 없음. 모델 리비전과 생성 설정은 각 실행 묶음의 `config/`에 고정되어 있음.
