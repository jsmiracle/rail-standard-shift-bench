# 빠른 시작

[English](QUICKSTART.md) · [README](README.ko.md)

## 1. 공개한 수치를 다시 계산하기 (GPU 없이, 1분 안쪽)

Python 3.9 이상만 있으면 됩니다(표준 라이브러리만 씀).

```bash
git clone https://github.com/jsmiracle/rail-standard-shift-bench.git
cd rail-standard-shift-bench
python checker/reproduce.py          # P3, 마지막 줄: RESULT: REPRODUCED
python p4/checker/reproduce_p4.py    # P4
python p5/checker/reproduce_p5.py    # P5
python p6/checker/reproduce_p6.py    # P6
```

넷 모두 종료 코드 0이면 README와 결과 요약의 모든 수치가 공개한 문항별 기록에서 그대로 다시 나온 것입니다.

## 2. 내 모델을 P3 평가 세트로 채점하기

1. `data/items.jsonl`의 프롬프트를 모델에 넣습니다(항목 90개 × 프롬프트 V0·V1).
2. 답을 한 줄씩 `outputs/raw/<모델 이름>/V1.jsonl`에 씁니다: `{"item_id": "P3-C-R-06-01-250b", "output": "<모델의 답>"}`
3. 채점합니다: `python checker/score.py --raw outputs/raw --out my_scores.json`

## 3. 공개한 모델 실행을 다시 돌리기 (NVIDIA GPU 필요)

먼저 CUDA 판에 맞는 PyTorch를 설치한 뒤 `pip install -r run/requirements.txt`를 실행합니다. 처음 실행 때 모델을 Hugging Face에서 내려받습니다(인터넷 필요).

- **P3**: `python run/run_models.py --model qwen3_8b`(또는 `qwen3_4b_2507`, `qwen35_2b`) → 위 2의 3번으로 채점.
- **P4~P6** (Windows, 8 GB 노트북 GPU에서 약 1~4시간): 각 폴더의 `run_package`에서 PowerShell로 실행합니다.

```powershell
cd p4\run_package
powershell -ExecutionPolicy Bypass -File .\run_all_windows.ps1 -Python C:\경로\python.exe
```

- `-Backend mock`을 붙이면 모델 없이 몇 분 안에 실행 순서만 점검합니다.
- P5·P6은 P4가 만든 지도학습 어댑터가 필요합니다(`-AdapterRoot <어댑터 폴더>`).
- 끝나면 같은 폴더에 결과 압축 파일이 생깁니다. 풀어서 그 폴더의 채점기로 채점합니다(명령은 `pN/checker/score_pN.py` 맨 위의 Usage).

장비와 라이브러리 판이 다르면 모델의 답 글이 공개한 것과 똑같다고 보장할 수 없습니다. 모델 리비전과 생성 설정은 각 실행 묶음의 `config/`에 고정되어 있습니다.
