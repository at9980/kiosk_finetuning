# Qwen Fine-Tuning Project

이 프로젝트는 Qwen/Qwen3-8B 모델을 파인튜닝하고, vLLM을 사용하여 추론하며, 성능을 평가하기 위한 스크립트 모음입니다.
한국 맥도날드 매장용 장바구니 빌더를 목표로 학습되었습니다.

## 구성 요소

- `train.py`: 모델 학습 및 Hugging Face Hub 업로드 스크립트
- `inference.py`: vLLM을 이용한 추론 스크립트
- `serve.py`: LangServe를 이용한 API 서버 스크립트
- `evaluate.py`: QA 데이터셋을 이용한 모델 성능 평가 스크립트
- `requirements.txt`: 필요한 파이썬 패키지 목록

## 설치 방법

1.  이 저장소를 클론합니다.
2.  필요한 패키지를 설치합니다.

```bash
pip install -r requirements.txt
```

## 사용 방법

### 1. 모델 학습 (Training)

`train.py` 스크립트를 실행하여 모델을 파인튜닝합니다.
이 스크립트는 데이터를 로드하고, Qwen 모델을 LoRA로 파인튜닝한 후, Hugging Face Hub에 업로드합니다.

**주의:** `HF_TOKEN` 환경 변수가 설정되어 있어야 합니다.

```bash
export HF_TOKEN="your_hugging_face_token"
python train.py
```

### 2. 추론 (Inference)

`inference.py` 스크립트를 사용하여 학습된 모델로 추론을 수행할 수 있습니다.
vLLM을 사용하여 빠른 추론을 지원합니다.

```bash
python inference.py
```

스크립트 내의 `user_input` 변수를 수정하여 다른 질문을 테스트할 수 있습니다.

### 3. 평가 (Evaluation)

`evaluate.py` 스크립트를 사용하여 모델의 성능을 평가합니다.
QA 데이터셋(`mcd_rag_qa_ko_stt_typos_1000.jsonl`)을 사용하여 F1 Score 등을 계산합니다.

```bash
python evaluate.py
```

평가 결과는 JSON 파일로 저장됩니다.

### 4. API 서버 실행 (LangServe)

`serve.py` 스크립트를 실행하여 LangServe 기반의 API 서버를 시작합니다.

```bash
python serve.py
```

서버가 실행되면 다음 주소에서 API 문서를 확인할 수 있습니다:
- Swagger UI: `http://localhost:8000/docs`
- API Endpoint: `http://localhost:8000/qwen/invoke`

## 데이터셋

- 학습 데이터: `/workspace/mcd_rag_qa_ko_stt_typos_10000.jsonl`
- 평가 데이터: `/workspace/mcd_rag_qa_ko_stt_typos_1000.jsonl`

(경로는 환경에 맞게 스크립트 내에서 수정이 필요할 수 있습니다.)

## 모델 정보

- Base Model: Qwen/Qwen3-8B
- Target Repo: atm77777/qwen10000-8b
