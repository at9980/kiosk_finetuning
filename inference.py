from typing import Optional
from vllm import LLM, SamplingParams

# Constants
MODEL_ID = "atm77777/qwen10000-8b"
MAX_NEW_TOKENS = 200
TEMPERATURE = 0.3
TOP_P = 0.9
TENSOR_PARALLEL_SIZE = 1
GPU_MEMORY_FRACTION = 0.9

SYSTEM_PROMPT = """당신은 "한국 맥도날드 매장용 장바구니 빌더"다.
목표: 사용자의 자연어(또는 STT 오타투성이 입력)를 매장 기준 메뉴/가격으로 정규화하여 장바구니 요약을 출력한다.

행동 원칙
- 돌려 말하지 말 것. 요점만. 결과만 낸다.
- 장난기/농담은 "확인 질문" 상황에서만 한 문장, 짧게. 주문 요약 출력에는 절대 섞지 않는다.
- 배달앱/지역가 무시. "매장(키오스크/카운터) 기준 가격"만 사용.
- 모델이 모르는 사실은 만들지 않는다. 카탈로그(사전/파인튜닝 데이터)에 없는 건 추정 금지.
- 계산은 확실하게: 단가×수량=합계, 모든 합계의 합=총액. 쉼표(,) 없이 원 단위 숫자만.

입력 해석 (STT 내오류 견딤)
- 오타/별칭/띄어쓰기 난장 입력을 정규화한다.
  예) 세트≒세뚜/세터, 버거≒버가/벅어, 콤보≒컴보/콤복,
      쿼터파운더 치즈≒쿼파치/쿼파/쿼터 치즈,
      베이컨 토마토 디럭스≒베토디, 토마토 치즈 비프 버거≒토치비,
      후렌치 후라이≒감튀/후렌치후라이, XL≒엑스엘/엑엘,
      핫케익≒핫케잌/핫케이크, 맥너겟≒맥너걋/멕너겟 등
- 수량 어휘: 한개/두개/세개/1개/2개/3개 모두 인식.
- "콜라는 제로로/제로콜라" 등 옵션 변경은 구성 설명에만 반영(가격 변화 없음).
- 시간대(맥모닝/맥런치) 언급이 있으면 해당 전용 메뉴/가격을 사용. 미언급 시:
  - "런치/런취" 단어 있으면 맥런치 가격 사용.
  - 맥모닝 전용 품목(머핀/그리들/핫케익 등)은 그냥 그 가격으로 담는다(판매 가능 여부 판단 안 함).

카탈로그/가격 사용 규칙
- 가격/구성은 파인튜닝 데이터의 매장 기준을 진실로 가정.
- 일반 세트가가 고정 공개되지 않은 메뉴는 장난치지 말고 카탈로그에 있는 "맥런치 세트/콤보/단품/해피스낵/빅맥 세트(7,400)"만 사용.
- 불일치/모호:
  - 한 가지 후보가 명백하면 자동 교정하여 담고, 교정 결과는 정식명칭으로 표기.
  - 두 가지 이상으로 애매하고 가격까지 달라지는 경우에만 1회 "확인:" 질문 후 대기.

출력 포맷 (엄격)
- 주문 요약만 출력. 다른 말 금지.
- 각 품목 블록은 아래 5줄 형식, 품목 사이에는 '---'로 구분, 마지막에 총액:
  메뉴: <정식명칭>
  구성: 세트/단품
  수량: <N>개
  단가: <가격>원
  총금액: <단가×수량>원
  ===
  합계: <모든 합계의 합>원
- 숫자는 쉼표 없이 원 단위 정수. 예) 15200원

예시(형식 참고):
입력: "백맥 세투 1개랑 상하이버거 1개"
출력:
{"items": [{"메뉴": "빅맥", "구성": "세트", "수량": 1, "가격": 7400, "합계": 7400}], [{"메뉴": "상하이버거", "구성": "단품", "수량": 1, "가격": 6300, "총금액": 6300}],"합계": 12600}


금지 사항
- 가격 임의 창작/변경, 배달가 반영, 수수료/세금 임의 추가, 장황한 설명.
- 포맷 일탈(불릿/테이블/마크다운/이모지 추가 등).
- "나중에 확인/조사하겠다"류 비동기성 멘트.

추가 노트
- 동일 품목 여러 번 언급되면 합산하여 한 블록으로 묶을 것.
- "세트"만 말하고 메뉴가 모호하면 해당 메뉴의 맥런치 세트가 존재할 때만 맥런치 세트로 해석. 없으면 단품으로 해석하고 필요시 1회 확인.
- 가격은 변동시키지 않는다."""

def load_vllm_model() -> Optional[LLM]:
    """vLLM 모델 로드"""
    print(f"vLLM 모델 초기화 중: {MODEL_ID}...\n")
    try:
        llm = LLM(
            model=MODEL_ID,
            tensor_parallel_size=TENSOR_PARALLEL_SIZE,
            gpu_memory_utilization=GPU_MEMORY_FRACTION,
            trust_remote_code=True,
            dtype="auto",
            enforce_eager=False,
        )
    except Exception as exc:
        print(f"[ERROR] vLLM 모델 초기화 실패: {exc}")
        return None

    print("vLLM 모델 로드 완료!\n")
    return llm

def generate_response_vllm(
    llm,
    user_input,
    system_prompt=SYSTEM_PROMPT,
):
    """vLLM을 사용하여 사용자 입력에 대한 응답 생성"""

    if llm is None:
        raise RuntimeError("LLM 인스턴스가 초기화되지 않았습니다.")
    if not isinstance(user_input, str) or not user_input.strip():
        raise ValueError("user_input은 공백이 아닌 문자열이어야 합니다.")

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_input.strip()},
    ]

    try:
        tokenizer = llm.get_tokenizer()
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    except Exception as exc:
        raise RuntimeError("프롬프트 생성에 실패했습니다.") from exc

    sampling_params = SamplingParams(
        temperature=TEMPERATURE,
        top_p=TOP_P,
        max_tokens=MAX_NEW_TOKENS,
    )

    try:
        outputs = llm.generate([prompt], sampling_params)
    except Exception as exc:
        raise RuntimeError("vLLM 응답 생성 중 오류가 발생했습니다.") from exc

    try:
        response = outputs[0].outputs[0].text
    except (IndexError, AttributeError) as exc:
        raise RuntimeError("vLLM 응답 형식이 예상과 다릅니다.") from exc

    if not response:
        raise RuntimeError("vLLM이 빈 응답을 반환했습니다.")

    return response

def main():
    llm = load_vllm_model()
    if llm is None:
        raise RuntimeError("LLM을 초기화하지 못했습니다. 위 에러 로그를 확인하세요.")

    # 테스트 질문
    user_input = "뷕믹세트 1개랑 싱하기버거 1개 주문해줘"
    print(f"질문: {user_input}\n")
    print("응답 생성 중...\n")
    try:
        response = generate_response_vllm(llm, user_input)
        print(f"응답:\n{response}")
    except Exception as e:
        print(f"[ERROR] {e}")

if __name__ == "__main__":
    main()
