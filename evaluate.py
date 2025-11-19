import json
import re
import glob
import os
from datetime import datetime
from typing import Any, Dict, List, Tuple
from inference import load_vllm_model, generate_response_vllm

# Constants
QA_FILE_PATH = '/workspace/mcd_rag_qa_ko_stt_typos_1000.jsonl'

def _strip_backslashes(value: Any) -> Any:
    if isinstance(value, str):
        return value.replace('\\', '')
    return value

def _safe_json_parse(value: Any) -> Any:
    value = _strip_backslashes(value)
    if not isinstance(value, str):
        return value

    for parser in (lambda v: json.loads(v), lambda v: json.loads(json.loads(v))):
        try:
            return parser(value)
        except (TypeError, json.JSONDecodeError, ValueError):
            continue
    return value

def calculate_score(expected_answer, model_response) -> Tuple[int, Dict[str, Any]]:
    """정답과 모델응답을 비교하여 점수 계산 (0-100)"""
    details: Dict[str, Any] = {}
    score = 0

    expected_answer = _safe_json_parse(expected_answer)
    model_response = _safe_json_parse(model_response)

    def extract_total_price(text):
        if isinstance(text, dict) and '합계' in text:
            return str(text['합계'])
        if isinstance(text, str) and '합계:' in text:
            return text.split('합계:')[-1].strip().split('원')[0].strip()
        return None

    expected_total = extract_total_price(expected_answer)
    model_total = extract_total_price(model_response)
    details['total_match'] = expected_total == model_total

    if details['total_match']:
        score += 40
    elif expected_total and model_total:
        try:
            exp_val = int(str(expected_total).replace('원', '').replace(',', ''))
            mod_val = int(str(model_total).replace('원', '').replace(',', ''))
            if exp_val > 0:
                diff_percent = abs(exp_val - mod_val) / exp_val * 100
                if diff_percent < 5:
                    score += 35
                elif diff_percent < 10:
                    score += 30
                elif diff_percent < 20:
                    score += 20
        except (TypeError, ValueError):
            pass

    def count_menu_items(text):
        if isinstance(text, dict) and 'items' in text:
            items = text['items']
            return len(items) if isinstance(items, list) else 0
        if isinstance(text, str):
            return text.count('메뉴:') + text.count('"메뉴":')
        return 0

    expected_menus = count_menu_items(expected_answer)
    model_menus = count_menu_items(model_response)
    details['menu_count'] = {'expected': expected_menus, 'model': model_menus}

    if expected_menus == model_menus:
        score += 35
    else:
        diff = abs(expected_menus - model_menus)
        if diff == 1:
            score += 20
        elif diff == 2:
            score += 10

    def check_format(text):
        if isinstance(text, dict):
            if '합계' in text and 'items' in text:
                return 'json'
        if isinstance(text, str):
            if all(req in text for req in ['메뉴:', '구성:', '수량:', '단가:', '합계:']):
                return 'text'
        return None

    expected_format = check_format(expected_answer)
    model_format = check_format(model_response)

    if expected_format and model_format == expected_format:
        score += 15
    elif expected_format and model_format:
        score += 10

    def text_similarity(text1, text2):
        if isinstance(text1, dict):
            text1 = json.dumps(text1, ensure_ascii=False)
        if isinstance(text2, dict):
            text2 = json.dumps(text2, ensure_ascii=False)

        if not isinstance(text1, str) or not isinstance(text2, str):
            return 0.0

        norm1 = text1.replace(' ', '').replace('\n', '').lower()
        norm2 = text2.replace(' ', '').replace('\n', '').lower()

        if norm1 == norm2:
            return 1.0

        matches = sum(1 for c1, c2 in zip(norm1, norm2) if c1 == c2)
        return matches / max(len(norm1), len(norm2)) if max(len(norm1), len(norm2)) > 0 else 0.0

    similarity = text_similarity(expected_answer, model_response)
    if similarity >= 0.8:
        score += 10
    elif similarity >= 0.5:
        score += 5

    details['similarity'] = similarity

    return min(score, 100), details

def compare_qa_response(llm, question, expected_answer):
    try:
        model_response = generate_response_vllm(llm, question)
    except Exception as exc:
        error_message = f"응답 생성 실패: {exc}"
        return {
            'question': question,
            'expected_answer': expected_answer,
            'model_response': '',
            'score': 0,
            'details': {'error': error_message},
        }

    cleaned_response = model_response.replace('\"', '"') if isinstance(model_response, str) else model_response
    if isinstance(cleaned_response, str) and cleaned_response.startswith('"') and cleaned_response.endswith('"'):
        cleaned_response = cleaned_response[1:-1]

    try:
        score, details = calculate_score(expected_answer, cleaned_response)
    except Exception as exc:
        score, details = 0, {'error': f'점수 계산 실패: {exc}'}

    return {
        'question': question,
        'expected_answer': expected_answer,
        'model_response': cleaned_response,
        'score': score,
        'details': details,
    }

def parse_json_response(response: str) -> Dict:
    """JSON 응답 파싱"""
    if response is None:
        return {}
    if isinstance(response, dict):
        return response

    if not isinstance(response, str):
        response = str(response)

    try:
        if '\"' in response:
            response = response.replace('\"', '"')

        json_match = re.search(r'\{.*\}', response, re.DOTALL)
        if json_match:
            json_str = json_match.group()
            return json.loads(json_str)

        return json.loads(response)
    except json.JSONDecodeError as exc:
        print(f'JSON 파싱 실패: {exc}')
        print(f'원본: {response[:100]}...')
        return {}

def extract_menu_items(data: Dict) -> List[Dict]:
    """메뉴 항목 추출"""
    items: List[Dict] = []
    if not isinstance(data, dict):
        return items

    raw_items = data.get('items', [])
    if not isinstance(raw_items, list):
        return items

    for item in raw_items:
        if not isinstance(item, dict):
            continue
        items.append(
            {
                '메뉴': item.get('메뉴', ''),
                '가격': item.get('가격', 0),
                '수량': item.get('수량', 0),
            }
        )
    return items

def calculate_f1_score_qa(expected_str: str, predicted_str: str) -> Tuple[float, float, float]:
    """QA 결과 기반 F1 스코어 계산"""
    try:
        expected_data = parse_json_response(expected_str)
        predicted_data = parse_json_response(predicted_str)

        expected_items = extract_menu_items(expected_data)
        predicted_items = extract_menu_items(predicted_data)

        if not expected_items:
            return 0.0, 0.0, 0.0

        expected_keys = [(item['메뉴'], item['가격']) for item in expected_items]
        predicted_keys = [(item['메뉴'], item['가격']) for item in predicted_items]

        tp = len(set(expected_keys) & set(predicted_keys))
        fp = len(predicted_keys) - tp
        fn = len(expected_keys) - tp

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        return precision, recall, f1
    except Exception as exc:
        print(f'F1 계산 오류: {exc}')
        return 0.0, 0.0, 0.0

def main():
    llm = load_vllm_model()
    if llm is None:
        print("LLM 로드 실패. 평가를 중단합니다.")
        return

    qa_data = []
    try:
        with open(QA_FILE_PATH, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    qa_data.append(json.loads(line))
        print(f'로드된 QA 데이터: {len(qa_data)}개')
    except FileNotFoundError:
        print(f"QA 데이터 파일을 찾을 수 없습니다: {QA_FILE_PATH}")
        return

    evaluation_results = []
    for i, qa in enumerate(qa_data[:100]):
        question = qa.get('question', '')
        answer = qa.get('answer')
        print(f'[{i + 1}/100] 평가 중...')
        print(f'질문: {question}')

        result = compare_qa_response(llm, question, answer)
        evaluation_results.append(result)

        print(f'점수: {result.get("score", 0)}/100')
        response_preview = str(result.get('model_response', ''))
        print(f'모델 응답: {response_preview[:100]}...')
        if 'error' in result.get('details', {}):
            print(f"오류: {result['details']['error']}")
        print()

    if evaluation_results:
        scores = [r.get('score', 0) for r in evaluation_results if isinstance(r.get('score'), (int, float))]
        avg_score = sum(scores) / len(scores) if scores else 0
        print('평가 완료!')
        print(f'평균 점수: {avg_score:.2f}/100')

        # 평가 결과 저장
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_file = f'qa_evaluation_results_{timestamp}.json'
        
        summary = {
            'timestamp': timestamp,
            'total_samples': len(evaluation_results),
            'average_score': avg_score,
            'max_score': max(scores) if scores else 0,
            'min_score': min(scores) if scores else 0,
            'results': evaluation_results
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        
        print(f'\n평가 결과 저장됨: {output_file}')

        # F1 Score 계산 및 출력
        precisions = []
        recalls = []
        f1_scores = []

        for result in evaluation_results:
            expected = result.get('expected_answer', '')
            predicted = result.get('model_response', '')
            precision, recall, f1 = calculate_f1_score_qa(expected, predicted)
            precisions.append(precision)
            recalls.append(recall)
            f1_scores.append(f1)

        avg_precision = sum(precisions) / len(precisions) if precisions else 0.0
        avg_recall = sum(recalls) / len(recalls) if recalls else 0.0
        avg_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0.0

        print("\n" + "=" * 60)
        print("F1 평가 결과")
        print("=" * 60)
        print(f'평균 Precision: {avg_precision:.4f}')
        print(f'평균 Recall: {avg_recall:.4f}')
        print(f'평균 F1-Score: {avg_f1:.4f}')
        print("=" * 60)

if __name__ == "__main__":
    main()
