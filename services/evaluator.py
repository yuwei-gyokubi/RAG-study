from .llm_service import generate_answer
from typing import Dict, Any, Optional
import re
import json
import logging

logger = logging.getLogger(__name__)

# データセット別: 日本語プロンプト（日本語・PDF型向け）
PROMPT_UNIFIED_EVALUATION_JA = """
質問、正解回答、およびRAGが生成した回答を比較し、以下の2つの指標で評価してください。

1. 類似度 (similarity): 0から5の6段階評価（5: 同じ意味、0: 全く異なる）。
2. 正確性 (correctness): 内容が正解と一致しているか（1: 一致、0: 不一致/誤りあり）。

結果は必ず以下のJSON形式でのみ出力してください。説明は不要です。
{{
  "similarity": <0-5の数字>,
  "correctness": <0または1の数字>
}}

質問: {question}
正解回答: {reference_answer}
生成された回答: {llm_answer}
"""

# データセット別: 英語プロンプト（英語テキスト型向け）
PROMPT_UNIFIED_EVALUATION_EN = """
Compare the question, reference answer, and RAG-generated answer. Evaluate using two metrics:

1. Similarity (0-5): 5 = same meaning, 0 = completely different.
2. Correctness (0/1): 1 = content matches the reference, 0 = incorrect or missing key facts.

Output ONLY the following JSON. No explanation.
{{
  "similarity": <0-5 integer>,
  "correctness": <0 or 1>
}}

Question: {question}
Reference Answer: {reference_answer}
Generated Answer: {llm_answer}
"""


def evaluate_unified(
    question: str,
    reference_answer: str,
    llm_answer: str,
    api_key: str,
    model: str = "openai/gpt-4o-mini",
    provider: str = "openrouter",
    similarity_threshold: int = 4,
    require_correctness: bool = True,
    eval_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """LLMによる一括評価実行。eval_config でデータセット別プロンプトを切り替え可能。"""
    cfg = eval_config or {}
    prompt_lang = cfg.get("prompt_lang", "ja")

    if prompt_lang == "en":
        prompt_tpl = PROMPT_UNIFIED_EVALUATION_EN
        system_prompt = "You are an expert that outputs evaluation results in JSON format only."
    else:
        prompt_tpl = PROMPT_UNIFIED_EVALUATION_JA
        system_prompt = "評価結果をJSON形式でのみ出力する専門家です。"

    prompt = prompt_tpl.format(
        question=question,
        reference_answer=reference_answer,
        llm_answer=llm_answer,
    )

    response_text = generate_answer(
        prompt,
        [],
        api_key,
        model=model,
        provider=provider,
        system_prompt=system_prompt,
    )

    try:
        import json
        json_match = re.search(r"\{.*\}", response_text, re.DOTALL)
        if json_match:
            data = json.loads(json_match.group())
            sim_score = int(data.get("similarity", 0))
            corr_score = int(data.get("correctness", 0))
        else:
            raise ValueError("JSON not found")
    except Exception as e:
        logger.warning(f"Parse error: {e}")
        sim_score = 0
        corr_score = 0

    if require_correctness:
        final_score = "O" if (sim_score >= similarity_threshold and corr_score == 1) else "X"
    else:
        final_score = "O" if (sim_score >= similarity_threshold or corr_score == 1) else "X"
    
    return {
        "question": question,
        "target_answer": reference_answer,
        "llm_answer": llm_answer,
        "similarity": sim_score,
        "correctness": corr_score,
        "score": final_score
    }
