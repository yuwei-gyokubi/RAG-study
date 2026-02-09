from openai import OpenAI
from typing import List, Generator, Union, Any, Dict, Optional, MutableMapping
import logging
import requests

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def generate_answer(
    question: str, 
    context_chunks: List[str], 
    api_key: str = None, 
    model: str = "openai/gpt-4o-mini", 
    temperature: float = 0.3,
    provider: str = "openrouter",
    system_prompt: str = None,
    stream: bool = False,
    include_thought: bool = False,
    prompt_capture: Optional[MutableMapping[str, str]] = None
) -> Union[str, Generator[str, None, None]]:
    """回答生成インターフェース（Prompt Inspector / CoT対応）"""
    if provider == "openrouter":
        base_url = "https://openrouter.ai/api/v1"
        final_api_key = api_key
    elif provider == "ollama":
        base_url = "http://localhost:11434/v1"
        final_api_key = "ollama" 
    elif provider == "gemini":
        base_url = None
        final_api_key = api_key
    else:
        raise ValueError(f"Unknown provider: {provider}")

    context_text = "\n\n---\n\n".join(context_chunks)
    
    if not system_prompt:
        system_prompt = "あなたは RAG 学習システムの役立つアシスタントです。提供された【コンテキスト】（Context）のみを使用して、ユーザーの質問に答えてください。"
    
    if include_thought:
        system_prompt += "\n重要: 最終的な回答の前に、必ず自問自答やおこなった推論の過程を <thought>タグで囲んで出力してください。"

    user_prompt = f"【コンテキスト】:\n{context_text}\n\n【質問】:\n{question}"

    prompt_data = {
        "system": system_prompt,
        "user": user_prompt,
        "full": f"{system_prompt}\n\n{user_prompt}"
    }
    if prompt_capture is not None:
        prompt_capture.clear()
        prompt_capture.update(prompt_data)

    if provider == "gemini":
        from google import genai
        client = genai.Client(api_key=final_api_key)
        combined_prompt = f"{system_prompt.strip()}\n\n{user_prompt.strip()}"

        def _extract_text(resp):
            if hasattr(resp, "text"):
                return resp.text
            try:
                return "".join(p.text for p in resp.candidates[0].content.parts)
            except Exception:
                return ""

        if stream:
            stream_resp = client.models.generate_content_stream(model=model, contents=combined_prompt, config={"temperature": temperature})
            def gen():
                for chunk in stream_resp:
                    t = _extract_text(chunk)
                    if t: yield t
            return gen()
        else:
            resp = client.models.generate_content(model=model, contents=combined_prompt, config={"temperature": temperature})
            return _extract_text(resp)

    req_timeout = 120.0 if provider == "ollama" else 30.0
    client = OpenAI(api_key=final_api_key, base_url=base_url)
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
        temperature=temperature,
        stream=stream,
        timeout=req_timeout
    )
    
    if stream:
        def stream_gen():
            for chunk in response:
                content = chunk.choices[0].delta.content
                if content:
                    yield content
        return stream_gen()

    content = response.choices[0].message.content
    return (content or "").strip()


def calculate_confidence(distance: float, metric: str = "cosine") -> float:
    """距離尺度ごとに 0.0-1.0 の信頼度へ正規化する。"""
    try:
        d = float(distance)
    except Exception:
        return 0.0

    if metric == "cosine":
        conf = 1.0 - (d / 2.0)
    elif metric == "l2":
        conf = 1.0 / (1.0 + max(d, 0.0))
    elif metric == "ip":
        conf = (d + 1.0) / 2.0
    else:
        conf = 0.0
    return max(0.0, min(1.0, conf))

def estimate_usage(text: str) -> Dict[str, Any]:
    """トークン使用量とコストの簡易推定"""
    char_count = len(text)
    est_tokens = int(char_count / 1.2)
    est_cost = (est_tokens / 1_000_000) * 0.15
    return {
        "characters": char_count,
        "tokens": est_tokens,
        "cost_usd": est_cost
    }

def rerank_documents(
    question: str, 
    context_chunks: List[str], 
    api_key: str = None, 
    model: str = "openai/gpt-4o-mini", 
    provider: str = "openrouter"
) -> Dict[str, Any]:
    """LLMによる再構成（比較用にオリジナルも返す）"""
    if not context_chunks:
        return {"original": [], "reranked": []}
    
    system_prompt = "あなたは RAG システムのリランカーです。関連性の高い内容を抽出し、最適化したコンテキストを再構成してください。"
    result = generate_answer(
        question=question,
        context_chunks=context_chunks,
        api_key=api_key,
        model=model,
        provider=provider,
        system_prompt=system_prompt,
    )
    return {
        "original": context_chunks,
        "reranked": [result]
    }

def get_ollama_models(base_url: str = "http://localhost:11434") -> List[str]:
    """Ollamaモデル一覧取得"""
    try:
        response = requests.get(f"{base_url}/api/tags", timeout=5)
        response.raise_for_status()
        return [m["name"] for m in response.json().get("models", [])]
    except Exception as e:
        logger.warning(f"Ollama fetch error: {e}")
        return []
