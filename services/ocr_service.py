import base64
import hashlib
import logging
import time
from typing import Optional
import requests

logger = logging.getLogger(__name__)

FALLBACK_ON_TIMEOUT = "(OCR タイムアウト・スキップ)"
FALLBACK_ON_ERROR = "(OCR エラー・スキップ)"

# DeepSeek-OCR 公式推奨。Ollama は画像を images 引数で渡すためプロンプトは指示のみ
DEFAULT_OCR_PROMPT = "Free OCR."

_OCR_CACHE = {}

def _hash_bytes(data: bytes) -> str:
    """バイトデータのハッシュ計算"""
    return hashlib.sha256(data).hexdigest()

def describe_image_with_ollama(
    image_bytes: bytes,
    model: str = "deepseek-ocr:latest",
    base_url: str = "http://localhost:11434",
    prompt: Optional[str] = None,
    timeout: float = 180.0,
    use_cache: bool = True,
    max_retries: int = 2,
) -> str:
    """Ollamaによる画像解析(OCR/説明生成)。タイムアウト時はリトライし、失敗時はフォールバックを返して処理を継続。"""
    if not image_bytes:
        return ""

    cache_key = f"{model}:{_hash_bytes(image_bytes)}"
    if use_cache and cache_key in _OCR_CACHE:
        return _OCR_CACHE[cache_key]

    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": prompt or DEFAULT_OCR_PROMPT,
                "images": [base64.b64encode(image_bytes).decode("utf-8")]
            }
        ],
        "stream": False
    }
    url = f"{base_url.rstrip('/')}/api/chat"
    last_err = None
    for attempt in range(max_retries + 1):
        try:
            response = requests.post(url, json=payload, timeout=timeout)
            response.raise_for_status()
            text = (response.json().get("message", {}).get("content") or "").strip()
            if use_cache:
                _OCR_CACHE[cache_key] = text
            return text
        except (requests.exceptions.Timeout, requests.exceptions.ReadTimeout) as e:
            last_err = e
            if attempt < max_retries:
                delay = 2 * (attempt + 1)
                logger.warning("OCR タイムアウト、リトライ %d/%d: %s", attempt + 1, max_retries + 1, str(e)[:80])
                time.sleep(delay)
            else:
                logger.warning("OCR 最終失敗（タイムアウト）: %s", str(e)[:100])
                return FALLBACK_ON_TIMEOUT
        except requests.exceptions.HTTPError as e:
            last_err = e
            if e.response is not None and e.response.status_code in (404, 500, 502, 503):
                logger.warning("OCR HTTP %s、フォールバックで継続: %s", e.response.status_code, str(e)[:100])
                return FALLBACK_ON_ERROR
            if attempt < max_retries:
                delay = 2 * (attempt + 1)
                logger.warning("OCR HTTP エラー、リトライ %d/%d: %s", attempt + 1, max_retries + 1, str(e)[:80])
                time.sleep(delay)
            else:
                logger.warning("OCR 最終失敗（HTTP）: %s", str(e)[:100])
                return FALLBACK_ON_ERROR
        except Exception as e:
            last_err = e
            if attempt < max_retries:
                delay = 2 * (attempt + 1)
                logger.warning("OCR エラー、リトライ %d/%d: %s", attempt + 1, max_retries + 1, str(e)[:80])
                time.sleep(delay)
            else:
                logger.warning("OCR 最終失敗: %s", str(e)[:100])
                return FALLBACK_ON_ERROR
    return FALLBACK_ON_TIMEOUT
