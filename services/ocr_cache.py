"""OCR 解析結果の永続化キャッシュ（deepseek-ocr 等の重い処理をスキップ）"""
import hashlib
import json
import logging
import os
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

CACHE_DIR = ".ocr_cache"


def _ensure_cache_dir() -> str:
    os.makedirs(CACHE_DIR, exist_ok=True)
    return CACHE_DIR


def _cache_key(url: str, file_name: str, ocr_model: str, ocr_prompt: Optional[str],
               chunk_size: int, overlap: int) -> str:
    """キャッシュキーを生成（同じ PDF + 設定なら同一キー）"""
    prompt_str = (ocr_prompt or "").strip()
    raw = f"{url}|{file_name}|{ocr_model}|{prompt_str}|{chunk_size}|{overlap}"
    return hashlib.sha256(raw.encode()).hexdigest()


def load_cached_chunks(url: str, file_name: str, ocr_model: str, ocr_prompt: Optional[str],
                      chunk_size: int, overlap: int) -> Optional[List[Dict[str, Any]]]:
    """キャッシュからチャンクを読み込み。なければ None"""
    key = _cache_key(url, file_name, ocr_model, ocr_prompt, chunk_size, overlap)
    path = os.path.join(_ensure_cache_dir(), f"{key}.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        logger.info("OCR キャッシュヒット: %s", file_name)
        return data.get("chunks", [])
    except Exception as e:
        logger.warning("OCR キャッシュ読み込み失敗: %s", e)
        return None


def save_cached_chunks(url: str, file_name: str, ocr_model: str, ocr_prompt: Optional[str],
                       chunk_size: int, overlap: int, chunks: List[Dict[str, Any]]) -> None:
    """解析結果をキャッシュに保存"""
    key = _cache_key(url, file_name, ocr_model, ocr_prompt, chunk_size, overlap)
    path = os.path.join(_ensure_cache_dir(), f"{key}.json")
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"chunks": chunks, "file_name": file_name}, f, ensure_ascii=False)
    except Exception as e:
        logger.warning("OCR キャッシュ保存失敗: %s", e)
