"""一括評価専用ページ（HFデータセット → OCR/テキスト → 埋め込み → RAG → LLM評価）"""
import logging
import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, List, Optional, Tuple, TypeVar

import pandas as pd
import requests
import streamlit as st

logger = logging.getLogger(__name__)
T = TypeVar("T")


def _retry_with_backoff(fn: Callable[[], T], max_attempts: int = 3, base_delay: float = 2.0) -> T:
    """指数バックオフ付きリトライ（OCR/LLM タイムアウト対策）"""
    last_err = None
    for attempt in range(max_attempts):
        try:
            return fn()
        except Exception as e:
            last_err = e
            if attempt < max_attempts - 1:
                delay = base_delay * (2 ** attempt)
                logger.warning("リトライ %d/%d: %s - %s秒後に再試行", attempt + 1, max_attempts, str(e)[:100], delay)
                time.sleep(delay)
    raise last_err

# ワーカースレッドから進捗を渡すための共有 dict（ScriptRunContext なしでも更新可能）
# abort_requested もこちらで管理（worker が session_state にアクセスできない環境対策）
_eval_progress_shared: Dict[str, Any] = {}
_eval_progress_lock = threading.Lock()


def _check_abort() -> bool:
    """共有 dict から中止フラグを取得（worker スレッドでも確実に読める）"""
    with _eval_progress_lock:
        return bool(_eval_progress_shared.get("abort_requested", False))


def _set_abort(value: bool) -> None:
    """中止フラグを共有 dict に設定"""
    with _eval_progress_lock:
        _eval_progress_shared["abort_requested"] = value
from datasets import load_dataset
from huggingface_hub import HfApi

from services import (
    add_documents_to_chroma,
    append_evaluation_results,
    calculate_confidence,
    create_csv_bytes,
    create_evaluation_batch,
    download_pdf_content,
    evaluate_unified,
    extract_and_chunk_pdf_layout,
    generate_answer,
    get_collection,
    get_existing_results_count,
    get_ollama_models,
    get_resumable_checkpoint,
    load_batch_results,
    query_chroma,
    rerank_documents,
    save_checkpoint,
    save_evaluation_batch,
    update_evaluation_batch,
)
from services.ocr_cache import load_cached_chunks, save_cached_chunks


def _check_missing_models(
    base_url: str,
    embedding_model: str,
    generation_model: str,
    judge_model: str,
    ocr_model: Optional[str],
    dataset_type: str,
) -> Tuple[bool, List[str]]:
    """
    選択されたモデルが Ollama に存在するか確認。
    Returns: (ok, missing_list) — ok=True なら全モデル揃っている
    """
    base_url = (base_url or "http://localhost:11434").rstrip("/")
    try:
        r = requests.get(f"{base_url}/api/tags", timeout=5)
        r.raise_for_status()
    except requests.RequestException as e:
        logger.warning("Ollama 接続エラー: %s", e)
        return False, [f"Ollama に接続できません ({base_url})"]

    raw = r.json().get("models", [])
    models = set()
    for m in raw:
        for k in ("name", "model"):
            if m.get(k):
                models.add(m.get(k))

    def _exists(req: str) -> bool:
        if not req:
            return True
        if req in models:
            return True
        return any(m.startswith(req + "@") or m == req for m in models)

    missing: List[str] = []
    for lbl, req in [
        ("埋め込み", embedding_model),
        ("生成", generation_model),
        ("評価", judge_model),
    ]:
        if req and not _exists(req):
            missing.append(req)
    if dataset_type == "pdf" and ocr_model and not _exists(ocr_model):
        missing.append(ocr_model)

    return (len(missing) == 0, missing)


def _ollama_host_from_base_url(base_url: str) -> str:
    """http://localhost:11434 -> localhost:11434 形式（OLLAMA_HOST 用）"""
    u = (base_url or "http://localhost:11434").strip()
    if u.startswith("http://"):
        u = u[7:]
    elif u.startswith("https://"):
        u = u[8:]
    return u.split("/")[0] or "localhost:11434"


# 利用可能なデータセット（PDF型=OCR、text型=テキスト直接埋め込み）
# eval_config: prompt_lang=ja|en, relaxed_eval_default=bool 等でデータセット別評価を切り替え
AVAILABLE_DATASETS = [
    {
        "id": "allganize/RAG-Evaluation-Dataset-JA",
        "name": "RAG-Evaluation-Dataset-JA (日本語・PDF)",
        "type": "pdf",
        "eval_config": {"prompt_lang": "ja", "relaxed_eval_default": True},
    },
    {
        "id": "llmware/rag_instruct_benchmark_tester",
        "name": "RAG Instruct Benchmark (English, 200)",
        "type": "text",
        "eval_config": {"prompt_lang": "en", "relaxed_eval_default": False},
    },
    {
        "id": "galileo-ai/ragbench|covidqa",
        "name": "RAGBench COVID-QA (English, ~1.7k)",
        "type": "text",
        "eval_config": {"prompt_lang": "en", "relaxed_eval_default": True},
    },
    {
        "id": "glaiveai/RAG-v1",
        "name": "Glaive RAG-v1 (English, 51k)",
        "type": "text",
        "eval_config": {"prompt_lang": "en", "relaxed_eval_default": True},
    },
]


def _pick_column(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    lower_map = {str(col).strip().lower(): col for col in df.columns}
    for c in candidates:
        if c.lower() in lower_map:
            return lower_map[c.lower()]
    return None


def _safe_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    return str(value).strip()


def _discover_dataset_csv_files(dataset_id: str) -> Tuple[str, str]:
    api = HfApi()
    info = api.dataset_info(dataset_id)
    csv_files = [s.rfilename for s in (info.siblings or []) if s.rfilename.lower().endswith(".csv")]
    if not csv_files:
        raise RuntimeError("CSVファイルが見つかりません。")
    doc_file = sorted(csv_files, key=lambda n: int("document" in n.lower()) * 10 + int("doc" in n.lower()) * 3, reverse=True)[0]
    qa_candidates = [f for f in csv_files if f != doc_file]
    if not qa_candidates:
        raise RuntimeError("評価QA用のCSVが見つかりません。")
    qa_file = sorted(qa_candidates, key=lambda n: int("qa" in n.lower()) * 8 + int("eval" in n.lower()) * 4, reverse=True)[0]
    return doc_file, qa_file


def _load_eval_dataset(dataset_id: str) -> Tuple[pd.DataFrame, pd.DataFrame, str, str]:
    doc_file, qa_file = _discover_dataset_csv_files(dataset_id)
    base = f"https://huggingface.co/datasets/{dataset_id}/resolve/main"
    docs_df = pd.read_csv(f"{base}/{doc_file}")
    qa_df = pd.read_csv(f"{base}/{qa_file}")
    return docs_df, qa_df, doc_file, qa_file


def _chunk_text(text: str, chunk_size: int, overlap: int) -> List[Dict[str, Any]]:
    """テキストを固定サイズでチャンク化（OCR不要のテキスト型用）"""
    if not text or not _safe_text(text):
        return []
    text = _safe_text(text)
    chunks = []
    start = 0
    idx = 0
    while start < len(text):
        end = start + chunk_size
        chunk_text = text[start:end]
        if chunk_text.strip():
            chunks.append({"text": chunk_text, "id": str(idx), "metadata": {}})
            idx += 1
        start = end - overlap if overlap > 0 else end
    return chunks


def _load_text_dataset(dataset_spec: str) -> Tuple[List[Dict[str, Any]], pd.DataFrame]:
    """
    HF datasets でテキスト型データセットをロード。
    Returns: (chunks, qa_df)  ※chunks は {"text","id","metadata"} のリスト
    """
    if "|" in dataset_spec:
        dataset_id, subset = dataset_spec.split("|", 1)
    else:
        dataset_id, subset = dataset_spec, None

    ds = load_dataset(dataset_id, subset, split="train", trust_remote_code=True)
    df = ds.to_pandas()

    question_col = _pick_column(df, ["question", "query", "prompt"])
    answer_col = _pick_column(df, ["answer", "response", "target_answer", "gold_answer"])
    context_col = _pick_column(df, ["context", "documents", "passages"])
    if not question_col or not answer_col:
        raise RuntimeError("question/answer 列を特定できませんでした。")
    if not context_col:
        raise RuntimeError("context/documents 列を特定できませんでした。")

    chunk_size = 512
    overlap = int(chunk_size * 0.3)
    all_chunks: List[Dict[str, Any]] = []
    qa_rows = []

    for idx, row in df.iterrows():
        ctx = row.get(context_col)
        if isinstance(ctx, list):
            ctx = "\n\n".join(str(p) for p in ctx if p)
        ctx = _safe_text(ctx) if ctx else ""
        if not ctx:
            continue
        q = _safe_text(row.get(question_col))
        a = _safe_text(row.get(answer_col))
        if not q or not a:
            continue

        doc_key = f"eval_{idx}"
        for c in _chunk_text(ctx, chunk_size, overlap):
            c["metadata"] = {"doc_id": doc_key, "domain": "default"}
            c["id"] = f"{doc_key}_{c['id']}"
            all_chunks.append(c)

        qa_rows.append({"question": q, "answer": a, "doc_id": doc_key})

    qa_df = pd.DataFrame(qa_rows)
    return all_chunks, qa_df


def _clear_collection(collection) -> None:
    total = collection.count()
    if total <= 0:
        return
    try:
        collection.delete(where={})
    except Exception:
        data = collection.get(limit=total)
        ids = data.get("ids", []) if data else []
        if ids:
            collection.delete(ids=ids)


def _build_eval_result_table(results: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for idx, r in enumerate(results, start=1):
        rows.append({
            "no": idx,
            "score": r.get("score", ""),
            "similarity": r.get("similarity", 0),
            "correctness": r.get("correctness", 0),
            "question": r.get("question", ""),
            "reference_answer": r.get("target_answer", ""),
            "llm_answer": r.get("llm_answer", ""),
        })
    return pd.DataFrame(rows)


def _get_default_opt() -> Dict[str, Any]:
    if "optimization_settings" not in st.session_state:
        st.session_state.optimization_settings = {
            "chunk_size": 512,
            "overlap_ratio": 0.3,
            "top_k": 3,
            "similarity_threshold": 0.5,
            "reranking": True,
            "relaxed_eval": True,
        }
    return st.session_state.optimization_settings


def _update_eval_progress(stage: str, current: int, total: int, msg: str, pct: float, done: bool = False, error: Optional[str] = None, elapsed_sec: Optional[float] = None) -> None:
    """評価進捗を共有 dict に反映（ワーカースレッドから呼び出し。ScriptRunContext なしでも動作）"""
    data = {"stage": stage, "current": current, "total": total, "msg": msg, "pct": pct, "done": done, "error": error, "elapsed_sec": elapsed_sec}
    with _eval_progress_lock:
        # abort_requested は上書きしない
        existing = dict(_eval_progress_shared)
        _eval_progress_shared.clear()
        _eval_progress_shared.update(data)
        if "abort_requested" in existing:
            _eval_progress_shared["abort_requested"] = existing["abort_requested"]
    try:
        st.session_state.eval_progress = data
    except Exception:
        pass  # スレッド内では ScriptRunContext がないため無視


def _periodic_elapsed_updater(start_time: float, stop_event: threading.Event) -> None:
    """経過時間を定期的に更新し、UI が「動いている」と分かるようにする（初回PDF解析待ち時に有効）"""
    while not stop_event.is_set():
        stop_event.wait(2.0)
        if stop_event.is_set():
            break
        with _eval_progress_lock:
            if _eval_progress_shared.get("done"):
                break
            _eval_progress_shared["elapsed_sec"] = time.time() - start_time


def _run_eval_worker(params: Dict[str, Any]) -> None:
    """バックグラウンドで評価を実行。eval_abort_requested で中止可能。"""
    dataset_id = params["dataset_id"]
    dataset_type = params["dataset_type"]
    selected_ds = params["selected_ds"]
    eval_count = params["eval_count"]
    opt = params["opt"]
    ocr_model = params["ocr_model"]
    ocr_timeout = params["ocr_timeout"]
    collection_name = params["collection_name"]
    embedding_model = params["embedding_model"]
    generation_model = params["generation_model"]
    judge_model = params["judge_model"]
    distance_metric = params["distance_metric"]
    eval_similarity_threshold = params["eval_similarity_threshold"]
    resume_from_checkpoint = params.get("resume_from_checkpoint", False)

    elapsed_stop = threading.Event()
    elapsed_updater = threading.Thread(target=_periodic_elapsed_updater, args=(params["start_time"], elapsed_stop), daemon=True)
    elapsed_updater.start()
    try:
        if _check_abort():
            _update_eval_progress("init", 0, 1, "中止中...", 0.0, done=True, error="ユーザーにより中止")
            return
        _update_eval_progress("load", 0, 1, "接続確認中...", 0.01, elapsed_sec=0)
        # 起動前検証: Ollama 接続とモデル存在確認
        import requests
        base_url = params.get("ocr_base_url", "http://localhost:11434").rstrip("/")
        try:
            r = requests.get(f"{base_url}/api/tags", timeout=5)
            r.raise_for_status()
            raw = r.json().get("models", [])
            # name と model の両方を収集（Ollama のバージョン差に対応）
            models = set()
            for m in raw:
                for k in ("name", "model"):
                    if m.get(k):
                        models.add(m.get(k))
            def _model_exists(req: str) -> bool:
                if not req:
                    return True
                if req in models:
                    return True
                # digest 付き (例: qwen3-embedding:4b@sha256:...) の場合は prefix で一致
                return any(m.startswith(req + "@") or m == req for m in models)
            for req in [params.get("embedding_model"), params.get("generation_model"), params.get("judge_model")]:
                if req and not _model_exists(req):
                    raise RuntimeError(f"モデルが見つかりません: {req}（一覧: {sorted(models)[:10]}...）")
            if params.get("dataset_type") == "pdf" and params.get("ocr_model") and not _model_exists(params["ocr_model"]):
                raise RuntimeError(f"OCRモデルが見つかりません: {params['ocr_model']}（一覧: {sorted(models)[:10]}...）")
        except requests.RequestException as e:
            raise RuntimeError(f"Ollama に接続できません ({base_url}): {e}") from e

        all_chunks: List[Dict[str, Any]] = []
        qa_rows: pd.DataFrame
        doc_file, qa_file = "", ""
        question_col_name, answer_col_name = "", ""
        qa_domain_col_name = None
        batch_id: Optional[int] = None
        ndocs = 0
        existing_count = 0
        total_q_full = 0

        # チェックポイントから再開
        if resume_from_checkpoint:
            ck = get_resumable_checkpoint()
            if not ck:
                raise RuntimeError("再開可能なチェックポイントが見つかりません。")
            cfg = ck["model_config"]
            batch_id = ck["batch_id"]
            dataset_id = cfg.get("dataset_id", dataset_id)
            dataset_type = cfg.get("dataset_type", dataset_type)
            collection_name = cfg.get("collection_name", collection_name)
            embedding_model = cfg.get("embedding_model", embedding_model)
            generation_model = cfg.get("generation_model", generation_model)
            judge_model = cfg.get("judge_model", judge_model)
            eval_count = cfg.get("eval_count", eval_count)
            existing_count = get_existing_results_count(batch_id)
            _update_eval_progress("load", 0, 1, f"チェックポイント再開（{existing_count}件済）", 0.02, elapsed_sec=0)
            selected_ds = next((d for d in AVAILABLE_DATASETS if d["id"] == dataset_id), selected_ds)

        _update_eval_progress("load", 0, 1, "データセット取得中...", 0.02, elapsed_sec=time.time() - params["start_time"])

        if resume_from_checkpoint and batch_id is not None:
            # 再開時: データセットのみロード（PDF/埋め込みはスキップ、既存コレクションを使用）
            existing_count = get_existing_results_count(batch_id)
            ds_files = ck.get("model_config", {}).get("dataset_files", {})
            if dataset_type == "pdf":
                docs_df, qa_df, doc_file, qa_file = _load_eval_dataset(dataset_id)
                doc_file = doc_file or ds_files.get("documents", "")
                qa_file = qa_file or ds_files.get("qa", "")
                question_col = _pick_column(qa_df, ["question", "query", "prompt", "質問"])
                answer_col = _pick_column(qa_df, ["answer", "target_answer", "reference_answer", "gold_answer", "正解"])
                qa_doc_col = _pick_column(qa_df, ["target_file_name", "file_name", "source", "document", "doc_name", "filename"])
                qa_domain_col = _pick_column(qa_df, ["domain", "category", "topic"])
                doc_name_col = _pick_column(docs_df, ["file_name", "source", "document", "doc_name", "filename", "name"])
                qa_rows = qa_df[[question_col, answer_col] + ([qa_doc_col] if qa_doc_col else []) + ([qa_domain_col] if qa_domain_col else [])].copy()
                qa_rows = qa_rows.dropna(subset=[question_col, answer_col]).reset_index(drop=True).head(int(eval_count))
                question_col_name, answer_col_name = question_col, answer_col
                qa_domain_col_name = qa_domain_col
                docs_for_eval = docs_df
                ndocs = len(docs_for_eval)
            else:
                all_chunks, qa_df = _load_text_dataset(dataset_id)
                qa_df = qa_df.head(int(eval_count))
                qa_rows = qa_df
                question_col_name, answer_col_name = "question", "answer"
                qa_domain_col_name = None
                ndocs = len(qa_rows)
            coll = get_collection(
                params["chroma_client"],
                collection_name=collection_name,
                embedding_provider="ollama",
                embedding_model=embedding_model,
                distance_metric=distance_metric,
                ollama_base_url=params.get("ocr_base_url", "http://localhost:11434"),
                embedding_timeout=float(params.get("ocr_timeout", 600)),
            )
            # 再開時は埋め込み済みなのでスキップ、評価対象のみ残す
            qa_rows = qa_rows.iloc[existing_count:].reset_index(drop=True)
            total_q_full = existing_count + len(qa_rows)
            if qa_rows.empty:
                raise RuntimeError("再開対象がありません（既に完了済みの可能性があります）")
        elif dataset_type == "pdf":
            docs_df, qa_df, doc_file, qa_file = _load_eval_dataset(dataset_id)
            question_col = _pick_column(qa_df, ["question", "query", "prompt", "質問"])
            answer_col = _pick_column(qa_df, ["answer", "target_answer", "reference_answer", "gold_answer", "正解"])
            qa_doc_col = _pick_column(qa_df, ["target_file_name", "file_name", "source", "document", "doc_name", "filename"])
            qa_domain_col = _pick_column(qa_df, ["domain", "category", "topic"])
            doc_name_col = _pick_column(docs_df, ["file_name", "source", "document", "doc_name", "filename", "name"])
            doc_url_col = _pick_column(docs_df, ["url", "pdf_url", "file_url", "download_url", "link"])
            doc_domain_col = _pick_column(docs_df, ["domain", "category", "topic"])

            if not question_col or not answer_col:
                raise RuntimeError("QA の question / answer 列を特定できませんでした。")
            if not doc_name_col or not doc_url_col:
                raise RuntimeError("documents の file_name / url 列を特定できませんでした。")

            qa_rows = qa_df[[question_col, answer_col] + ([qa_doc_col] if qa_doc_col else []) + ([qa_domain_col] if qa_domain_col else [])].copy()
            qa_rows = qa_rows.dropna(subset=[question_col, answer_col]).reset_index(drop=True).head(int(eval_count))
            if qa_rows.empty:
                raise RuntimeError("評価対象の QA が見つかりませんでした。")

            if qa_doc_col:
                needed = set(_safe_text(v) for v in qa_rows[qa_doc_col].tolist() if _safe_text(v))
                docs_for_eval = docs_df[docs_df[doc_name_col].astype(str).isin(needed)].copy()
            else:
                docs_for_eval = docs_df.copy()
            docs_for_eval = docs_for_eval.dropna(subset=[doc_url_col]).reset_index(drop=True)
            if docs_for_eval.empty:
                raise RuntimeError("評価に使えるPDF URLが見つかりませんでした。")

            _update_eval_progress("pdf", 0, len(docs_for_eval), "PDF解析中（初回はOCR起動で数十秒〜数分かかることがあります）", 0.05, elapsed_sec=time.time() - params["start_time"])

            def _process_one_pdf(args: Tuple[int, Any, str, str, str]) -> List[Dict[str, Any]]:
                idx, row, fn, u, dom = args
                ocr_base = params.get("ocr_base_url", "http://localhost:11434")
                ocr_prompt_val = params.get("ocr_prompt")
                csize = int(opt["chunk_size"])
                over = int(opt["chunk_size"] * float(opt["overlap_ratio"]))

                # キャッシュ優先: 既に解析済みなら OCR をスキップ
                cached = load_cached_chunks(u, fn, ocr_model, ocr_prompt_val, csize, over)
                if cached:
                    return [{"id": f"eval_{idx}_{c['id']}", "text": c["text"], "metadata": c.get("metadata", {})} for c in cached]

                pdf_stream = download_pdf_content(u)
                if not pdf_stream:
                    return []
                pdf_stream.name = fn

                def _abort_check_callback(_data):
                    if _check_abort():
                        raise RuntimeError("ユーザーにより中止")

                def _do_ocr():
                    return extract_and_chunk_pdf_layout(
                        pdf_stream, fn,
                        domain=dom or "default",
                        chunk_size=csize,
                        overlap=over,
                        ocr_model=ocr_model,
                        ocr_base_url=ocr_base,
                        ocr_prompt=ocr_prompt_val,
                        ocr_timeout=float(ocr_timeout),
                        enable_full_page_ocr=True,
                        stream_delay=0.0,
                        stream_callback=_abort_check_callback,
                        full_page_only=True,
                    )
                chks = _retry_with_backoff(_do_ocr, max_attempts=3, base_delay=2.0)
                save_cached_chunks(u, fn, ocr_model, ocr_prompt_val, csize, over, chks)
                for c in chks:
                    c["id"] = f"eval_{idx}_{c['id']}"
                return chks

            # 同一モデル内で Ollama が複数リクエストを並列処理（OLLAMA_NUM_PARALLEL）するため PDF を並列解析
            pdf_parallel = min(4, len(docs_for_eval))  # 最大4並列
            completed_count = 0
            with ThreadPoolExecutor(max_workers=pdf_parallel) as ex:
                future_to_idx = {}
                for idx, row in docs_for_eval.iterrows():
                    if _check_abort():
                        _update_eval_progress("pdf", idx, len(docs_for_eval), "中止中...", 0.30, done=True, error="ユーザーにより中止")
                        _set_abort(False)
                        return
                    file_name = _safe_text(row.get(doc_name_col)) or f"doc_{idx + 1}.pdf"
                    url = _safe_text(row.get(doc_url_col))
                    domain = _safe_text(row.get(doc_domain_col)) if doc_domain_col else "default"
                    future = ex.submit(_process_one_pdf, (idx, row, file_name, url, domain))
                    future_to_idx[future] = (idx, file_name)
                for future in as_completed(future_to_idx):
                    if _check_abort():
                        _update_eval_progress("pdf", completed_count, len(docs_for_eval), "中止中...", 0.30, done=True, error="ユーザーにより中止")
                        _set_abort(False)
                        return
                    idx, file_name = future_to_idx[future]
                    try:
                        chks = future.result()
                    except RuntimeError as e:
                        if "ユーザーにより中止" in str(e):
                            _update_eval_progress("pdf", completed_count, len(docs_for_eval), "中止中...", 0.30, done=True, error="ユーザーにより中止")
                            _set_abort(False)
                            return
                        raise
                    all_chunks.extend(chks)
                    completed_count += 1
                    elapsed = time.time() - params["start_time"]
                    _update_eval_progress("pdf", completed_count, len(docs_for_eval), f"解析中: {file_name}", 0.05 + 0.25 * (completed_count / max(len(docs_for_eval), 1)), elapsed_sec=elapsed)

            question_col_name, answer_col_name = question_col, answer_col
            qa_domain_col_name = qa_domain_col
        else:
            _update_eval_progress("text", 0, 1, "テキストロード中", 0.05, elapsed_sec=time.time() - params["start_time"])
            all_chunks, qa_df = _load_text_dataset(dataset_id)
            qa_df = qa_df.head(int(eval_count))
            if qa_df.empty:
                raise RuntimeError("評価対象の QA が見つかりませんでした。")
            qa_rows = qa_df
            question_col_name, answer_col_name = "question", "answer"
            qa_domain_col_name = None

        if not resume_from_checkpoint and not all_chunks:
            raise RuntimeError("チャンクが0件でした。")

        eval_start_index = existing_count if resume_from_checkpoint else 0

        if not resume_from_checkpoint:
            _update_eval_progress("embed", 0, len(all_chunks), "埋め込み・DB保存中", 0.30, elapsed_sec=time.time() - params["start_time"])
            coll = get_collection(
                params["chroma_client"],
                collection_name=collection_name,
                embedding_provider="ollama",
                embedding_model=embedding_model,
                distance_metric=distance_metric,
                ollama_base_url=params.get("ocr_base_url", "http://localhost:11434"),
                embedding_timeout=float(params.get("ocr_timeout", 600)),
            )
            _clear_collection(coll)
            for i in range(0, len(all_chunks), 32):
                if _check_abort():
                    _update_eval_progress("embed", i, len(all_chunks), "中止中...", 0.45, done=True, error="ユーザーにより中止")
                    _set_abort(False)
                    return
                add_documents_to_chroma(coll, all_chunks[i:i + 32])
                elapsed = time.time() - params["start_time"]
                _update_eval_progress("embed", min(i + 32, len(all_chunks)), len(all_chunks), "ベクトル化中", 0.30 + 0.15 * (min(i + 32, len(all_chunks)) / len(all_chunks)), elapsed_sec=elapsed)

        total_q = total_q_full if resume_from_checkpoint else len(qa_rows)
        eval_cfg = selected_ds.get("eval_config", {})

        # 増分保存用: バッチを先行作成（再開時はスキップ）
        if not resume_from_checkpoint:
            model_config = {
                "ocr_model": ocr_model if dataset_type == "pdf" else None,
                "embedding_model": embedding_model,
                "generation_model": generation_model,
                "judge_model": judge_model,
                "distance_metric": distance_metric,
                "top_k": int(opt["top_k"]),
                "retrieval_threshold": float(opt["similarity_threshold"]),
                "eval_similarity_threshold": int(eval_similarity_threshold),
                "reranking": bool(opt["reranking"]),
                "relaxed_eval": bool(opt["relaxed_eval"]),
                "dataset_files": {"documents": doc_file, "qa": qa_file} if dataset_type == "pdf" else {"dataset_id": dataset_id},
                "collection_name": collection_name,
                "eval_count": int(eval_count),
                "dataset_type": dataset_type,
                "dataset_id": dataset_id,
            }
            ds_label = f"{dataset_id}:{qa_file}" if dataset_type == "pdf" else dataset_id
            batch_id = create_evaluation_batch(domain="mixed", dataset_name=ds_label, model_config=model_config)
        INCREMENTAL_SAVE_INTERVAL = 50

        class _EvalAborted(Exception):
            """ユーザー中止のため評価を打ち切り"""
            pass

        def _process_one_qa(r: Any) -> Dict[str, Any]:
            if _check_abort():
                raise _EvalAborted()
            q = _safe_text(r.get(question_col_name))
            ref = _safe_text(r.get(answer_col_name))
            dom = _safe_text(r.get(qa_domain_col_name)) if qa_domain_col_name else None
            search_res = query_chroma(coll, q, k=int(opt["top_k"]), domain=dom if dom else None)
            if _check_abort():
                raise _EvalAborted()
            raw_docs = (search_res.get("documents") or [[]])[0]
            raw_distances = (search_res.get("distances") or [[]])[0]
            scored = []
            for j, doc in enumerate(raw_docs):
                dist = raw_distances[j] if j < len(raw_distances) else 0.0
                conf = calculate_confidence(dist, metric=distance_metric)
                scored.append({"doc": doc, "conf": conf})
            filtered_contexts = [x["doc"] for x in scored if x["conf"] >= float(opt["similarity_threshold"])]
            if not filtered_contexts and scored:
                filtered_contexts = [x["doc"] for x in scored]
            if _check_abort():
                raise _EvalAborted()
            reranked_contexts = filtered_contexts
            if opt.get("reranking") and filtered_contexts:
                rr = _retry_with_backoff(
                    lambda: rerank_documents(q, filtered_contexts, api_key="ollama", provider="ollama", model=generation_model),
                    max_attempts=3, base_delay=2.0,
                )
                reranked_contexts = rr.get("reranked") or filtered_contexts
            if _check_abort():
                raise _EvalAborted()
            llm_ans = _retry_with_backoff(
                lambda: generate_answer(q, reranked_contexts, api_key="ollama", model=generation_model, provider="ollama", stream=False),
                max_attempts=3, base_delay=2.0,
            )
            if _check_abort():
                raise _EvalAborted()
            er = _retry_with_backoff(
                lambda: evaluate_unified(
                    q, ref, llm_ans,
                    api_key="ollama", model=judge_model, provider="ollama",
                    similarity_threshold=int(eval_similarity_threshold),
                    require_correctness=not bool(opt.get("relaxed_eval")),
                    eval_config=eval_cfg,
                ),
                max_attempts=3, base_delay=2.0,
            )
            er["contexts"] = filtered_contexts
            er["reranked_contexts"] = reranked_contexts
            er["detailed_scores"] = {"similarity": er.get("similarity", 0), "correctness": er.get("correctness", 0)}
            return er

        eval_results: List[Optional[Dict[str, Any]]] = [None] * len(qa_rows)
        last_saved_count = 0

        def _contiguous_done() -> int:
            """先頭から連続で完了している件数"""
            for k in range(len(eval_results)):
                if eval_results[k] is None:
                    return k
            return len(eval_results)

        def _save_partial_and_abort(done_count: int) -> None:
            """中止時: 既存の結果を保存してから終了"""
            n = _contiguous_done()
            if n > last_saved_count:
                append_evaluation_results(batch_id, eval_results[last_saved_count:n])
            if n > 0:
                completed = [r for r in eval_results[:n] if r is not None]
                correct = sum(1 for r in completed if r.get("score") == "O")
                accuracy = (correct / len(completed)) * 100 if completed else 0.0
                update_evaluation_batch(batch_id, len(completed), accuracy)
                save_checkpoint(batch_id, "eval_aborted", eval_start_index + n)
            _update_eval_progress("eval", eval_start_index + done_count, total_q, "中止中...", 0.95, done=True, error="ユーザーにより中止")
            _set_abort(False)

        # 同一モデル内で Ollama が複数リクエストを並列処理（OLLAMA_NUM_PARALLEL）するため QA を並列評価
        eval_parallel = min(4, total_q)
        with ThreadPoolExecutor(max_workers=eval_parallel) as ex:
            future_to_i = {ex.submit(_process_one_qa, row): i for i, (_, row) in enumerate(qa_rows.iterrows())}
            done_count = 0
            for future in as_completed(future_to_i):
                if _check_abort():
                    _save_partial_and_abort(done_count)
                    return
                i = future_to_i[future]
                try:
                    eval_results[i] = future.result()
                except _EvalAborted:
                    _save_partial_and_abort(done_count)
                    return
                done_count += 1
                elapsed = time.time() - params["start_time"]
                _update_eval_progress("eval", eval_start_index + done_count, total_q, "評価中", 0.45 + 0.50 * ((eval_start_index + done_count) / max(total_q, 1)), elapsed_sec=elapsed)
                # 増分保存: 連続先頭50件ごとにDBへ追記
                n = _contiguous_done()
                if n > last_saved_count and (n - last_saved_count) >= INCREMENTAL_SAVE_INTERVAL:
                    to_save = [r for r in eval_results[last_saved_count:n] if r is not None]
                    append_evaluation_results(batch_id, to_save)
                    save_checkpoint(batch_id, "eval", eval_start_index + n)
                    last_saved_count = n
        eval_results = [r for r in eval_results if r is not None]

        if not resume_from_checkpoint:
            ndocs = len(docs_for_eval) if dataset_type == "pdf" else len(qa_rows)
        # 残りを追記してバッチを確定
        last_saved = (len(eval_results) // INCREMENTAL_SAVE_INTERVAL) * INCREMENTAL_SAVE_INTERVAL
        if last_saved < len(eval_results):
            append_evaluation_results(batch_id, eval_results[last_saved:])
        total_results = (existing_count + len(eval_results)) if resume_from_checkpoint else len(eval_results)
        correct_new = sum(1 for r in eval_results if r.get("score") == "O")
        if resume_from_checkpoint:
            # 既存分の正解数はDBから取得
            from services.eval_storage import DB_PATH
            import sqlite3
            conn = sqlite3.connect(DB_PATH)
            cur = conn.execute("SELECT COUNT(*) FROM evaluation_results WHERE batch_id=? AND score='O'", (batch_id,))
            correct_existing = cur.fetchone()[0]
            conn.close()
            correct = correct_existing + correct_new
        else:
            correct = correct_new
        accuracy = (correct / total_results) * 100 if total_results else 0.0
        update_evaluation_batch(batch_id, total_results, accuracy)

        all_results = load_batch_results(batch_id) if resume_from_checkpoint else eval_results
        result_df = _build_eval_result_table(all_results)
        total = len(all_results)
        accuracy = (correct / total) * 100 if total else 0.0
        elapsed = time.time() - params["start_time"]

        st.session_state.last_full_eval_df = result_df
        st.session_state.last_full_eval_summary = {
            "accuracy": accuracy,
            "correct": correct,
            "total": total_results,
            "batch_id": batch_id,
            "elapsed_sec": elapsed,
            "chunks": len(all_chunks),
            "documents": ndocs,
        }
        st.session_state.full_eval_generation_model = generation_model
        st.session_state.full_eval_judge_model = judge_model

        _update_eval_progress("done", total_q, total_q, "完了", 1.0, done=True, elapsed_sec=time.time() - params["start_time"])
    except Exception as e:
        # 例外時も部分結果があれば保存
        try:
            if "batch_id" in locals() and "eval_results" in locals():
                completed = [r for r in eval_results if r is not None]
                if completed:
                    lsc = locals().get("last_saved_count", 0)
                    append_evaluation_results(batch_id, completed[lsc:])
                    correct = sum(1 for r in completed if r.get("score") == "O")
                    accuracy = (correct / len(completed)) * 100
                    update_evaluation_batch(batch_id, len(completed), accuracy)
        except Exception:
            pass
        _update_eval_progress("error", 0, 1, str(e), 0, done=True, error=str(e), elapsed_sec=time.time() - params["start_time"])
    finally:
        elapsed_stop.set()
        _set_abort(False)
        try:
            st.session_state.eval_running = False
            st.session_state._eval_rerun_done = False
        except Exception:
            pass


def render_step6():
    st.title("一括評価")
    st.caption("HFデータセット → OCR/テキスト → 埋め込み → RAG生成 → LLM評価 を一括実行（データセット別評価プロンプト自動切り替え）")

    opt = _get_default_opt()

    with st.expander("設定", expanded=True):
        dataset_options = [d["name"] for d in AVAILABLE_DATASETS]
        dataset_idx = st.selectbox("データセット", range(len(dataset_options)), format_func=lambda i: dataset_options[i], index=0)
        selected_ds = AVAILABLE_DATASETS[dataset_idx]
        dataset_id = selected_ds["id"]
        dataset_type = selected_ds["type"]

        c1, c2 = st.columns(2)
        with c1:
            max_eval = 10000 if dataset_type == "pdf" else 100000
            eval_count = st.number_input("評価件数", min_value=10, max_value=max_eval, value=min(300, max_eval), step=10, help="サンプル件数。手動で数値を入力できます（PDF: 最大10000 / Text: 最大100000）")
            distance_metric = st.selectbox("距離尺度", ["cosine", "l2", "ip"], index=0)
            eval_similarity_threshold = st.slider("Similarity閾値（0-5）", 0, 5, 4)
            collection_name = st.text_input("Collection名", value="rag_eval_ollama_300")
            ocr_timeout = st.number_input("OCRタイムアウト(秒)", min_value=60, max_value=1200, value=180, step=60, help="1回のOCR最大待機。600秒超でタイムアウト→スキップ。複雑なページで増加可。")

        with c2:
            ollama_models = st.session_state.get("ollama_models") or []
            model_options = ollama_models[:] if ollama_models else ["gpt-oss:20b", "deepseek-ocr:latest", "qwen3-embedding:4b", "nomic-embed-text"]
            for m in ["deepseek-ocr:latest", st.session_state.get("emb_model_selection", "qwen3-embedding:4b")]:
                if m not in model_options:
                    model_options = [m] + model_options

            def _idx(name: str, default: str) -> int:
                return model_options.index(default) if default in model_options else 0

            gen_default = next((m for m in model_options if "embed" not in m.lower()), model_options[0])
            ocr_model = st.selectbox("OCRモデル", model_options, index=_idx("ocr", st.session_state.get("ocr_model", "deepseek-ocr:latest")))
            embedding_model = st.selectbox("Embeddingモデル", model_options, index=_idx("emb", st.session_state.get("emb_model_selection", "qwen3-embedding:4b")))
            generation_model = st.selectbox("生成モデル", model_options, index=_idx("gen", st.session_state.get("full_eval_generation_model", gen_default)))
            judge_model = st.selectbox("評価モデル", model_options, index=_idx("judge", st.session_state.get("full_eval_judge_model", generation_model)))

        # チェックポイントから再開
        resumable = get_resumable_checkpoint()
        resume_from_checkpoint = False
        if resumable and not is_running:
            existing = get_existing_results_count(resumable["batch_id"])
            st.caption(f"再開可能: Batch {resumable['batch_id']}（{existing}件済）")
            resume_from_checkpoint = st.checkbox("チェックポイントから再開", value=False, key="resume_checkpoint")

    # 実行中の場合、目立つバナーを常に表示（画面上で「動いている」と分かるように）
    is_running = st.session_state.get("eval_running", False)
    if is_running:
        rc1, rc2 = st.columns([4, 1])
        with rc1:
            st.info("**評価実行中** — バックグラウンドで処理しています。進捗は下に表示されます（約1.5秒ごとに更新）")
        with rc2:
            if st.button("強制リセット", type="secondary", width="stretch", key="eval_force_reset_banner"):
                _set_abort(True)
                st.session_state.eval_running = False
                st.session_state._eval_rerun_done = False
                with _eval_progress_lock:
                    _eval_progress_shared.clear()
                st.rerun()
        st.divider()

    # 評価進捗表示（eval_running 中は @st.fragment(run_every) で自動更新、メインスレッドをブロックしない）
    run_every_sec = 1.5 if is_running else None

    @st.fragment(run_every=run_every_sec)
    def _render_eval_progress():
        if not st.session_state.get("eval_running", False):
            return
        # ワーカースレッドは共有 dict に書く（session_state は ScriptRunContext なしで更新不可のため）
        with _eval_progress_lock:
            prog = dict(_eval_progress_shared) if _eval_progress_shared else st.session_state.get("eval_progress") or {}
        stage = prog.get("stage", "load")
        current = prog.get("current", 0)
        total = max(1, prog.get("total", 1))
        msg = prog.get("msg", "")
        pct = min(1.0, max(0.0, prog.get("pct", 0.0)))
        done = prog.get("done", False)
        err = prog.get("error")
        elapsed_sec = prog.get("elapsed_sec")
        # ETA: 進捗率から逆算（0% or 100% の場合は非表示）
        eta_sec = None
        if elapsed_sec is not None and pct > 0.01 and pct < 0.99:
            eta_sec = elapsed_sec * (1 - pct) / pct

        # 進捗を目立つコンテナで表示
        with st.container(border=True):
            st.markdown(f"### 進捗: {stage} — {msg}")
            st.progress(pct)
            cap_parts = [f"**{current} / {total}**"]
            if elapsed_sec is not None:
                cap_parts.append(f"経過: {elapsed_sec:.0f}s")
            if eta_sec is not None:
                cap_parts.append(f"残り約: {eta_sec:.0f}s")
            st.caption(" | ".join(cap_parts))

        col1, col2 = st.columns([3, 1])
        with col2:
            if st.button("中止", type="secondary", width="stretch", key="eval_abort_btn"):
                _set_abort(True)
                st.rerun()

        if done and err:
            st.error(f"終了: {err}")
        elif done and not err:
            st.success("完了")

    _render_eval_progress()

    # 中止後やエラー後: 再開の案内（実行ボタンが有効になるので分かりやすく表示）
    if not is_running:
        with _eval_progress_lock:
            last_prog = dict(_eval_progress_shared) if _eval_progress_shared else {}
        if last_prog.get("done") and last_prog.get("error"):
            err_msg = str(last_prog.get("error", ""))
            if "中止" in err_msg or "abort" in err_msg.lower():
                st.info("**評価を中止しました** — 下の「実行」ボタンで再開できます。")
            else:
                st.error(f"**エラーで終了**: {err_msg} — 下の「実行」ボタンで再試行できます。")

    # モデル未インストール時の案内（実行前にチェックして missing_models がセットされた場合に表示）
    missing_models = st.session_state.get("missing_models") or []
    if missing_models:
        is_conn_error = any("接続" in m or "Ollama" in m for m in missing_models)
        with st.container(border=True):
            if is_conn_error:
                st.warning(missing_models[0])
                st.caption("Ollama が起動しているか、設定のベースURLを確認してください。")
            else:
                st.warning("以下のモデルがローカルに存在しません。ダウンロード後に再度「実行」をクリックしてください。")
                for m in missing_models:
                    st.code(m, language=None)
                if st.button("ダウンロード", type="primary", key="download_missing_models"):
                    base_url = st.session_state.get("ocr_base_url", "http://localhost:11434")
                    env = {"OLLAMA_HOST": _ollama_host_from_base_url(base_url)}
                    with st.status("モデルをダウンロード中...", expanded=True) as status:
                        for i, model in enumerate(missing_models):
                            status.update(label=f"Pull: {model} ({i+1}/{len(missing_models)})")
                            proc = subprocess.run(
                                ["ollama", "pull", model],
                                env={**os.environ, **env},
                                capture_output=True,
                                text=True,
                                timeout=600,
                            )
                            if proc.returncode != 0:
                                st.error(f"{model}: {proc.stderr or proc.stdout or '失敗'}")
                            else:
                                st.success(f"{model}: 完了")
                    status.update(label="ダウンロード完了", state="complete")
                    st.session_state.pop("missing_models", None)
                    st.session_state.ollama_models = get_ollama_models(base_url.rstrip("/"))
                    st.rerun()

    col_run, col_reset = st.columns([3, 1])
    with col_run:
        run_btn = st.button("実行", type="primary", width="stretch", disabled=is_running)
    with col_reset:
        # 実行ボタンが無効（eval_running が残っている）時の強制リセット用（UI リセット＋worker に中止を通知）
        if is_running and st.button("強制リセット", type="secondary", width="stretch", key="eval_force_reset"):
            _set_abort(True)
            st.session_state.eval_running = False
            st.session_state._eval_rerun_done = False
            with _eval_progress_lock:
                _eval_progress_shared.clear()
            st.rerun()
    triggered = st.session_state.pop("trigger_full_eval", False)

    if run_btn or triggered or st.session_state.pop("_do_eval", False):
        # 既に実行中なら新規ワーカーを起動しない（二重クリック防止）
        if is_running:
            st.rerun()
        base_url = st.session_state.get("ocr_base_url", "http://localhost:11434")
        ok, missing = _check_missing_models(base_url, embedding_model, generation_model, judge_model, ocr_model, dataset_type)
        if not ok:
            st.session_state.missing_models = missing
            st.rerun()
        st.session_state.eval_running = True
        _set_abort(False)
        init_prog = {"stage": "init", "current": 0, "total": 1, "msg": "準備中...", "pct": 0.0, "done": False, "error": None}
        st.session_state.eval_progress = init_prog
        with _eval_progress_lock:
            _eval_progress_shared.clear()
            _eval_progress_shared.update(init_prog)
        if not st.session_state.get("_eval_rerun_done"):
            st.session_state._eval_rerun_done = True
            st.session_state._do_eval = True
            st.rerun()
        start_time = time.time()
        params = {
            "dataset_id": dataset_id,
            "dataset_type": dataset_type,
            "selected_ds": selected_ds,
            "eval_count": eval_count,
            "opt": opt,
            "ocr_model": ocr_model,
            "ocr_timeout": ocr_timeout,
            "ocr_base_url": st.session_state.get("ocr_base_url", "http://localhost:11434"),
            "ocr_prompt": st.session_state.get("ocr_prompt"),
            "collection_name": collection_name,
            "embedding_model": embedding_model,
            "generation_model": generation_model,
            "judge_model": judge_model,
            "distance_metric": distance_metric,
            "eval_similarity_threshold": eval_similarity_threshold,
            "start_time": start_time,
            "chroma_client": st.session_state.chroma_client,
            "resume_from_checkpoint": resume_from_checkpoint,
        }
        t = threading.Thread(target=_run_eval_worker, args=(params,), daemon=True)
        t.start()
        st.rerun()

    summary = st.session_state.get("last_full_eval_summary")
    result_df = st.session_state.get("last_full_eval_df")
    if summary:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{summary['accuracy']:.2f}%")
        c2.metric("Correct / Total", f"{summary['correct']} / {summary['total']}")
        c3.metric("Chunks", summary["chunks"])
        c4.metric("Elapsed", f"{summary['elapsed_sec']:.1f}s")
        st.caption(f"Batch ID: {summary['batch_id']}")

    if isinstance(result_df, pd.DataFrame) and not result_df.empty:
        st.markdown("### 評価結果")
        st.dataframe(result_df, width="stretch", hide_index=True)
        st.download_button("結果CSVをダウンロード", data=create_csv_bytes(result_df).getvalue(), file_name="ollama_full_pipeline_eval_results.csv", mime="text/csv", width="stretch")
