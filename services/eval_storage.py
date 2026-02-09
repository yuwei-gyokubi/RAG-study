import sqlite3
import json
import os
from typing import List, Dict, Any, Optional

DB_PATH = "evaluation_history.db"

def init_db():
    """DB初期化"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS evaluation_batches (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            domain TEXT,
            dataset_name TEXT,
            model_config TEXT,
            total_items INTEGER,
            accuracy REAL
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS evaluation_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            batch_id INTEGER,
            question TEXT,
            reference_answer TEXT,
            llm_answer TEXT,
            score TEXT,
            detailed_scores TEXT,
            contexts TEXT,
            reranked_contexts TEXT,
            FOREIGN KEY (batch_id) REFERENCES evaluation_batches(id)
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS evaluation_checkpoints (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            batch_id INTEGER,
            stage TEXT,
            last_index INTEGER,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (batch_id) REFERENCES evaluation_batches(id)
        )
    """)
    conn.commit()
    conn.close()


def create_evaluation_batch(domain: str, dataset_name: str, model_config: Dict[str, Any]) -> int:
    """バッチを先行作成（増分保存用）。batch_id を返す。"""
    init_db()
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO evaluation_batches (domain, dataset_name, model_config, total_items, accuracy)
        VALUES (?, ?, ?, ?, ?)
    """, (domain, dataset_name, json.dumps(model_config), 0, 0.0))
    batch_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return batch_id


def append_evaluation_results(batch_id: int, results: List[Dict[str, Any]]) -> None:
    """評価結果をバッチに追記（増分保存用）"""
    if not results:
        return
    init_db()
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    for r in results:
        cursor.execute("""
            INSERT INTO evaluation_results (batch_id, question, reference_answer, llm_answer, score, detailed_scores, contexts, reranked_contexts)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            batch_id,
            r["question"],
            r["target_answer"],
            r.get("llm_answer", ""),
            r["score"],
            json.dumps(r.get("detailed_scores", {})),
            json.dumps(r.get("contexts", [])),
            json.dumps(r.get("reranked_contexts", []))
        ))
    conn.commit()
    conn.close()


def save_checkpoint(batch_id: int, stage: str, last_index: int) -> None:
    """チェックポイントを保存（中断時の再開用）"""
    init_db()
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO evaluation_checkpoints (batch_id, stage, last_index) VALUES (?, ?, ?)
    """, (batch_id, stage, last_index))
    conn.commit()
    conn.close()


def get_resumable_checkpoint() -> Optional[Dict[str, Any]]:
    """再開可能な最新チェックポイントを取得。eval または eval_aborted のもの。"""
    init_db()
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT cp.batch_id, cp.stage, cp.last_index, b.dataset_name, b.model_config
        FROM evaluation_checkpoints cp
        JOIN evaluation_batches b ON cp.batch_id = b.id
        WHERE cp.stage IN ('eval', 'eval_aborted')
        ORDER BY cp.created_at DESC LIMIT 1
    """)
    row = cursor.fetchone()
    conn.close()
    if not row:
        return None
    return {
        "batch_id": row[0],
        "stage": row[1],
        "last_index": row[2],
        "dataset_name": row[3],
        "model_config": json.loads(row[4]) if row[4] else {},
    }


def get_existing_results_count(batch_id: int) -> int:
    """バッチに既に保存済みの評価結果件数"""
    init_db()
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM evaluation_results WHERE batch_id = ?", (batch_id,))
    count = cursor.fetchone()[0]
    conn.close()
    return count


def load_batch_results(batch_id: int) -> List[Dict[str, Any]]:
    """バッチの評価結果を全て取得（再開後の表示用）"""
    init_db()
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT question, reference_answer, llm_answer, score, detailed_scores, contexts, reranked_contexts
        FROM evaluation_results WHERE batch_id = ? ORDER BY id
    """, (batch_id,))
    rows = cursor.fetchall()
    conn.close()
    results = []
    for r in rows:
        results.append({
            "question": r[0],
            "target_answer": r[1],
            "llm_answer": r[2] or "",
            "score": r[3] or "",
            "detailed_scores": json.loads(r[4]) if r[4] else {},
            "contexts": json.loads(r[5]) if r[5] else [],
            "reranked_contexts": json.loads(r[6]) if r[6] else [],
        })
    return results


def update_evaluation_batch(batch_id: int, total_items: int, accuracy: float) -> None:
    """バッチの total_items と accuracy を更新（増分保存の最終確定用）"""
    init_db()
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        UPDATE evaluation_batches SET total_items = ?, accuracy = ? WHERE id = ?
    """, (total_items, accuracy, batch_id))
    conn.commit()
    conn.close()


def save_evaluation_batch(domain: str, dataset_name: str, model_config: Dict[str, Any], results: List[Dict[str, Any]]):
    """評価バッチの保存"""
    init_db()
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    correct = sum(1 for r in results if r["score"] == "O")
    accuracy = (correct / len(results)) * 100 if results else 0
    
    cursor.execute("""
        INSERT INTO evaluation_batches (domain, dataset_name, model_config, total_items, accuracy)
        VALUES (?, ?, ?, ?, ?)
    """, (domain, dataset_name, json.dumps(model_config), len(results), accuracy))
    
    batch_id = cursor.lastrowid
    
    for r in results:
        cursor.execute("""
            INSERT INTO evaluation_results (batch_id, question, reference_answer, llm_answer, score, detailed_scores, contexts, reranked_contexts)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            batch_id,
            r["question"],
            r["target_answer"],
            r.get("llm_answer", ""),
            r["score"],
            json.dumps(r.get("detailed_scores", {})),
            json.dumps(r.get("contexts", [])),
            json.dumps(r.get("reranked_contexts", []))
        ))
    
    conn.commit()
    conn.close()
    return batch_id
