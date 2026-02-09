import chromadb
from chromadb.utils import embedding_functions
import logging
import time
import requests
from typing import List, Dict, Any

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class OllamaEmbeddingFunction(chromadb.EmbeddingFunction):
    """Ollama埋め込み関数クラス（タイムアウト・リトライ対応）"""
    def __init__(self, model_name: str = "qwen3-embedding:4b", base_url: str = "http://localhost:11434", timeout: float = 600.0):
        self._model_name = model_name
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout

    def __call__(self, input: chromadb.Documents) -> chromadb.Embeddings:
        embeddings = []
        url = f"{self._base_url}/api/embeddings"
        for text in input:
            for attempt in range(3):
                try:
                    response = requests.post(
                        url,
                        json={"model": self._model_name, "prompt": text},
                        timeout=self._timeout,
                    )
                    response.raise_for_status()
                    data = response.json()
                    embeddings.append(data["embedding"])
                    break
                except requests.exceptions.Timeout as e:
                    if attempt < 2:
                        logger.warning("埋め込みタイムアウト、リトライ %d/3: %s", attempt + 1, str(e)[:80])
                        time.sleep(2 * (attempt + 1))
                    else:
                        raise
        return embeddings

def get_chroma_client(path: str = "./chroma_db"):
    """ChromaDB永続クライアント取得"""
    return chromadb.PersistentClient(path=path)

def get_collection(client, collection_name: str = "rag_collection",
                    embedding_provider: str = "openai",
                    openai_api_key: str = None,
                    embedding_model: str = "text-embedding-ada-002",
                    distance_metric: str = "cosine",
                    ollama_base_url: str = "http://localhost:11434",
                    embedding_timeout: float = 600.0):
    """コレクション取得（プロバイダ毎に埋め込み関数を切替）"""
    if embedding_provider == "openai":
        emb_fn = embedding_functions.OpenAIEmbeddingFunction(
            api_key=openai_api_key,
            model_name=embedding_model
        )
    elif embedding_provider == "ollama":
        emb_fn = OllamaEmbeddingFunction(
            model_name=embedding_model,
            base_url=ollama_base_url,
            timeout=embedding_timeout
        )
    else:
        raise ValueError(f"Unknown provider: {embedding_provider}")

    return client.get_or_create_collection(
        name=f"{collection_name}_{embedding_provider}",
        embedding_function=emb_fn,
        metadata={"hnsw:space": distance_metric}
    )

def add_documents_to_chroma(collection, chunks: List[Dict[str, Any]]):
    """チャンクをChromaDBへ追加"""
    if not chunks:
        return

    ids = [c["id"] for c in chunks]
    documents = [c["text"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]
    
    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas
    )

def query_chroma(collection, query_text: str, k: int = 5, domain: str = None):
    """類似ドキュメント検索（ドメインフィルタ対応）"""
    where_filter = {"domain": domain} if domain and domain != "All (全ドメイン)" else None
    
    results = collection.query(
        query_texts=[query_text],
        n_results=k,
        where=where_filter,
        include=["documents", "metadatas", "distances"]
    )
    return results

def get_unique_documents(collection) -> List[str]:
    """ユニークなソース一覧取得"""
    try:
        count = collection.count()
        if count == 0:
            return []
            
        data = collection.get(include=['metadatas'], limit=count)
        metadatas = data['metadatas']
        
        sources = set()
        for m in metadatas:
            if m and 'source' in m:
                sources.add(m['source'])
        
        return list(sources)
    except Exception as e:
        logger.error(f"Get sources error: {e}")
        return []

def delete_document_from_chroma(collection, source_name: str):
    """ソース名によるドキュメント削除"""
    try:
        collection.delete(where={"source": source_name})
        logger.info(f"Deleted: {source_name}")
        return True
    except Exception as e:
        logger.error(f"Delete error ({source_name}): {e}")
        return False
