# Web確認手順

ブラウザで動作確認する最短手順です。  
詳細は [起動方法](起動方法.md) を参照してください。

## 最短手順

1. プロジェクトへ移動
```bash
cd /path/to/RAG-agent
```

2. アプリ起動
```bash
./venv/bin/streamlit run app.py
```

3. ブラウザで開く
- 自動で開かない場合は `http://localhost:8501` にアクセス

## Ollama確認（任意）

ローカル推論を使う場合は、別ターミナルで以下を確認します。

```bash
ollama serve
curl http://localhost:11434/api/tags
```
