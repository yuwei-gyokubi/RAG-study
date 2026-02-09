# 学習用 RAG デモシステム

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.0+-red.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Python + Streamlit + ChromaDB + Ollama で構築したローカル RAG (Retrieval-Augmented Generation) システム。PDF 講義資料をアップロードしてベクトル検索し、LLM で質問応答できます。

[日本語](README.md) | [English](README_EN.md) | [中文](README_ZH.md)

## 取り組み

このプロジェクトは、RAG システムの設計〜実装〜評価まで一通り経験し、ローカル環境で動く実用的なデモを構築することを目的に開発しました。

### 取り組み概要

| 領域 | 内容 |
|------|------|
| **アーキテクチャ** | PDF → OCR/テキスト抽出 → チャンク分割 → 埋め込み → ベクトル検索 → RAG 生成まで、6 ステップの学習フローを Streamlit で実装。バックエンド（services）と UI（components）を分離し、拡張しやすい構成に。 |
| **OCR 連携** | 版面解析 + OCR に対応。Ollama 経由で Vision モデル（deepseek-ocr 等）を呼び出し、画像・図表を含む PDF をマークダウン形式で抽出。ストリーミング表示で処理の可視化を実装。 |
| **一括評価** | バックグラウンドワーカーで評価を実行し、UI はブロックせず進捗を表示。HF データセット（日本語 PDF・英語テキスト）を切り替え可能。データセットごとに評価プロンプト（ja/en）を自動切り替え。 |
| **マルチプロバイダ** | 埋め込み・生成・評価で Ollama / OpenAI / OpenRouter / Gemini を選択可能。同一 UI で複数プロバイダの切り替えを実現。 |
| **評価の永続化** | SQLite による評価履歴の保存。チェックポイントからの再開・CSV ダウンロードに対応。 |

### 技術スタック

- **フロント**: Streamlit
- **ベクトルDB**: ChromaDB
- **LLM**: Ollama（ローカル） / OpenAI / OpenRouter / Gemini
- **OCR**: Ollama Vision モデル（deepseek-ocr 等）
- **評価**: Hugging Face datasets（RAG-Evaluation-Dataset-JA, RAG Instruct Benchmark, RAGBench, Glaive RAG-v1）
- **その他**: pypdf, PyMuPDF, tiktoken, pandas

## スクリーンショット

| Step 1: ドキュメント取込 | Step 2: 前処理と分割 |
|:---:|:---:|
| ![Step 1](asset/step1.png) | ![Step 2](asset/step2.png) |

---

## 目次

- [取り組み](#取り組み)
- [スクリーンショット](#スクリーンショット)
- [機能](#機能)
- [前提条件](#前提条件)
- [セットアップと実行](#セットアップと実行)
- [ドキュメント](#ドキュメント)
- [FAQ](#faq)
- [プロジェクト構成](#プロジェクト構成)

## 機能
*   **PDF アップロード**: 複数の PDF ファイルをアップロード可能。
*   **テキスト抽出 & チャンク分割**: 適切なサイズにテキストを分割 (オーバーラップあり)。
*   **ベクトルデータベース**: [ChromaDB](https://www.trychroma.com/) を使用してローカルに保存。
*   **RAG**: Ollama / OpenAI などを使って回答を生成。
*   **参照元表示**: 回答がどの資料の何ページに基づいているかを表示。
*   **一括評価 (Step 6)**: HF データセット（日本語 PDF・英語テキスト）を選択し、OCR → 埋め込み → RAG 生成 → LLM 評価を一括実行。データセットに応じて評価プロンプトが自動切り替え。

## 前提条件
*   Python 3.8+
*   [Ollama](https://ollama.com/) (ローカル運用する場合)
*   OpenAI / OpenRouter / Gemini の API キー (該当プロバイダを使う場合のみ)

## セットアップと実行

1.  **依存関係のインストール**:
    (仮想環境の使用を推奨します)
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    ```

2.  **Ollama を起動してモデルを準備** (ローカル学習向け推奨):
    ```bash
    # 別ターミナルで実行
    ollama serve
    ```
    ```bash
    # 推奨モデル（生成・評価・OCR・埋め込み）
    ollama pull gpt-oss:20b
    ollama pull deepseek-ocr:latest  # OCR用（vision対応）
    ollama pull nomic-embed-text     # 埋め込み用（または qwen3-embedding:4b）
    ```

3.  **Ollama 接続確認**:
    ```bash
    curl http://localhost:11434/api/tags
    ```
    モデル一覧の JSON が返れば接続成功です。

4.  **アプリケーションの実行**:
    ```bash
    streamlit run app.py
    ```
    *   手順1で作った仮想環境を使う場合:
        ```bash
        ./venv/bin/streamlit run app.py
        ```

5.  **使い方**:
    *   ローカル運用時は、サイドバーで `Provider: Ollama` を選択します。
    *   必要に応じて `Ollama Base URL` を `http://localhost:11434` に設定します。
    *   API プロバイダを使う場合は、サイドバーの `API 設定` にキーを入力します。
    *   PDF をアップロードし、ステップ1 -> ステップ2 -> ステップ3 の順で処理します。
    *   ステップ4 で質問し、ステップ5 で最適化パラメータを調整します。

## 注意事項

**評価結果について**  
ローカル Ollama モデル使用のため、公開データセットの公式ベンチマーク結果と完全一致しない場合があります（評価モデル・推論パラメータ・チャンク設定の差分による）。

**Step 6 一括評価（全流程を一括実行）の補足**  
データセット選択が可能（日本語 PDF・英語テキストなど）。評価はデータセットに応じて日本語／英語プロンプトが自動切り替え。300 件 × 4 ステージのため、環境により 30 分以上かかる場合があります。埋め込み処理は `http://localhost:11434` 固定です。

## ドキュメント

- [起動ガイド（ローカル学習向け）](docs/起動方法.md) - 詳細なセットアップ手順
- [プロンプト定義まとめ](docs/プロンプト定義まとめ.md) - RAG 回答生成・リランキング・評価用プロンプト
- [評価とデータセット](docs/評価とデータセット.md) - 一括評価で利用可能なデータセットと評価方式
- [Web確認手順](docs/OpenWebPage.md) - ブラウザでの動作確認最短手順

## FAQ

**RAG とは？**  
Retrieval-Augmented Generation（検索拡張生成）の略。検索で取得したコンテキストを LLM に渡し、その内容に基づいて回答を生成する仕組みです。

**ChromaDB のデータはどこに保存される？**  
`chroma_db/` ディレクトリにローカル保存されます。アップロードした PDF から構築したベクトルインデックスがここに格納されます。

**Ollama と RAG の連携は？**  
サイドバーで `Provider: Ollama` を選択し、`Ollama Base URL` を `http://localhost:11434` に設定すれば、ローカルの Ollama モデルで RAG 回答生成・埋め込み・評価が可能です。

**Streamlit で PDF をアップロードできない？**  
Step 1 のファイルアップローダーで PDF を選択し、アップロード後に Step 2 でテキスト抽出・チャンク分割を実行してください。ChromaDB がない場合は Step 3 で埋め込みを実行します。

## プロジェクト構成
*   `app.py`: メインの Streamlit アプリケーション。
*   `components/`: UI各ステップのコンポーネント。
*   `services/`: バックエンドのコアロジック (PDF 処理, ChromaDB, LLM 連携)。
*   `chroma_db/`: ベクトルデータベースが保存されるディレクトリ。
