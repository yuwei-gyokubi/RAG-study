import streamlit as st
import pandas as pd
from services import (
    download_pdf_content,
    get_collection,
    get_unique_documents,
    delete_document_from_chroma
)

def render_step1():
    col_config, col_preview = st.columns([0.4, 0.6], gap="large")

    with col_config:
        st.header("Step 1: ドキュメント取込")
        st.info("学習対象PDFを読み込み、後続の前処理と検索に使う入力を準備します。")
        st.caption("学習ポイント: データ品質が検索精度に直結します。")
        
        uploaded_files = st.file_uploader(
            "PDF ファイルをアップロード", 
            type=["pdf"], 
            accept_multiple_files=True,
            help="解析したいPDFを選択してください"
        )
        
        if st.button("解析リストに追加", type="primary", width="stretch", help="選択したファイルを解析待ちリストに追加します"):
            if uploaded_files:
                st.session_state.uploaded_file_list = uploaded_files
                st.toast(f"{len(uploaded_files)} 件のファイルを追加しました")
            else:
                st.warning("ファイルを選択してください。")
        
        st.divider()
        st.subheader("サンプルデータ")
        sample_count = st.slider(
            "ダウンロード件数",
            min_value=1,
            max_value=300,
            value=3,
            step=1,
            help="Hugging Face から取得するPDF件数を指定します。"
        )
        if st.button("Hugging Face からロード", width="stretch", help="評価用データセットのPDFサンプルをダウンロードします"):
            with st.status("サンプルをダウンロード中...") as status:
                try:
                    csv_url = "https://huggingface.co/datasets/allganize/RAG-Evaluation-Dataset-JA/resolve/main/documents.csv"
                    df_docs = pd.read_csv(csv_url)
                    sample_list = df_docs.head(sample_count)
                    remote_files = []
                    for _, row in sample_list.iterrows():
                        status.write(f"Downloading: {row['file_name']}...")
                        pdf_data = download_pdf_content(row['url'])
                        if pdf_data:
                            pdf_data.name = row['file_name']
                            remote_files.append(pdf_data)
                    st.session_state.uploaded_file_list = remote_files
                    st.session_state.file_domain_map = {row['file_name']: row['domain'] for _, row in sample_list.iterrows()}
                    status.update(label="完了", state="complete")
                    st.rerun()
                except Exception as e:
                    st.error("システムエラー")
                    st.caption(f"詳細: {e}")

    with col_preview:
        st.subheader("現在のドキュメント")
        st.caption("処理待ちと登録済みを分けて確認します。")
        
        if st.session_state.uploaded_file_list:
            st.markdown(f"**処理待ち ({len(st.session_state.uploaded_file_list)})**")
            files_df = pd.DataFrame([f.name for f in st.session_state.uploaded_file_list], columns=["File Name"])
            st.dataframe(files_df, width="stretch", hide_index=True)
        
        st.divider()
        
        st.markdown("**データベース登録済み**")
        coll = get_collection(st.session_state.chroma_client, embedding_provider=st.session_state.get("emb_provider_selection", "ollama"),
                             ollama_base_url=st.session_state.get("ocr_base_url", "http://localhost:11434"),
                             embedding_timeout=float(st.session_state.get("ocr_timeout", 180)))
        st.session_state.indexed_docs = get_unique_documents(coll)
        
        if st.session_state.indexed_docs:
            for doc_name in st.session_state.indexed_docs:
                c1, c2 = st.columns([0.8, 0.2])
                c1.success(f"{doc_name}")
                if c2.button("削除", key=f"del_{doc_name}", help="削除"):
                    if delete_document_from_chroma(coll, doc_name):
                        st.session_state.indexed_docs.remove(doc_name)
                        st.rerun()
        else:
            st.info("登録済みのドキュメントはありません。")
