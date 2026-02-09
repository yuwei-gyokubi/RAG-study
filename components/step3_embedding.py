import streamlit as st
from services import (
    get_collection, 
    add_documents_to_chroma, 
    query_chroma, 
    get_unique_documents,
    delete_document_from_chroma
)

def render_step3():
    col_config, col_preview = st.columns([0.4, 0.6], gap="large")

    with col_config:
        st.header("Step 3: ベクトル化")
        st.info("チャンクを埋め込みベクトルに変換し、検索可能な形で保存します。")
        st.caption("学習ポイント: 埋め込みモデルの選択で検索品質が変わります。")
        if not st.session_state.get("chunks_buffer"):
            st.warning("チャンクがありません。**Step 2** で「分割実行」をクリックし、処理が完了してからこのステップに戻ってください。")
        
        st.subheader("ベクトル化設定")
        ep = st.radio("Provider（埋め込み元）", ["Ollama", "OpenAI"], horizontal=True, help="Embeddingsの実行先")
        
        if ep == "Ollama":
            all_models = st.session_state.ollama_models or []
            opts = [m for m in all_models if "embed" in m.lower()]
            if not opts:
                opts = ["qwen3-embedding:4b", "nomic-embed-text"]
            prev = st.session_state.get("emb_model_selection")
            idx = opts.index(prev) if prev in opts else 0
            em = st.selectbox("Model", options=opts, index=idx, help="Ollamaの埋め込みモデル（embed を含むモデルのみ表示）")
        else:
            em = st.text_input("Model", value="text-embedding-3-small", help="OpenAIのEmbeddingモデル")
            
        metric = st.selectbox("距離尺度（Metric）", ["cosine", "l2", "ip"], help="ベクトル間の類似度計算方法")
        
        st.session_state.emb_provider_selection = ep.lower()
        st.session_state.emb_model_selection = em
        st.session_state.distance_metric = metric
        
        st.markdown("---")
        if st.button("DBへ保存", type="primary", width="stretch"):
             if not st.session_state.chunks_buffer:
                 st.error("チャンクがありません。Step 2を実行してください。")
                 st.caption("**進め方**: Step 1 で PDF を取込 → Step 2 で「分割実行」をクリック → 処理完了後、この Step 3 で「DBへ保存」が利用可能になります。")
             else:
                 st.session_state.indexing_active = True

    with col_preview:
        st.header("検索テスト")
        st.caption("保存後に簡易検索し、埋め込み品質を確認します。")
        
        if st.session_state.get("indexing_active"):
            st.session_state.indexing_active = False
            with st.status("ベクトル化進行", expanded=True) as status:
                chunks = st.session_state.chunks_buffer
                batch_size = 10
                coll = get_collection(st.session_state.chroma_client, 
                                      embedding_provider=ep.lower(), 
                                      openai_api_key=st.session_state.global_openai_api_key, 
                                      embedding_model=em,
                                      distance_metric=metric,
                                      ollama_base_url=st.session_state.get("ocr_base_url", "http://localhost:11434"),
                                      embedding_timeout=float(st.session_state.get("ocr_timeout", 600)))
                pb = st.progress(0)
                try:
                    for i in range(0, len(chunks), batch_size):
                        batch = chunks[i:i + batch_size]
                        add_documents_to_chroma(coll, batch)
                        pb.progress(min((i+batch_size)/len(chunks), 1.0))
                    status.update(label="完了！", state="complete")
                    st.session_state.index_stats["chunks"] = coll.count()
                    st.rerun()
                except Exception as e:
                    status.update(label="システムエラー", state="error")
                    st.error("システムエラー")
                    st.caption(f"詳細: {e}")

        st.caption("正しく保存されたか検索して確認できます。")
        test_query = st.text_input("テスト検索クエリ", placeholder="例：売上推移はどうですか？", help="DB内を検索します")
        
        if test_query:
            coll = get_collection(st.session_state.chroma_client, 
                                  embedding_provider=st.session_state.get("emb_provider_selection", "ollama"),
                                  openai_api_key=st.session_state.global_openai_api_key,
                                  embedding_model=st.session_state.get("emb_model_selection", "text-embedding-3-small"),
                                  ollama_base_url=st.session_state.get("ocr_base_url", "http://localhost:11434"),
                                  embedding_timeout=float(st.session_state.get("ocr_timeout", 600)))
            res = query_chroma(coll, test_query, k=3)
            
            st.markdown("### 検索結果")
            if res['documents']:
                for i, doc in enumerate(res['documents'][0]):
                    dist = res['distances'][0][i] if 'distances' in res else 0
                    with st.expander(f"結果 {i+1}（Dist: {dist:.4f}）", expanded=True):
                        st.markdown(doc)
            else:
                st.warning("検索結果がありません。")
