import streamlit as st
from services import get_collection, query_chroma, generate_answer

def render_step4():
    """ステップ4: チャット画面"""
    col_config, col_preview = st.columns([0.4, 0.6], gap="large")

    with col_config:
        st.header("Step 4: RAG対話")
        st.info("検索コンテキストを参照して回答を生成し、根拠の妥当性を確認します。")
        st.caption("学習ポイント: Top-K と閾値で参照根拠の質が変化します。")
        
        st.subheader("LLM 設定")
        llm_prov = st.radio("Provider（生成元）", ["Gemini", "OpenRouter", "Ollama"], horizontal=True, help="回答生成LLMの実行先")
        
        if llm_prov == "Gemini":
            llm_model = st.selectbox("Model", ["gemini-1.5-flash", "gemini-1.5-pro", "gemini-2.0-flash-exp"], help="Google Gemini")
        elif llm_prov == "Ollama":
            llm_model = st.selectbox("Model", options=st.session_state.ollama_models or ["llama3"], help="ローカルLLM")
        else:
            llm_model = st.text_input("Model", value="openai/gpt-4o-mini", help="OpenRouter経由モデル")
            
        st.divider()
        st.subheader("学習オプション")
        include_thought = st.toggle("思考プロセスを表示 (CoT)", value=False, help="LLMの推論過程を出力に含めます")
        show_inspector = st.toggle("プロンプトを表示", value=True, help="実際に送信されたプロンプトを確認できます")
        
        st.session_state.include_thought = include_thought
        st.session_state.show_inspector = show_inspector

    with col_preview:
        st.subheader("チャット画面")
        chat_container = st.container(height=500)
        
        for msg in st.session_state.messages:
            with chat_container.chat_message(msg["role"]):
                st.markdown(msg["content"])
        
        if prompt := st.chat_input("質問を入力してください..."):
            st.session_state.messages.append({"role": "user", "content": prompt})
            with chat_container.chat_message("user"):
                st.markdown(prompt)
                
            with chat_container.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    from services.llm_service import calculate_confidence, estimate_usage, rerank_documents

                    opt = st.session_state.get("optimization_settings", {})
                    top_k = int(opt.get("top_k", 5))
                    similarity_threshold = float(opt.get("similarity_threshold", 0.0))
                    embedding_provider = st.session_state.get("emb_provider_selection", "ollama")
                    distance_metric = st.session_state.get("distance_metric", "cosine")

                    coll = get_collection(
                        st.session_state.chroma_client,
                        embedding_provider=embedding_provider,
                        openai_api_key=st.session_state.get("global_openai_api_key"),
                        embedding_model=st.session_state.get("emb_model_selection", "text-embedding-3-small"),
                        distance_metric=distance_metric,
                        ollama_base_url=st.session_state.get("ocr_base_url", "http://localhost:11434"),
                        embedding_timeout=float(st.session_state.get("ocr_timeout", 600)),
                    )
                    search_res = query_chroma(coll, prompt, k=top_k)

                    raw_docs = (search_res.get("documents") or [[]])[0]
                    raw_distances = (search_res.get("distances") or [[]])[0]
                    scored_contexts = []
                    for i, doc in enumerate(raw_docs):
                        dist = raw_distances[i] if i < len(raw_distances) else 0.0
                        conf = calculate_confidence(dist, metric=distance_metric)
                        scored_contexts.append({"doc": doc, "dist": dist, "conf": conf})

                    if llm_prov == "OpenRouter":
                        token = st.session_state.global_openrouter_api_key
                    elif llm_prov == "Gemini":
                        token = st.session_state.global_gemini_api_key
                    else:
                        token = "ollama"

                    filtered_contexts = [x["doc"] for x in scored_contexts if x["conf"] >= similarity_threshold]
                    if not filtered_contexts and scored_contexts:
                        filtered_contexts = [x["doc"] for x in scored_contexts]

                    if opt.get("reranking") and filtered_contexts:
                        rerank_res = rerank_documents(
                            prompt,
                            filtered_contexts,
                            api_key=token,
                            provider=llm_prov.lower(),
                            model=llm_model,
                        )
                        final_contexts = rerank_res["reranked"]
                    else:
                        final_contexts = filtered_contexts

                    if not final_contexts:
                        st.warning("検索コンテキストが見つかりませんでした。Step 2/3 でデータ登録を確認してください。")
                        return

                    ph = st.empty()
                    full_ans = ""
                    prompt_capture = {}
                    try:
                        for chunk in generate_answer(
                            prompt,
                            final_contexts,
                            token,
                            model=llm_model,
                            provider=llm_prov.lower(),
                            stream=True,
                            include_thought=include_thought,
                            prompt_capture=prompt_capture,
                        ):
                            full_ans += chunk
                            ph.markdown(full_ans + "▌")
                        
                        display_ans = full_ans
                        thought_content = ""
                        if "<thought>" in full_ans and "</thought>" in full_ans:
                            import re
                            match = re.search(r"<thought>(.*?)</thought>", full_ans, re.DOTALL)
                            if match:
                                thought_content = match.group(1).strip()
                                display_ans = re.sub(r"<thought>.*?</thought>", "", full_ans, flags=re.DOTALL).strip()
                        
                        ph.markdown(display_ans)
                        st.session_state.messages.append({"role": "assistant", "content": display_ans})
                        st.session_state.last_full_prompt = prompt_capture
                        
                        if thought_content:
                            with st.expander("思考プロセス (Chain of Thought)", expanded=False):
                                st.info(thought_content)

                        usage_base = prompt_capture.get("full", "")
                        usage = estimate_usage(usage_base + full_ans)
                        st.caption(f"推定消費: {usage['tokens']} tokens / コスト: ${usage['cost_usd']:.5f}")

                        with st.expander("検索コンテキスト & 信頼度", expanded=False):
                            st.caption(f"Top-K: {top_k} / 閾値: {similarity_threshold:.2f} / 使用コンテキスト: {len(final_contexts)}")
                            if opt.get("reranking"):
                                st.markdown("**リランキング後のコンテキスト**")
                                for d in final_contexts:
                                    st.text(d[:300] + "...")
                                st.divider()
                                st.markdown("**元の検索結果 (Top-K)**")

                            for i, item in enumerate(scored_contexts):
                                d = item["doc"]
                                dist = item["dist"]
                                conf = item["conf"]
                                st.markdown(f"**Chunk {i+1}** (信頼度: {conf*100:.1f}%)")
                                st.text(d[:200] + "...")
                        
                        if st.session_state.get("show_inspector"):
                            with st.expander("送信プロンプト詳細", expanded=False):
                                st.markdown("**システムプロンプト**")
                                st.code(prompt_capture.get("system", ""), language=None)
                                st.markdown("**ユーザープロンプト**")
                                st.code(prompt_capture.get("user", ""), language=None)

                    except Exception as e:
                        st.error("システムエラー")
                        st.caption(f"詳細: {e}")
