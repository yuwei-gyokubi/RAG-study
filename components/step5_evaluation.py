import pandas as pd
import streamlit as st

from services import create_csv_bytes


def render_step5():
    col_config, col_preview = st.columns([0.4, 0.6], gap="large")

    with col_config:
        st.header("Step 5: 評価と最適化")
        st.info("検索と評価の設定を調整し、回答品質の改善余地を確認します。")
        st.caption("学習ポイント: 設定値を1つずつ変え、結果差分を比較します。")

        if "optimization_settings" not in st.session_state:
            st.session_state.optimization_settings = {
                "chunk_size": 512,
                "overlap_ratio": 0.3,
                "top_k": 3,
                "similarity_threshold": 0.5,
                "reranking": True,
                "hybrid_search": False,
                "relaxed_eval": True,
            }
        opt = st.session_state.optimization_settings

        st.subheader("戦略設定")
        st.markdown("**1. 検索パラメータ**")
        opt["chunk_size"] = st.slider("Chunk Size", 200, 1000, opt["chunk_size"], 50, help="小さいほど詳細な検索が可能")
        opt["overlap_ratio"] = st.slider("Overlap Ratio", 0.1, 0.5, opt["overlap_ratio"], 0.05, help="文脈保持のための重複率")
        opt["top_k"] = st.slider("Top-K", 1, 10, opt["top_k"], 1, help="取得するドキュメント数")
        opt["similarity_threshold"] = st.slider(
            "Similarity Threshold",
            0.0,
            1.0,
            float(opt["similarity_threshold"]),
            0.05,
            help="信頼度がこの値以上のコンテキストを優先使用",
        )

        st.markdown("**2. 高度な戦略**")
        opt["reranking"] = st.toggle("Reranking", opt["reranking"], help="LLMによる再ランク付け")
        opt["relaxed_eval"] = st.toggle("Relaxed Eval", opt["relaxed_eval"], help="評価基準を緩和する")

        st.divider()
        st.caption("一括評価（HFデータセット・300件）は専用ページで実行してください。")
        if st.button("一括評価ページへ", width="stretch"):
            st.session_state.current_step = 6
            st.session_state.trigger_full_eval = True
            st.rerun()

    with col_preview:
        st.header("結果と分析")
        st.caption("一括評価の結果は「6. 一括評価」ページで確認できます。")
        summary = st.session_state.get("last_full_eval_summary")
        result_df = st.session_state.get("last_full_eval_df")
        if summary:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Accuracy", f"{summary['accuracy']:.2f}%")
            c2.metric("Correct / Total", f"{summary['correct']} / {summary['total']}")
            c3.metric("Indexed Chunks", summary["chunks"])
            c4.metric("Elapsed", f"{summary['elapsed_sec']:.1f}s")
            st.caption(f"Batch ID: {summary['batch_id']} / Documents: {summary['documents']}")

        if isinstance(result_df, pd.DataFrame) and not result_df.empty:
            st.markdown("### 評価結果（最新実行）")
            st.dataframe(result_df, width="stretch", hide_index=True)
            st.download_button(
                "結果CSVをダウンロード",
                data=create_csv_bytes(result_df).getvalue(),
                file_name="ollama_full_pipeline_eval_results.csv",
                mime="text/csv",
                width="stretch",
            )
