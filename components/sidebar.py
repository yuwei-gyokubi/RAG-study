import streamlit as st
import os
from services import get_ollama_models

def refresh_ollama_models():
    try:
        st.session_state.ollama_models = get_ollama_models()
    except Exception as e:
        st.error("システムエラー")
        st.caption(f"詳細: {e}")

def render_sidebar():
    with st.sidebar:
        st.title("RAG学習エージェント")
        st.caption("学習用ワークフローを順に実行し、検索から回答生成まで確認します。")
        if st.button("一括評価", type="primary", width="stretch", help="一括評価ページへ移動し、デフォルトで実行"):
            st.session_state.current_step = 6
            st.session_state.trigger_full_eval = True
            st.rerun()
        st.markdown("### 学習フロー")
        step_options = {
            1: "1. ドキュメント取込",
            2: "2. 前処理と分割",
            3: "3. ベクトル化",
            4: "4. RAG対話",
            5: "5. 評価と最適化",
            6: "6. 一括評価"
        }
        
        selected_step_label = st.radio(
            "ステップ選択",
            options=list(step_options.values()),
            index=st.session_state.get("current_step", 1) - 1,
            label_visibility="collapsed"
        )
        
        for k, v in step_options.items():
            if v == selected_step_label:
                st.session_state.current_step = k
                break
                
        st.divider()
        
        with st.expander("API設定（Keys & Env）", expanded=False):
            st.caption("ローカル実行時は Ollama、外部モデル利用時は各 API Key を入力します。")
            new_g_openai_key = st.text_input("OpenAI API Key", value=os.getenv("OPENAI_API_KEY", st.session_state.get("global_openai_api_key", "")), type="password", help="Embedding と Chat で利用")
            st.session_state.global_openai_api_key = new_g_openai_key
            
            new_g_openrouter_key = st.text_input("OpenRouter Key", value=os.getenv("OPENROUTER_API_KEY", st.session_state.get("global_openrouter_api_key", "")), type="password", help="外部LLM利用時に設定")
            st.session_state.global_openrouter_api_key = new_g_openrouter_key
            
            new_g_gemini_key = st.text_input("Gemini API Key", value=os.getenv("GEMINI_API_KEY", st.session_state.get("global_gemini_api_key", "")), type="password", help="Google Gemini用")
            st.session_state.global_gemini_api_key = new_g_gemini_key
            
            if st.button("Ollama 更新", help="Ollamaのモデル一覧を再取得します"):
                refresh_ollama_models()
                st.toast("Ollama モデル一覧を更新しました")
