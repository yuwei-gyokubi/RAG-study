import logging
import os
import warnings

# use_container_width 廃止予定の警告を抑制（width="stretch" へ移行済み）
warnings.filterwarnings("ignore", message=".*use_container_width.*")

import streamlit as st
from dotenv import load_dotenv

# バックグラウンドスレッド実行時の "missing ScriptRunContext" 警告を抑制（評価ワーカー用）
def _filter_scriptruncontext(record):
    return "ScriptRunContext" not in (record.getMessage() or "")

# use_container_width 廃止予定の警告を抑制（width="stretch" へ移行済み）
def _filter_use_container_width(record):
    msg = record.getMessage() or ""
    return "use_container_width" not in msg

logging.getLogger().addFilter(_filter_scriptruncontext)
logging.getLogger("streamlit").addFilter(_filter_use_container_width)
for _name in ("streamlit", "streamlit.runtime"):
    logging.getLogger(_name).addFilter(_filter_scriptruncontext)

from services import (
    get_chroma_client,
    get_ollama_models
)

from components.sidebar import render_sidebar
from components.step1_import import render_step1
from components.step2_processing import render_step2
from components.step3_embedding import render_step3
from components.step4_chat import render_step4
from components.step5_evaluation import render_step5
from components.step6_batch_eval import render_step6

load_dotenv()

st.set_page_config(
    page_title="RAG学習システム - 設定と検証",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

css_path = os.path.join(os.path.dirname(__file__), "ui/ui_styles.css")
if os.path.exists(css_path):
    with open(css_path, "r") as f:
        css_content = f.read()
    st.markdown(f"<style>{css_content}</style>", unsafe_allow_html=True)

if "current_step" not in st.session_state:
    st.session_state.current_step = 1
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chroma_client" not in st.session_state:
    st.session_state.chroma_client = get_chroma_client()
if "chunks_buffer" not in st.session_state:
    st.session_state.chunks_buffer = []
if "uploaded_file_list" not in st.session_state:
    st.session_state.uploaded_file_list = []
if "index_stats" not in st.session_state:
     st.session_state.index_stats = {"chunks": 0, "updated": "-"}
if "use_layout_ocr" not in st.session_state:
    st.session_state.use_layout_ocr = True
if "ocr_full_page_fallback" not in st.session_state:
    st.session_state.ocr_full_page_fallback = True
if "ocr_model" not in st.session_state:
    st.session_state.ocr_model = "deepseek-ocr:latest"
if "ocr_base_url" not in st.session_state:
    st.session_state.ocr_base_url = "http://localhost:11434"
if "ocr_timeout" not in st.session_state:
    st.session_state.ocr_timeout = 180
if "ocr_prompt" not in st.session_state:
    st.session_state.ocr_prompt = "Free OCR."
if "ocr_stream_enabled" not in st.session_state:
    st.session_state.ocr_stream_enabled = True
if "ollama_models" not in st.session_state:
    st.session_state.ollama_models = get_ollama_models()

render_sidebar()

step = st.session_state.current_step

if step == 1:
    render_step1()
elif step == 2:
    render_step2()
elif step == 3:
    render_step3()
elif step == 4:
    render_step4()
elif step == 5:
    render_step5()
elif step == 6:
    render_step6()
