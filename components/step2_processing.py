import streamlit as st
import base64
from services import (
    extract_and_chunk_pdf,
    extract_and_chunk_pdf_layout,
)

def render_step2():
    """ステップ2: チャンク分割画面"""
    col_config, col_preview = st.columns([0.4, 0.6], gap="large")

    with col_config:
        st.header("Step 2: 前処理と分割")
        st.info("版面解析とチャンク分割を調整し、検索しやすいデータ単位を作成します。")
        st.caption("学習ポイント: Chunk Size と Overlap は検索精度と速度の主要因です。")

        st.subheader("分割設定")
        chunk_size = st.number_input("チャンクサイズ (文字数)", 100, 2000, 512, 50, help="1つのチャンクの最大文字数")
        chunk_overlap = st.number_input("オーバーラップ (文字数)", 0, 500, 150, 10, help="隣接するチャンクと重複させる文字数")

        default_domain = "finance"
        if st.session_state.get("uploaded_file_list") and "file_domain_map" in st.session_state:
            f0 = st.session_state.uploaded_file_list[0]
            if f0.name in st.session_state.file_domain_map:
                default_domain = st.session_state.file_domain_map[f0.name]
        chunk_domain = st.text_input("ドメイン (Domain)", value=default_domain, help="データの分野")

        with st.expander("リアルタイム分割プレビュー", expanded=False):
            st.caption("設定変更が分割にどう影響するか確認できます。")
            test_text = st.text_area("テストテキスト", value="これは RAG システムのテスト用テキストです。チャンクサイズとオーバーラップを調整すると、どのように分割されるかが以下にリアルタイムで表示されます。学習者はこの挙動を見て適切なパラメータを判断します。", height=100)
            if test_text:
                from services.pdf_processor import chunk_text
                preview_chunks = chunk_text(test_text, "preview", domain=chunk_domain, chunk_size=chunk_size, overlap=chunk_overlap)
                for i, c in enumerate(preview_chunks):
                    st.markdown(f"**チャンク {i+1}**（{len(c['text'])} 文字）")
                    st.code(c['text'], language=None)

        st.divider()
        st.subheader("OCR解析設定")
        use_layout_ocr = st.toggle("版面解析 (Layout) + OCR", value=st.session_state.use_layout_ocr, help="画像や図表を含む高度な解析を行なう")
        full_page_only = st.toggle(
            "全ページを1枚としてOCR（推奨）",
            value=st.session_state.get("ocr_full_page_only", True),
            help="1頁=1画像=1回OCR。表・図が多いPDFで安定。Layout解析をスキップ。"
        )
        st.session_state.ocr_full_page_only = full_page_only

        ocr_model_options = ["deepseek-ocr:latest", "PaddleOCR-VL-1.5", "llama3.2-vision:latest", "llava:latest"]
        curr_ocr = st.session_state.ocr_model
        if curr_ocr not in ocr_model_options:
            ocr_model_options.insert(0, curr_ocr)

        ocr_model = st.selectbox(
            "OCRモデル",
            options=ocr_model_options,
            index=ocr_model_options.index(curr_ocr) if curr_ocr in ocr_model_options else 0,
            help="Vision対応モデルを選択",
        )

        ocr_url = st.text_input("Ollama Base URL", value=st.session_state.ocr_base_url, help="Ollama APIエンドポイント")
        ocr_timeout_sec = st.number_input(
            "OCRタイムアウト(秒)",
            min_value=60,
            max_value=600,
            value=st.session_state.get("ocr_timeout", 180),
            step=30,
            help="1回のOCR最大待機秒。特定ページで繰り返しハングする場合は 90〜120 に短縮するとタイムアウト後スキップして次へ進む。"
        )
        st.session_state.ocr_timeout = ocr_timeout_sec
        full_page_fallback = st.toggle("全ページOCRフォールバック", value=st.session_state.ocr_full_page_fallback, help="テキスト抽出失敗時にページ全体をOCR")
        stream_enabled = st.toggle("プロセス可視化を有効化", value=st.session_state.ocr_stream_enabled, help="解析の途中経過を表示")

        # OCRプロンプト（DeepSeek-OCR公式推奨。Ollamaは画像をimages引数で渡すためプロンプトは指示のみ）
        OCR_PROMPT_PRESETS = {
            "Free OCR（公式推奨）": "Free OCR.",
            "Markdown変換": "<|grounding|>Convert the document to markdown.",
            "図表解析": "Parse the figure.",
            "簡潔OCR": "Extract the text in the image.",
            "カスタム": None,
        }
        current_prompt = st.session_state.get("ocr_prompt", "")
        preset_match = next((k for k, v in OCR_PROMPT_PRESETS.items() if v and v == current_prompt), None)
        preset_choice = st.selectbox(
            "OCRプロンプト",
            options=list(OCR_PROMPT_PRESETS.keys()),
            index=list(OCR_PROMPT_PRESETS.keys()).index(preset_match) if preset_match else 0,
            help="Free OCR: 公式推奨・純粋テキスト抽出。Markdown: 構造保持。図表解析: 表・図向け。",
        )
        if preset_choice == "カスタム":
            ocr_prompt_val = st.text_area(
                "OCRプロンプト（カスタム）",
                value=current_prompt,
                height=120,
                help="Ollamaは画像を別途渡すため、プロンプトは指示文のみ。例: Free OCR.",
            )
        else:
            ocr_prompt_val = OCR_PROMPT_PRESETS[preset_choice]
        st.session_state.ocr_prompt = ocr_prompt_val

        st.session_state.use_layout_ocr = use_layout_ocr
        st.session_state.ocr_model = ocr_model
        st.session_state.ocr_base_url = ocr_url
        st.session_state.ocr_full_page_fallback = full_page_fallback
        st.session_state.ocr_stream_enabled = stream_enabled

        st.markdown("---")
        if st.button("分割実行", type="primary", width="stretch"):
            if not st.session_state.get("uploaded_file_list"):
                st.error("ファイルがありません。Step 1 に戻ってください。")
            else:
                st.session_state.processing_active = True

    with col_preview:
        st.header("可視化プレビュー")
        st.caption("解析の過程を確認し、設定値の妥当性を判断します。")

        if st.session_state.get("processing_active", False):
            files = st.session_state.uploaded_file_list
            st.session_state.processing_active = False

            if st.session_state.use_layout_ocr:
                with st.status("版面解析・チャンク分割中... (OCR は1ページあたり1〜3分かかることがあります)", expanded=True) as status:
                    prog = st.progress(0.0)
                    col_s1, col_s2 = st.columns(2)
                    img_spot = col_s2.empty()
                    txt_spot = col_s1.empty()
                    stream_preview_cache = []

                    def _stream_callback(evt):
                        page = evt.get("page")
                        kind = evt.get("kind")
                        text = evt.get("text", "")
                        image_bytes = evt.get("image_bytes")
                        if kind not in ("ocr_start", "page_start"):
                            stream_preview_cache.append({"page": page, "kind": kind, "text": text, "image_bytes": image_bytes})
                        is_ocr_wait = kind == "ocr_start"
                        is_page_start = kind == "page_start"
                        color = "#f59e0b" if is_ocr_wait else "#22c55e" if is_page_start else "#569cd6"
                        label = "OCR 実行中" if is_ocr_wait else "開始" if is_page_start else kind.upper()
                        log_md = f"""
                        <div style="font-family: monospace; font-size: 0.8rem; background: #1e1e1e; color: #d4d4d4; padding: 10px; border-radius: 5px;">
                            <div style="color: {color}; font-weight: bold;">[Page {page}] {label}</div>
                            <div style="margin-top: 5px; white-space: pre-wrap;">{text[:300] + ("..." if len(text) > 300 else "")}</div>
                        </div>
                        """
                        txt_spot.markdown(log_md, unsafe_allow_html=True)
                        if image_bytes:
                            b64 = base64.b64encode(image_bytes).decode("utf-8")
                            img_spot.markdown(
                                f'<img src="data:image/png;base64,{b64}" style="max-width:100%; max-height:400px; object-fit:contain;" />',
                                unsafe_allow_html=True,
                            )

                    all_chunks = []
                    try:
                        for i, f in enumerate(files):
                            status.write(f"処理中: {f.name}")
                            f.seek(0)
                            chunks = extract_and_chunk_pdf_layout(
                                f, f.name, domain=chunk_domain, chunk_size=chunk_size, overlap=chunk_overlap,
                                ocr_model=st.session_state.ocr_model, ocr_base_url=st.session_state.ocr_base_url,
                                ocr_prompt=st.session_state.get("ocr_prompt"),
                                ocr_timeout=st.session_state.get("ocr_timeout", 180),
                                enable_full_page_ocr=st.session_state.ocr_full_page_fallback,
                                stream_callback=_stream_callback,
                                stream_delay=0.1 if st.session_state.ocr_stream_enabled else 0,
                                full_page_only=st.session_state.get("ocr_full_page_only", True),
                            )
                            all_chunks.extend(chunks)
                            prog.progress((i + 1) / len(files))

                        st.session_state.chunks_buffer = all_chunks
                        st.session_state.stream_preview_cache = stream_preview_cache
                        status.update(label=f"完了！ {len(all_chunks)} チャンク生成", state="complete")
                    except Exception as e:
                        status.update(label="システムエラー", state="error")
                        st.error("システムエラー")
                        st.caption(f"詳細: {e}")
            else:
                with st.status("チャンク分割中...", expanded=True) as status:
                    all_chunks = []
                    try:
                        st.session_state.pop("stream_preview_cache", None)
                        for f in files:
                            f.seek(0)
                            all_chunks.extend(
                                extract_and_chunk_pdf(
                                    f, f.name, domain=chunk_domain, chunk_size=chunk_size, overlap=chunk_overlap
                                )
                            )
                        st.session_state.chunks_buffer = all_chunks
                        status.update(label=f"完了！ {len(all_chunks)} チャンク", state="complete")
                    except Exception as e:
                        status.update(label="システムエラー", state="error")
                        st.error("システムエラー")
                        st.caption(f"詳細: {e}")

        if st.session_state.get("chunks_buffer"):
            st.success(f"生成チャンク数: {len(st.session_state.chunks_buffer)}")

            # チャンク一覧・回放（再解析せず已有データを順に表示。画像付きブロックがあれば表示）
            chunks = st.session_state.chunks_buffer
            stream_cache = st.session_state.get("stream_preview_cache", [])
            with st.expander("チャンク一覧・回放", expanded=True):
                st.caption("解析済みチャンクを確認します。再生は再解析せず、既に生成された結果を順に表示します。")
                st.markdown("**一覧**")
                for i, c in enumerate(chunks[:20]):
                    meta = c.get("metadata", {})
                    st.caption(f"{i+1}. {meta.get('source', '')} p.{meta.get('page', '')} — {len(c.get('text', ''))} 文字")
                if len(chunks) > 20:
                    st.caption(f"... 他 {len(chunks)-20} 件")
                st.divider()
                playback_interval = st.slider("再生間隔 (秒)", 0.5, 3.0, 1.0, 0.1, help="チャンク間の表示間隔")
                col_play, col_stop, _ = st.columns([1, 1, 2])
                with col_play:
                    if st.button("再生開始", key="playback_start"):
                        st.session_state.playback_active = True
                        st.session_state.playback_idx = 0
                        st.session_state.playback_use_stream = bool(stream_cache)
                        st.rerun()
                with col_stop:
                    if st.button("再生停止", key="playback_stop"):
                        st.session_state.playback_active = False
                        st.session_state.pop("playback_idx", None)
                        st.session_state.pop("playback_use_stream", None)
                        st.rerun()

                if st.session_state.get("playback_active", False):
                    run_every_sec = playback_interval if playback_interval > 0 else None
                    @st.fragment(run_every=run_every_sec)
                    def _playback_fragment():
                        if not st.session_state.get("playback_active", False):
                            return
                        pb_idx = st.session_state.get("playback_idx", 0)
                        use_stream = st.session_state.get("playback_use_stream", False)
                        if use_stream and pb_idx < len(stream_cache):
                            item = stream_cache[pb_idx]
                            st.markdown(f"**ブロック {pb_idx+1} / {len(stream_cache)}** — ページ {item.get('page', '')} ({item.get('kind', '')})")
                            col_img, col_txt = st.columns([1, 1])
                            with col_img:
                                if item.get("image_bytes"):
                                    st.image(item["image_bytes"], width="stretch")
                                else:
                                    st.caption("（テキストブロック）")
                            with col_txt:
                                st.text_area("抽出テキスト / OCR", value=item.get("text", ""), height=280, key=f"playback_txt_{pb_idx}")
                            st.session_state.playback_idx = pb_idx + 1
                        elif use_stream and pb_idx >= len(stream_cache):
                            st.success("再生完了")
                            st.session_state.playback_active = False
                            st.session_state.pop("playback_idx", None)
                            st.session_state.pop("playback_use_stream", None)
                        elif not use_stream and pb_idx < len(chunks):
                            c = chunks[pb_idx]
                            meta = c.get("metadata", {})
                            st.markdown(f"**チャンク {pb_idx+1} / {len(chunks)}** — {meta.get('source', '')} (p.{meta.get('page', '')})")
                            st.text_area("抽出テキスト", value=c.get("text", ""), height=280, key=f"playback_txt_{pb_idx}")
                            st.session_state.playback_idx = pb_idx + 1
                        else:
                            st.success("再生完了")
                            st.session_state.playback_active = False
                            st.session_state.pop("playback_idx", None)
                            st.session_state.pop("playback_use_stream", None)
                    _playback_fragment()
                else:
                    st.caption("上記「再生開始」でチャンクを順に表示します。" + ("画像付きブロック単位で再生できます。" if stream_cache else ""))

            with st.expander("チャンク確認", expanded=False):
                if "chunk_preview_idx" not in st.session_state:
                    st.session_state.chunk_preview_idx = 0
                max_idx = len(st.session_state.chunks_buffer) - 1
                c_prev, c_page, c_next = st.columns([1, 2, 1])

                if c_prev.button("前へ", key="cp_prev", disabled=st.session_state.chunk_preview_idx <= 0):
                    st.session_state.chunk_preview_idx -= 1
                    st.rerun()
                if c_next.button("次へ", key="cp_next", disabled=st.session_state.chunk_preview_idx >= max_idx):
                    st.session_state.chunk_preview_idx += 1
                    st.rerun()

                idx = st.session_state.chunk_preview_idx
                chunk = st.session_state.chunks_buffer[idx]
                st.markdown(f"**チャンク {idx+1}/{max_idx+1}**")
                st.json(chunk["metadata"])
                st.text_area("内容", chunk["text"], height=200)
                if "bboxes" in chunk["metadata"]:
                    st.info("このチャンクには画像/図表情報が含まれています")
