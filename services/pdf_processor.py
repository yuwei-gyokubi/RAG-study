import pypdf
import fitz
import logging
import io
import json
import time
import requests
from typing import List, Dict, Any, Optional, Tuple, Callable

from .ocr_service import describe_image_with_ollama

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def chunk_text(
    text: str, 
    source_name: str, 
    domain: str = "default", 
    chunk_size: int = 800, 
    overlap: int = 100
) -> List[Dict[str, Any]]:
    """テキストを指定サイズでオーバーラップさせながらチャンク分割します。
    
    Args:
        text (str): 分割対象のテキスト。
        source_name (str): メタデータに記録するソース名（ファイル名など）。
        domain (str, optional): データのドメイン。デフォルトは "default"。
        chunk_size (int, optional): チャンクごとの最大文字数。デフォルトは 800。
        overlap (int, optional): 隣接チャンク間の重複文字数。デフォルトは 100。
        
    Returns:
        List[Dict[str, Any]]: チャンク情報のリスト。各要素は id, text, metadata を含みます。
    """
    if not text:
        return []
    
    chunks = []
    start = 0
    text_len = len(text)
    
    chunk_index = 0
    while start < text_len:
        end = start + chunk_size
        chunk_text = text[start:end]
        
        chunks.append({
            "id": f"{source_name}_{chunk_index}",
            "text": chunk_text,
            "metadata": {
                "source": source_name,
                "domain": domain,
                "chunk_index": chunk_index,
            }
        })
        
        start += (chunk_size - overlap)
        chunk_index += 1
        
    return chunks

def extract_and_chunk_pdf(
    file_obj: Any, 
    source_name: str, 
    domain: str = "default", 
    chunk_size: int = 800, 
    overlap: int = 100
) -> List[Dict[str, Any]]:
    """ページごとにテキストを抽出し、ページ情報を保持したままチャンク分割します。
    
    Args:
        file_obj (Any): PDFファイルオブジェクト。
        source_name (str): ソース名。
        domain (str, optional): ドメイン。
        chunk_size (int, optional): チャンクサイズ。
        overlap (int, optional): オーバーラップサイズ。
        
    Returns:
        List[Dict[str, Any]]: チャンクのリスト。各チャンクにはページ番号が含まれます。
    """
    reader = pypdf.PdfReader(file_obj)
    all_chunks = []
    
    for page_num, page in enumerate(reader.pages):
        page_text = page.extract_text()
        if not page_text:
            continue
        
        start = 0
        text_len = len(page_text)
        chunk_index_in_page = 0
        
        while start < text_len:
            end = start + chunk_size
            chunk_text = page_text[start:end]
            
            all_chunks.append({
                "id": f"{source_name}_p{page_num+1}_{chunk_index_in_page}",
                "text": chunk_text,
                "metadata": {
                    "source": source_name,
                    "domain": domain,
                    "page": page_num + 1,
                    "chunk_index": chunk_index_in_page
                }
            })
            
            if end >= text_len:
                break
                
            start += (chunk_size - overlap)
            chunk_index_in_page += 1
            
    return all_chunks


def _sanitize_for_tag(text: str) -> str:
    if text is None:
        return ""
    return text.replace("<", "&lt;").replace(">", "&gt;").strip()


def _build_image_tag(desc: str, page_num: int, image_id: str, bbox_str: str) -> str:
    safe_desc = _sanitize_for_tag(desc)
    return f'<image id="{image_id}" page="{page_num}" bbox="{bbox_str}">{safe_desc}</image>'


def _extract_text_from_block(block: Dict[str, Any]) -> str:
    lines = block.get("lines", [])
    text_lines = []
    for line in lines:
        spans = line.get("spans", [])
        line_text = "".join(span.get("text", "") for span in spans)
        if line_text.strip():
            text_lines.append(line_text)
    return "\n".join(text_lines).strip()


def _bbox_area(bbox: Tuple[float, float, float, float]) -> float:
    if not bbox or len(bbox) != 4:
        return 0.0
    x0, y0, x1, y1 = bbox
    return max(0.0, (x1 - x0) * (y1 - y0))


def _render_page_image(page: Any, bbox: Optional[Tuple[float, float, float, float]] = None, dpi_scale: float = 2.0) -> bytes:
    matrix = fitz.Matrix(dpi_scale, dpi_scale)
    if bbox:
        rect = fitz.Rect(bbox) & page.rect
        if rect.is_empty or rect.width < 1 or rect.height < 1:
            return b""
        pix = page.get_pixmap(matrix=matrix, clip=rect, alpha=False)
    else:
        pix = page.get_pixmap(matrix=matrix, alpha=False)
    if pix.width < 1 or pix.height < 1:
        return b""
    return pix.tobytes("png")


def render_page_with_boxes(
    file_obj: Any,
    page_num: int,
    bboxes: Optional[List[str]] = None,
    dpi_scale: float = 2.0,
    stroke_color: Tuple[float, float, float] = (1, 0, 0),
    stroke_width: float = 2.0
) -> bytes:
    """PDF の指定ページを画像化し、バウンディングボックス(bbox)に枠線を描画してPNGバイト列を返します。
    
    Args:
        file_obj (Any): PDFファイルオブジェクト。
        page_num (int): 描画対象のページ番号（1始まり）。
        bboxes (Optional[List[str]], optional): 描画する枠線のリスト。形式は "x0,y0,x1,y1" または "full"。
        dpi_scale (float, optional): 画像化時の解像度スケール。デフォルトは 2.0。
        stroke_color (Tuple[float, float, float], optional): 枠線の色 (R, G, B)。デフォルトは赤 (1, 0, 0)。
        stroke_width (float, optional): 枠線の太さ。デフォルトは 2.0。
        
    Returns:
        bytes: 生成されたPNG画像のバイト列。エラー時は空バイト列。
    """
    try:
        file_obj.seek(0)
        pdf_bytes = file_obj.read()
        try:
            file_obj.seek(0)
        except Exception:
            pass
        with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
            if page_num < 1 or page_num > len(doc):
                return b""
            page = doc.load_page(page_num - 1)
            if bboxes:
                shape = page.new_shape()
                has_rect = False
                seen = set()
                for bbox_str in bboxes:
                    if not bbox_str:
                        continue
                    if bbox_str == "full":
                        rect = page.rect
                    else:
                        try:
                            parts = [float(p) for p in str(bbox_str).split(",")]
                        except Exception:
                            continue
                        if len(parts) != 4:
                            continue
                        rect = fitz.Rect(parts)
                    rect = rect & page.rect
                    if rect.is_empty or rect.width < 1 or rect.height < 1:
                        continue
                    key = (rect.x0, rect.y0, rect.x1, rect.y1)
                    if key in seen:
                        continue
                    seen.add(key)
                    shape.draw_rect(rect)
                    has_rect = True
                if has_rect:
                    shape.finish(color=stroke_color, width=stroke_width)
                    shape.commit()
            pix = page.get_pixmap(matrix=fitz.Matrix(dpi_scale, dpi_scale), alpha=False)
            if pix.width < 1 or pix.height < 1:
                return b""
            return pix.tobytes("png")
    except Exception as e:
        logger.warning(f"render_page_with_boxes 失敗: {e}")
        return b""


def get_pdf_page_count(pdf_bytes: bytes) -> int:
    """PDF のページ数を返す。"""
    try:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
            return len(doc)
    except Exception:
        return 0


def get_page_blocks_demo_data(
    pdf_bytes: bytes,
    page_num: int,
    source_name: str,
    ocr_model: str = "deepseek-ocr:latest",
    ocr_base_url: str = "http://localhost:11434",
    ocr_prompt: Optional[str] = None,
    ocr_timeout: float = 120.0,
    dpi_scale: float = 2.0,
) -> List[Dict[str, Any]]:
    """
    学習用：指定ページのブロックごとに「そのブロックだけ赤枠の画像」と「テキスト or OCR」を返す。
    ブロックの読順で一つずつ表示する用途。永続保存は行わない。
    Returns:
        [ {"block_index": int, "block_type": "text"|"image", "image_with_box": bytes, "text": str}, ... ]
    """
    result = []
    try:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
            if page_num < 1 or page_num > len(doc):
                return result
            page = doc.load_page(page_num - 1)
            blocks = page.get_text("dict").get("blocks", [])
            sorted_blocks = sorted(
                blocks,
                key=lambda b: (b.get("bbox", [0, 0, 0, 0])[1], b.get("bbox", [0, 0, 0, 0])[0]),
            )
            for idx, block in enumerate(sorted_blocks):
                bbox = block.get("bbox")
                if not bbox or len(bbox) != 4:
                    continue
                bbox_str = ",".join(f"{x:.0f}" for x in bbox)
                b_type = block.get("type", -1)
                img_with_box = render_page_with_boxes(
                    io.BytesIO(pdf_bytes),
                    page_num,
                    bboxes=[bbox_str],
                    dpi_scale=dpi_scale,
                    stroke_color=(1, 0, 0),
                    stroke_width=2.0,
                )
                if b_type == 0:
                    text = _extract_text_from_block(block)
                    text = text or "(テキストなし)"
                    result.append({
                        "block_index": idx,
                        "block_type": "text",
                        "image_with_box": img_with_box,
                        "text": text,
                    })
                elif b_type == 1:
                    block_img = _render_page_image(page, tuple(bbox), dpi_scale=dpi_scale)
                    if block_img and len(block_img) >= 100:
                        ocr_text = describe_image_with_ollama(
                            block_img,
                            model=ocr_model,
                            base_url=ocr_base_url,
                            prompt=ocr_prompt,
                            timeout=ocr_timeout,
                            use_cache=True,
                        )
                        text = (ocr_text or "").strip() or "(OCR 未取得)"
                    else:
                        text = "(画像ブロック・レンダリング失敗)"
                    result.append({
                        "block_index": idx,
                        "block_type": "image",
                        "image_with_box": img_with_box,
                        "text": text,
                    })
    except Exception as e:
        logger.warning(f"get_page_blocks_demo_data 失敗 (page {page_num}): {e}")
    return result


def _chunk_segments(
    segments: List[str],
    source_name: str,
    domain: str,
    page_num: int,
    chunk_size: int,
    overlap: int,
    segment_bboxes: Optional[List[Optional[str]]] = None
) -> List[Dict[str, Any]]:
    if not segments:
        return []

    if segment_bboxes is None:
        segment_bboxes = [None] * len(segments)
    elif len(segment_bboxes) != len(segments):
        raise ValueError("segment_bboxes length must match segments")

    effective_overlap = max(0, min(overlap, max(0, chunk_size - 1)))
    chunks = []
    current_segments = []
    current_bboxes = []
    current_len = 0
    chunk_index = 0
    segments_since_flush = False

    def flush():
        nonlocal current_segments, current_bboxes, current_len, chunk_index, segments_since_flush
        if not current_segments or not segments_since_flush:
            return
        text = "\n".join(current_segments).strip()
        if text:
            contains_images = any("<image" in seg for seg in current_segments)
            bbox_list = [b for b in current_bboxes if b]
            chunks.append({
                "id": f"{source_name}_p{page_num}_c{chunk_index}",
                "text": text,
                "metadata": {
                    "source": source_name,
                    "domain": domain,
                    "page": page_num,
                    "chunk_index": chunk_index,
                    "contains_images": contains_images,
                    "bboxes": json.dumps(bbox_list, ensure_ascii=True)
                }
            })
        if effective_overlap > 0:
            tail_segments = []
            tail_bboxes = []
            tail_len = 0
            for seg, bbox in reversed(list(zip(current_segments, current_bboxes))):
                seg_len = len(seg) + 1
                if tail_segments and tail_len + seg_len > effective_overlap:
                    break
                tail_segments.append(seg)
                tail_bboxes.append(bbox)
                tail_len += seg_len
                if tail_len >= effective_overlap:
                    break
            tail_segments.reverse()
            tail_bboxes.reverse()
        else:
            tail_segments = []
            tail_bboxes = []
        current_segments = tail_segments
        current_bboxes = tail_bboxes
        current_len = sum(len(s) + 1 for s in current_segments)
        chunk_index += 1
        segments_since_flush = False

    for seg, bbox in zip(segments, segment_bboxes):
        seg_len = len(seg) + 1
        if current_segments and current_len + seg_len > chunk_size:
            flush()
        current_segments.append(seg)
        current_bboxes.append(bbox)
        current_len += seg_len
        segments_since_flush = True
        if current_len >= chunk_size:
            flush()

    if current_segments:
        flush()

    return chunks


def extract_and_chunk_pdf_layout(
    file_obj: Any,
    source_name: str,
    domain: str = "default",
    chunk_size: int = 800,
    overlap: int = 100,
    ocr_model: str = "deepseek-ocr:latest",
    ocr_base_url: str = "http://localhost:11434",
    ocr_prompt: Optional[str] = None,
    ocr_timeout: float = 120.0,
    enable_full_page_ocr: bool = True,
    min_text_chars: int = 10,
    dpi_scale: float = 2.0,
        stream_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        stream_delay: float = 0.0,
        max_image_blocks_per_page: int = 10,
        full_page_only: bool = False,
) -> List[Dict[str, Any]]:
    """PDF の版面を解析し、レイアウトに基づいてチャンク分割を行います。
    
    画像領域には OCR を適用し、`<image ...>description</image>` タグを挿入します。
    テキスト情報が極端に少ない（スキャンPDFなど）場合、オプションでページ全体のOCRを試行します。
    
    Args:
        file_obj (Any): PDFファイルオブジェクト。
        source_name (str): ソース名。
        domain (str, optional): ドメイン。
        chunk_size (int, optional): チャンクサイズ。
        overlap (int, optional): オーバーラップサイズ。
        ocr_model (str, optional): OCRモデル名。
        ocr_base_url (str, optional): OCR(Ollama)のベースURL。
        ocr_prompt (str, optional): OCRプロンプト。
        ocr_timeout (float, optional): OCRタイムアウト秒数。
        enable_full_page_ocr (bool, optional): 全ページOCRフォールバックを有効にするか。
        min_text_chars (int, optional): テキスト抽出とみなす最小文字数。これ未満だとOCRフォールバックが発動。
        dpi_scale (float, optional): OCR用画像の解像度スケール。
        stream_callback (Optional[Callable], optional): 進捗状況を受け取るコールバック関数。
        stream_delay (float, optional): ストリーミング時の意図的な遅延（UI可視化用）。
        
    Returns:
        List[Dict[str, Any]]: 生成されたチャンクのリスト。
    """
    file_obj.seek(0)
    pdf_bytes = file_obj.read()
    try:
        file_obj.seek(0)
    except Exception:
        pass
    all_chunks = []

    def emit_stream(kind: str, text: str, bbox: Optional[str], page_num: int, raw: Optional[str] = None, image_bytes: Optional[bytes] = None):
        if not stream_callback:
            return
        data = {
            "page": page_num,
            "source": source_name,
            "kind": kind,
            "text": text,
            "bbox": bbox,
            "raw": raw if raw is not None else text
        }
        if image_bytes:
            data["image_bytes"] = image_bytes
        
        stream_callback(data)
        
        if stream_delay and stream_delay > 0:
            time.sleep(stream_delay)

    def _do_ocr(img_bytes: bytes, block_label: str, page: int, block_idx: Optional[int] = None, block_total: Optional[int] = None) -> str:
        """OCR実行前に進捗を通知し、実行する。長時間ブロックするためユーザーに待機を伝える。"""
        idx_str = f" ({block_idx}/{block_total})" if block_idx is not None and block_total is not None and block_total > 1 else ""
        emit_stream("ocr_start", f"ページ {page} の{block_label}{idx_str} OCR 実行中... (1〜3分/タイムアウト時は次へ)", None, page)
        logger.info("OCR 開始: %s ページ %d", block_label, page)
        desc = describe_image_with_ollama(img_bytes, model=ocr_model, base_url=ocr_base_url, prompt=ocr_prompt, timeout=ocr_timeout)
        logger.info("OCR 完了: ページ %d", page)
        return desc

    total_pages = 0
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        total_pages = len(doc)
        for page_index in range(len(doc)):
            page = doc.load_page(page_index)
            page_num = page_index + 1
            emit_stream("page_start", f"ページ {page_num}/{total_pages} 処理開始", None, page_num)

            if full_page_only:
                # 全ページを1枚の画像としてOCR（公式推奨、ブロック分割なし）
                full_bytes = _render_page_image(page, None, dpi_scale=dpi_scale)
                full_desc = _do_ocr(full_bytes, "全ページ", page_num)
                tag = _build_image_tag(full_desc, page_num, f"p{page_num}_full", "full")
                all_chunks.extend(_chunk_segments([tag], source_name, domain, page_num, chunk_size, overlap, segment_bboxes=["full"]))
                emit_stream("full_page", full_desc, "full", page_num, raw=tag, image_bytes=full_bytes)
                continue

            text_len = 0
            image_blocks = []
            ordered_blocks = []

            blocks = page.get_text("dict").get("blocks", [])

            sorted_blocks = sorted(blocks, key=lambda b: (b.get("bbox", [0, 0, 0, 0])[1], b.get("bbox", [0, 0, 0, 0])[0]))
            for block in sorted_blocks:
                b_type = block.get("type", -1)
                if b_type == 0:
                    text = _extract_text_from_block(block)
                    if text:
                        bbox = block.get("bbox")
                        bbox_str = ",".join(str(int(v)) for v in bbox) if bbox else None
                        ordered_blocks.append(("text", text, bbox_str))
                        text_len += len(text)
                elif b_type == 1:
                    bbox = block.get("bbox")
                    bbox_str = ",".join(str(int(v)) for v in bbox) if bbox else None
                    ordered_blocks.append(("image", block, bbox_str))
                    image_blocks.append(block)

            segments = []
            segment_bboxes = []

            if enable_full_page_ocr and text_len < min_text_chars:
                page_area = _bbox_area((page.rect.x0, page.rect.y0, page.rect.x1, page.rect.y1))
                max_cover = 0.0
                max_block = None
                for ib in image_blocks:
                    bbox = ib.get("bbox")
                    cover = _bbox_area(bbox) / page_area if page_area else 0.0
                    if cover > max_cover:
                        max_cover = cover
                        max_block = ib

                if max_block and max_cover >= 0.7:
                    img_bytes = _render_page_image(page, max_block.get("bbox"), dpi_scale=dpi_scale)
                    desc = _do_ocr(img_bytes, "メイン画像", page_num)
                    tag = _build_image_tag(desc, page_num, f"p{page_num}_full", "full")
                    segments.append(tag)
                    segment_bboxes.append("full")
                    emit_stream("full_page", desc, "full", page_num, raw=tag, image_bytes=img_bytes)
                else:
                    # 複数ブロック時は全ページOCRのみ（N+1回→1回に短縮、第16頁等のハングを回避）
                    full_bytes = _render_page_image(page, None, dpi_scale=dpi_scale)
                    full_desc = _do_ocr(full_bytes, "全ページ", page_num)
                    tag = _build_image_tag(full_desc, page_num, f"p{page_num}_full", "full")
                    segments.append(tag)
                    segment_bboxes.append("full")
                    emit_stream("full_page", full_desc, "full", page_num, raw=tag, image_bytes=full_bytes)
            else:
                n_images = sum(1 for k, _, _ in ordered_blocks if k == "image")
                if n_images > max_image_blocks_per_page:
                    # 画像ブロックが多い頁（例: 56個）は全ページOCR 1回に短縮、数時間→数分
                    full_bytes = _render_page_image(page, None, dpi_scale=dpi_scale)
                    full_desc = _do_ocr(full_bytes, f"全ページ(画像{n_images}個→1回OCR)", page_num)
                    tag = _build_image_tag(full_desc, page_num, f"p{page_num}_full", "full")
                    segments.append(tag)
                    segment_bboxes.append("full")
                    emit_stream("full_page", full_desc, "full", page_num, raw=tag, image_bytes=full_bytes)
                else:
                    image_idx = 0
                    for kind, data, bbox_str in ordered_blocks:
                        if kind == "text":
                            segments.append(data)
                            segment_bboxes.append(bbox_str)
                            emit_stream("text", data, bbox_str, page_num, raw=data)
                        else:
                            bbox = data.get("bbox")
                            img_bytes = _render_page_image(page, bbox, dpi_scale=dpi_scale)
                            desc = _do_ocr(img_bytes, "画像ブロック", page_num, block_idx=image_idx + 1, block_total=n_images)
                            bbox_str = ",".join(str(int(v)) for v in bbox) if bbox else None
                            tag_bbox = bbox_str or "unknown"
                            tag = _build_image_tag(desc, page_num, f"p{page_num}_i{image_idx}", tag_bbox)
                            segments.append(tag)
                            segment_bboxes.append(bbox_str)
                            emit_stream("image", desc, tag_bbox, page_num, raw=tag)
                            image_idx += 1

            all_chunks.extend(_chunk_segments(segments, source_name, domain, page_num, chunk_size, overlap, segment_bboxes=segment_bboxes))

    return all_chunks

def download_pdf_content(url: str) -> Optional[io.BytesIO]:
    """指定された URL から PDF をダウンロードし、BytesIO オブジェクトとして返します。
    
    リトライ処理を含み、失敗時は None を返します。
    
    Args:
        url (str): ダウンロード対象のURL。
        
    Returns:
        Optional[io.BytesIO]: ダウンロードされたPDFデータのバイトストリーム。失敗時は None。
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    }
    max_retries = 2
    for attempt in range(max_retries):
        try:
            response = requests.get(url, headers=headers, timeout=15)
            response.raise_for_status()
            return io.BytesIO(response.content)
        except Exception as e:
            if attempt < max_retries - 1:
                logger.warning(f"ダウンロード再試行中 ({attempt + 1}/{max_retries}): {url}")
                continue
            logger.error(f"PDFダウンロード失敗 ({url}): {e}")
            return None
