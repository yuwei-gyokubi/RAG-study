import io
import pandas as pd


def create_csv_bytes(df: pd.DataFrame) -> io.BytesIO:
    """
    DataFrame を CSV (UTF-8 with BOM for Excel) として BytesIO に変換。
    """
    buf = io.BytesIO()
    df.to_csv(buf, index=False, encoding="utf-8-sig")
    buf.seek(0)
    return buf
