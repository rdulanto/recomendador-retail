"""Ingesta: descarga Online Retail II (UCI, CC BY 4.0) y lo deja en data/raw/online_retail_II.csv.

Fuente oficial: https://archive.ics.uci.edu/dataset/502/online+retail+ii (Excel con dos hojas, 2009-2010 y 2010-2011).
Si la UCI no responde, usa una copia en CSV publicada en Hugging Face con las mismas 1,067,371 filas.
"""
from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
DESTINO = RAIZ / "data" / "raw" / "online_retail_II.csv"
UCI = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
ESPEJO = "https://huggingface.co/datasets/attik/Online-Retail-II-UCI/resolve/main/online_retail_II.csv"
FILAS_ESPERADAS = 1_067_371


def _desde_uci() -> pd.DataFrame:
    with urllib.request.urlopen(UCI, timeout=120) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    xlsx = next(n for n in z.namelist() if n.endswith(".xlsx"))
    hojas = pd.read_excel(z.open(xlsx), sheet_name=None, dtype={"Invoice": str, "StockCode": str})
    return pd.concat(hojas.values(), ignore_index=True)


def _desde_espejo() -> pd.DataFrame:
    return pd.read_csv(ESPEJO, dtype={"Invoice": str, "StockCode": str})


def main() -> None:
    if DESTINO.exists():
        print(f"Ya existe {DESTINO.relative_to(RAIZ)}")
        return
    try:
        df = _desde_uci()
        fuente = "UCI"
    except Exception as e:  # la UCI a veces corta descargas grandes
        print(f"UCI no respondió ({e}); uso el espejo.")
        df = _desde_espejo()
        fuente = "espejo"
    if len(df) != FILAS_ESPERADAS:
        raise SystemExit(f"Se esperaban {FILAS_ESPERADAS:,} filas y llegaron {len(df):,}")
    DESTINO.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DESTINO, index=False)
    print(f"{len(df):,} filas desde {fuente} → {DESTINO.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
