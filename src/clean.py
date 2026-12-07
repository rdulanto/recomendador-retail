"""Limpieza: de 1.07 millones de líneas de factura a compras válidas de clientes identificados.

Cada regla queda registrada con cuántas filas elimina (reports/limpieza.json), para poder explicarla.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
CRUDO = RAIZ / "data" / "raw" / "online_retail_II.csv"
LIMPIO = RAIZ / "data" / "processed" / "compras.parquet"
REPORTE = RAIZ / "reports" / "limpieza.json"

# Códigos que no son productos: envío, comisiones, ajustes, muestras.
NO_PRODUCTO = {"POST", "DOT", "M", "BANK CHARGES", "AMAZONFEE", "CRUK", "D", "S", "PADS", "C2", "ADJUST", "ADJUST2", "TEST001", "TEST002", "SP1002"}


def limpiar(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    pasos: list[dict] = []

    def paso(nombre: str, mascara_quitar: pd.Series) -> None:
        nonlocal df
        n = int(mascara_quitar.sum())
        pasos.append({"regla": nombre, "filas_quitadas": n, "filas_restantes": int(len(df) - n)})
        df = df.loc[~mascara_quitar].copy()

    pasos.append({"regla": "Datos crudos", "filas_quitadas": 0, "filas_restantes": int(len(df))})
    paso("Sin código de cliente", df["Customer ID"].isna())
    paso("Facturas anuladas (empiezan con C)", df["Invoice"].astype(str).str.startswith("C"))
    paso("Cantidad o precio no positivos", (df["Quantity"] <= 0) | (df["Price"] <= 0))
    codigo = df["StockCode"].astype(str).str.upper().str.strip()
    paso("Códigos que no son productos (envío, comisiones, ajustes)", codigo.isin(NO_PRODUCTO) | codigo.str.startswith("GIFT"))
    paso("Filas duplicadas exactas", df.duplicated())

    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["Customer ID"] = df["Customer ID"].astype(int)
    df["StockCode"] = df["StockCode"].astype(str).str.upper().str.strip()
    df["Description"] = df["Description"].astype(str).str.strip()
    df["Revenue"] = df["Quantity"] * df["Price"]
    # Un mismo código tiene a veces varias descripciones: se usa la más frecuente.
    nombre = df.groupby("StockCode")["Description"].agg(lambda s: s.value_counts().index[0])
    df["Description"] = df["StockCode"].map(nombre)
    return df.reset_index(drop=True), pasos


def main() -> None:
    df = pd.read_csv(CRUDO, dtype={"Invoice": str, "StockCode": str})
    limpio, pasos = limpiar(df)
    LIMPIO.parent.mkdir(parents=True, exist_ok=True)
    limpio.to_parquet(LIMPIO, index=False)
    REPORTE.parent.mkdir(parents=True, exist_ok=True)
    REPORTE.write_text(json.dumps(pasos, ensure_ascii=False, indent=2), encoding="utf-8")
    for p in pasos:
        print(f"{p['regla']:<60} -{p['filas_quitadas']:>9,}  quedan {p['filas_restantes']:>9,}")


if __name__ == "__main__":
    main()
