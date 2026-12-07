"""Estadística: atípicos por IQR en el valor del pedido y ANOVA del ticket entre mercados.

Pregunta: ¿el valor típico de un pedido cambia según el país del cliente, o es parecido en todos?
Se compara el logaritmo del valor del pedido, porque la distribución tiene una cola larga a la derecha.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.oneway import anova_oneway

RAIZ = Path(__file__).resolve().parents[1]
LIMPIO = RAIZ / "data" / "processed" / "compras.parquet"
SALIDA = RAIZ / "reports" / "estadistica.json"
MERCADOS = ["United Kingdom", "Germany", "France", "EIRE"]


def pedidos(df: pd.DataFrame) -> pd.DataFrame:
    p = df.groupby(["Invoice", "Country", "Customer ID"], as_index=False).agg(
        valor=("Revenue", "sum"), lineas=("StockCode", "size"), unidades=("Quantity", "sum"))
    p["mercado"] = np.where(p["Country"].isin(MERCADOS), p["Country"], "Otros")
    p["log_valor"] = np.log10(p["valor"])
    return p


def iqr(p: pd.DataFrame) -> dict:
    q1, q3 = p["valor"].quantile([0.25, 0.75])
    rango = q3 - q1
    sup = q3 + 1.5 * rango
    atip = p[p["valor"] > sup]
    return {
        "q1": round(q1, 2), "mediana": round(p["valor"].median(), 2), "q3": round(q3, 2),
        "iqr": round(rango, 2), "limite_superior": round(sup, 2),
        "pedidos": int(len(p)), "atipicos": int(len(atip)),
        "pct_atipicos": round(100 * len(atip) / len(p), 1),
        "pct_ventas_atipicos": round(100 * atip["valor"].sum() / p["valor"].sum(), 1),
        "unidades_mediana_normal": float(p.loc[p["valor"] <= sup, "unidades"].median()),
        "unidades_mediana_atipico": float(atip["unidades"].median()),
    }


def anova(p: pd.DataFrame) -> dict:
    grupos = {m: g["log_valor"].to_numpy() for m, g in p.groupby("mercado")}
    f, pval = stats.f_oneway(*grupos.values())
    lev = stats.levene(*grupos.values(), center="median")
    welch = anova_oneway(p["log_valor"], p["mercado"], use_var="unequal")
    kw = stats.kruskal(*grupos.values())
    media_total = p["log_valor"].mean()
    ss_entre = sum(len(v) * (v.mean() - media_total) ** 2 for v in grupos.values())
    ss_total = ((p["log_valor"] - media_total) ** 2).sum()
    tukey = pairwise_tukeyhsd(p["log_valor"], p["mercado"])
    pares = [
        {"a": str(r[0]), "b": str(r[1]), "dif_log": round(float(r[2]), 3),
         "razon": round(float(10 ** r[2]), 2), "p_ajustado": float(r[3]), "significativo": bool(r[6])}
        for r in tukey._results_table.data[1:]
    ]
    resumen = (p.groupby("mercado")["valor"]
               .agg(pedidos="size", mediana="median", media="mean")
               .round(2).reset_index().sort_values("mediana", ascending=False))
    return {
        "variable": "log10(valor del pedido)",
        "f": round(float(f), 2), "p": float(pval),
        "levene_p": float(lev.pvalue),
        "welch_f": round(float(welch.statistic), 2), "welch_p": float(welch.pvalue),
        "kruskal_h": round(float(kw.statistic), 2), "kruskal_p": float(kw.pvalue),
        "eta2": round(float(ss_entre / ss_total), 4),
        "grupos": resumen.to_dict(orient="records"),
        "tukey": pares,
    }


def main() -> None:
    df = pd.read_parquet(LIMPIO)
    p = pedidos(df)
    out = {"iqr": iqr(p), "anova": anova(p)}
    SALIDA.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
