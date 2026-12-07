"""Exporta lo que muestra el dashboard estático del sitio (reports/dashboard.json).

Incluye las predicciones: el modelo ganador se reentrena con todo el historial y genera
el top 10 de productos nuevos para una muestra de clientes, con el producto comprado que lo explica.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from models import ALS, ItemKNN, cortar
from stats import pedidos

RAIZ = Path(__file__).resolve().parents[1]
REP = RAIZ / "reports"
N_CLIENTES = 24


def nombre(s: str) -> str:
    return " ".join(s.split()).strip(" .").capitalize()


def main() -> None:
    df = pd.read_parquet(RAIZ / "data" / "processed" / "compras.parquet")
    limpieza = json.loads((REP / "limpieza.json").read_text())
    est = json.loads((REP / "estadistica.json").read_text())
    mod = json.loads((REP / "modelos.json").read_text())

    mensual = (df.set_index("InvoiceDate").resample("MS")
               .agg({"Revenue": "sum", "Invoice": "nunique", "Customer ID": "nunique"}).reset_index())
    mensual = mensual[mensual["InvoiceDate"] < "2011-12-01"]  # diciembre 2011 trae solo 9 días
    top = (df.groupby("StockCode").agg(desc=("Description", "first"), clientes=("Customer ID", "nunique"),
                                        ventas=("Revenue", "sum")).sort_values("clientes", ascending=False).head(10))
    paises = df.groupby("Country")["Revenue"].sum().sort_values(ascending=False)
    p = pedidos(df)
    hist, bordes = np.histogram(p["log_valor"], bins=np.arange(0, 5.25, 0.25))

    # Predicción con todo el historial.
    todo = cortar(df, "2011-12-10")
    b = mod["mejor"]["als"]
    als = ALS(b["factores"], b["regularizacion"], b["alpha"], b["iteraciones"]).fit(todo)
    knn = ItemKNN(mod["mejor"]["knn"]["vecinos"]).fit(todo)
    desc = df.groupby("StockCode")["Description"].first()
    pais = df.groupby("Customer ID")["Country"].agg(lambda s: s.mode()[0])
    n_ped = df.groupby("Customer ID")["Invoice"].nunique()
    rng = np.random.default_rng(7)
    candidatos = n_ped[(n_ped >= 4) & (n_ped <= 40)].index
    elegidos = list(rng.choice(candidatos, size=N_CLIENTES, replace=False))
    for extra in ["Germany", "France", "EIRE", "Spain"]:
        c = [u for u in candidatos if pais[u] == extra and u not in elegidos]
        if c:
            elegidos[-1 - ["Germany", "France", "EIRE", "Spain"].index(extra)] = c[0]
    clientes = []
    for u in sorted(elegidos):
        f = todo.usuarios.get_loc(u)
        fila = todo.X[f]
        compras = sorted(zip(fila.indices, fila.data), key=lambda t: -t[1])[:6]
        recs = als.recommend(todo, np.array([f]))[0]
        comprados = fila.indices
        lista = []
        for i in recs:
            j = comprados[np.argmax(knn.S[comprados, i])]
            lista.append({"producto": nombre(desc[todo.items[i]]), "porque": nombre(desc[todo.items[j]])})
        clientes.append({
            "id": int(u), "pais": pais[u], "pedidos": int(n_ped[u]),
            "compra_mas": [{"producto": nombre(desc[todo.items[i]]), "veces": int(v)} for i, v in compras],
            "recomendados": lista,
        })

    out = {
        "fuente": {"nombre": "Online Retail II", "origen": "UCI Machine Learning Repository", "licencia": "CC BY 4.0",
                   "periodo": "2009-12-01 a 2011-12-09", "moneda": "GBP"},
        "kpis": {"lineas_crudas": limpieza[0]["filas_restantes"], "lineas_limpias": limpieza[-1]["filas_restantes"],
                 "clientes": int(df["Customer ID"].nunique()), "productos": int(df["StockCode"].nunique()),
                 "pedidos": int(df["Invoice"].nunique()), "ventas": round(float(df["Revenue"].sum()))},
        "limpieza": limpieza,
        "mensual": [{"mes": d.strftime("%Y-%m"), "ventas": round(float(v)), "pedidos": int(n), "clientes": int(c)}
                    for d, v, n, c in mensual.itertuples(index=False)],
        "top_productos": [{"producto": nombre(r.desc), "clientes": int(r.clientes), "ventas": round(float(r.ventas))}
                          for r in top.itertuples()],
        "paises": {"uk_pct": round(100 * paises.get("United Kingdom", 0) / paises.sum(), 1), "n": int(len(paises))},
        "histograma": [{"desde": round(float(10 ** a), 2), "hasta": round(float(10 ** z), 2), "pedidos": int(h)}
                       for a, z, h in zip(bordes[:-1], bordes[1:], hist)],
        "iqr": est["iqr"],
        "anova": est["anova"],
        "modelos": {"corte": mod["corte"], "prueba": mod["prueba"], "mejor": mod["mejor"],
                    "knn": mod["ajuste"]["knn"],
                    "als": [{k: r[k] for k in ("factores", "regularizacion", "alpha", "iteraciones", "ndcg@10")}
                            for r in mod["ajuste"]["als"]]},
        "clientes": clientes,
    }
    (REP / "dashboard.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("ok", len(clientes), (REP / "dashboard.json").stat().st_size)


if __name__ == "__main__":
    main()
