"""Modelos de recomendación: popularidad, filtrado colaborativo ítem-ítem y factorización de matrices (ALS).

Diseño de la evaluación (sin mirar el futuro):
- Prueba: compras del 2011-09-01 al 2011-12-09. Se entrena solo con lo anterior.
- Ajuste de hiperparámetros: dentro del entrenamiento, validación con 2011-06-01 a 2011-08-31.
- Se mide si el modelo acierta productos que el cliente compra por PRIMERA vez en el periodo
  (venta cruzada). Recomendar lo que ya compra es fácil y no aporta.
"""
from __future__ import annotations

import itertools
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import scipy.sparse as sp
from implicit.als import AlternatingLeastSquares

RAIZ = Path(__file__).resolve().parents[1]
LIMPIO = RAIZ / "data" / "processed" / "compras.parquet"
SALIDA = RAIZ / "reports" / "modelos.json"
K = 10
SEMILLA = 42


@dataclass
class Corte:
    train: pd.DataFrame
    test: pd.DataFrame
    usuarios: pd.Index
    items: pd.Index
    X: sp.csr_matrix              # usuarios x productos: n.º de pedidos distintos con ese producto
    relevantes: dict[int, set[int]]  # fila de usuario -> productos nuevos comprados en el periodo de prueba


def cortar(df: pd.DataFrame, inicio: str, fin: str | None = None) -> Corte:
    train = df[df["InvoiceDate"] < inicio]
    test = df[df["InvoiceDate"] >= inicio]
    if fin:
        test = test[test["InvoiceDate"] < fin]
    usuarios = pd.Index(sorted(train["Customer ID"].unique()))
    items = pd.Index(sorted(train["StockCode"].unique()))
    pares = train.groupby(["Customer ID", "StockCode"])["Invoice"].nunique().reset_index()
    filas = usuarios.get_indexer(pares["Customer ID"])
    cols = items.get_indexer(pares["StockCode"])
    X = sp.csr_matrix((pares["Invoice"].astype(np.float32), (filas, cols)), shape=(len(usuarios), len(items)))
    t = test[test["Customer ID"].isin(usuarios) & test["StockCode"].isin(items)]
    relevantes: dict[int, set[int]] = {}
    for u, g in t.groupby("Customer ID"):
        fu = usuarios.get_loc(u)
        ya = set(X[fu].indices)
        nuevos = set(items.get_indexer(g["StockCode"].unique())) - ya
        if nuevos:
            relevantes[fu] = nuevos
    return Corte(train, test, usuarios, items, X, relevantes)


def _top_k(puntajes: np.ndarray, vistos: sp.csr_matrix, k: int = K) -> np.ndarray:
    puntajes = puntajes.copy()
    puntajes[vistos.nonzero()] = -np.inf
    k = min(k, puntajes.shape[1])
    idx = np.argpartition(-puntajes, k - 1, axis=1)[:, :k]
    orden = np.take_along_axis(puntajes, idx, axis=1).argsort(axis=1)[:, ::-1]
    return np.take_along_axis(idx, orden, axis=1)


class Popularidad:
    nombre = "Popularidad reciente"

    def __init__(self, dias: int = 90):
        self.dias = dias

    def fit(self, c: Corte):
        corte = c.train["InvoiceDate"].max() - pd.Timedelta(days=self.dias)
        reciente = c.train[c.train["InvoiceDate"] >= corte]
        conteo = reciente.groupby("StockCode")["Customer ID"].nunique()
        self.score = np.zeros(len(c.items), dtype=np.float32)
        self.score[c.items.get_indexer(conteo.index)] = conteo.to_numpy()
        return self

    def recommend(self, c: Corte, filas: np.ndarray) -> np.ndarray:
        return _top_k(np.tile(self.score, (len(filas), 1)), c.X[filas])


class ItemKNN:
    nombre = "Filtrado colaborativo ítem-ítem"

    def __init__(self, vecinos: int = 50):
        self.vecinos = vecinos

    def fit(self, c: Corte):
        B = (c.X > 0).astype(np.float32)
        norma = np.sqrt(np.asarray(B.sum(axis=0)).ravel()) + 1e-9
        S = (B.T @ B).toarray() / np.outer(norma, norma)
        np.fill_diagonal(S, 0)
        if self.vecinos < S.shape[0]:
            corte = -np.partition(-S, self.vecinos, axis=0)[self.vecinos - 1]
            S[S < corte] = 0
        self.S = S.astype(np.float32)
        return self

    def recommend(self, c: Corte, filas: np.ndarray) -> np.ndarray:
        B = (c.X[filas] > 0).astype(np.float32)
        return _top_k(np.asarray(B @ self.S), c.X[filas])


class ALS:
    nombre = "Factorización de matrices (ALS)"

    def __init__(self, factores: int = 64, regularizacion: float = 0.1, alpha: float = 10.0, iteraciones: int = 15):
        self.p = dict(factores=factores, regularizacion=regularizacion, alpha=alpha, iteraciones=iteraciones)

    def fit(self, c: Corte):
        self.m = AlternatingLeastSquares(
            factors=self.p["factores"], regularization=self.p["regularizacion"], alpha=self.p["alpha"],
            iterations=self.p["iteraciones"], random_state=SEMILLA, calculate_training_loss=False)
        # Confianza logarítmica: comprar 50 veces no es 50 veces más señal que comprar una vez.
        X = c.X.copy()
        X.data = np.log1p(X.data)
        self.m.fit(X, show_progress=False)
        return self

    def recommend(self, c: Corte, filas: np.ndarray) -> np.ndarray:
        ids, _ = self.m.recommend(filas, c.X[filas], N=K, filter_already_liked_items=True)
        return ids


def evaluar(modelo, c: Corte) -> dict:
    filas = np.array(sorted(c.relevantes))
    recs = modelo.recommend(c, filas)
    prec, rec, ndcg, hit = [], [], [], []
    descuento = 1 / np.log2(np.arange(2, K + 2))
    for f, r in zip(filas, recs):
        rel = c.relevantes[f]
        aciertos = np.array([i in rel for i in r], dtype=float)
        prec.append(aciertos.mean())
        rec.append(aciertos.sum() / len(rel))
        ideal = descuento[: min(len(rel), K)].sum()
        ndcg.append((aciertos * descuento).sum() / ideal)
        hit.append(float(aciertos.any()))
    return {
        "precision@10": round(float(np.mean(prec)), 4),
        "recall@10": round(float(np.mean(rec)), 4),
        "ndcg@10": round(float(np.mean(ndcg)), 4),
        "hit@10": round(float(np.mean(hit)), 4),
        "cobertura": round(len(np.unique(recs)) / len(c.items), 4),
        "clientes_evaluados": int(len(filas)),
    }


def ajustar(df: pd.DataFrame) -> dict:
    val = cortar(df[df["InvoiceDate"] < "2011-09-01"], "2011-06-01")
    resultados = {"knn": [], "als": []}
    for v in [10, 25, 50, 100, 200, 400]:
        m = evaluar(ItemKNN(v).fit(val), val)
        resultados["knn"].append({"vecinos": v, **m})
        print("knn", v, m["ndcg@10"])
    rejilla = itertools.product([32, 64, 128], [0.01, 0.1, 1.0], [0.3, 1.0, 3.0, 10.0], [15, 30])
    for f, r, a, it in rejilla:
        m = evaluar(ALS(f, r, a, it).fit(val), val)
        resultados["als"].append({"factores": f, "regularizacion": r, "alpha": a, "iteraciones": it, **m})
        print("als", f, r, a, m["ndcg@10"])
    return resultados


def main() -> None:
    df = pd.read_parquet(LIMPIO)
    t0 = time.time()
    grid = ajustar(df)
    mejor_knn = max(grid["knn"], key=lambda d: d["ndcg@10"])
    mejor_als = max(grid["als"], key=lambda d: d["ndcg@10"])

    prueba = cortar(df, "2011-09-01")
    modelos = [
        Popularidad(),
        ItemKNN(mejor_knn["vecinos"]),
        ALS(mejor_als["factores"], mejor_als["regularizacion"], mejor_als["alpha"], mejor_als["iteraciones"]),
    ]
    comparacion = []
    for m in modelos:
        r = evaluar(m.fit(prueba), prueba)
        comparacion.append({"modelo": m.nombre, **r})
        print(m.nombre, r)
    out = {
        "corte": {"entrenamiento_hasta": "2011-08-31", "prueba": "2011-09-01 a 2011-12-09",
                  "validacion": "2011-06-01 a 2011-08-31", "k": K,
                  "clientes_entrenamiento": int(len(prueba.usuarios)), "productos": int(len(prueba.items))},
        "ajuste": grid,
        "mejor": {"knn": mejor_knn, "als": mejor_als},
        "prueba": comparacion,
        "segundos": round(time.time() - t0, 1),
    }
    SALIDA.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
