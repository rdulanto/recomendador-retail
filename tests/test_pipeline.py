import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clean import limpiar  # noqa: E402
from models import ALS, ItemKNN, Popularidad, cortar, evaluar  # noqa: E402


def crudo() -> pd.DataFrame:
    filas = [
        ("1", "A", "Taza roja", 2, "2011-01-05 10:00", 1.5, 1.0, "UK"),
        ("1", "A", "Taza roja", 2, "2011-01-05 10:00", 1.5, 1.0, "UK"),   # duplicado
        ("C2", "A", "Taza roja", -1, "2011-01-06 10:00", 1.5, 1.0, "UK"),  # anulada
        ("3", "POST", "Envío", 1, "2011-01-07 10:00", 18.0, 1.0, "UK"),   # no es producto
        ("4", "B", "Taza azul", 1, "2011-01-08 10:00", 1.5, None, "UK"),  # sin cliente
        ("5", "B", "Taza azul", 1, "2011-01-09 10:00", 0.0, 2.0, "UK"),   # precio cero
        ("6", "B", "Taza azul", 3, "2011-01-10 10:00", 1.5, 2.0, "UK"),
    ]
    cols = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"]
    return pd.DataFrame(filas, columns=cols)


def test_limpieza_quita_cada_caso_y_lo_registra():
    df, pasos = limpiar(crudo())
    assert len(df) == 2
    assert set(df["Invoice"]) == {"1", "6"}
    assert pasos[0]["filas_restantes"] == 7
    assert pasos[-1]["filas_restantes"] == 2
    assert sum(p["filas_quitadas"] for p in pasos) == 5
    assert (df["Revenue"] == df["Quantity"] * df["Price"]).all()


def compras_sinteticas() -> pd.DataFrame:
    # Dos grupos de gustos: clientes 0-19 compran A-E, clientes 20-39 compran F-J.
    rng = np.random.default_rng(0)
    filas, n = [], 0
    for u in range(40):
        grupo = list("ABCDE") if u < 20 else list("FGHIJ")
        for i in rng.choice(grupo, size=3, replace=False):
            filas.append((str(n), i, u, "2011-03-01")); n += 1
        filas.append((str(n), rng.choice([g for g in grupo]), u, "2011-10-01")); n += 1
    df = pd.DataFrame(filas, columns=["Invoice", "StockCode", "Customer ID", "InvoiceDate"])
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    return df


def test_corte_no_mezcla_pasado_y_futuro():
    c = cortar(compras_sinteticas(), "2011-09-01")
    assert c.train["InvoiceDate"].max() < pd.Timestamp("2011-09-01")
    for fila, items in c.relevantes.items():
        assert not items & set(c.X[fila].indices)  # solo productos nuevos para el cliente


def test_modelos_colaborativos_superan_a_popularidad_con_gustos_claros():
    c = cortar(compras_sinteticas(), "2011-09-01")
    pop = evaluar(Popularidad().fit(c), c)["hit@10"]
    knn = evaluar(ItemKNN(5).fit(c), c)["hit@10"]
    als = evaluar(ALS(8, 0.1, 1.0, 10).fit(c), c)["hit@10"]
    assert knn >= pop and als >= pop
    assert knn == 1.0
