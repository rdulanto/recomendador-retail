# ¿Qué producto nuevo le ofrezco a cada cliente?

*[English below](#english)*

Sistema de recomendación de punta a punta sobre dos años de ventas reales de una tienda en línea: ingesta, limpieza, análisis exploratorio, estadística (IQR y ANOVA), tres modelos, ajuste de hiperparámetros, evaluación sin mirar el futuro y predicción por cliente.

**Dashboard:** [ricardodulanto.com/proyectos/recomendador-retail](https://ricardodulanto.com/proyectos/recomendador-retail/)

## Resultado

Evaluado con compras de septiembre a diciembre de 2011, que ningún modelo vio, contando solo productos que el cliente compraba por primera vez:

| Modelo | Hit@10 | Precisión@10 | NDCG@10 | Catálogo cubierto |
| --- | --- | --- | --- | --- |
| Popularidad reciente (base) | 30.5% | 5.0% | 0.053 | 2% |
| Filtrado colaborativo ítem-ítem | 41.0% | 7.3% | 0.084 | 36% |
| Factorización de matrices (ALS) | **44.7%** | **7.6%** | **0.089** | 20% |

Hit@10 es la proporción de clientes que compró al menos uno de los 10 productos recomendados.

## Datos

[Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii), UCI Machine Learning Repository, licencia CC BY 4.0. Facturas de una tienda en línea del Reino Unido, de diciembre de 2009 a diciembre de 2011, con 1,067,371 líneas. Los datos no se guardan en el repositorio: `src/ingest.py` los descarga.

## Paso a paso

| Paso | Script | Salida |
| --- | --- | --- |
| Ingesta | `src/ingest.py` | `data/raw/online_retail_II.csv` |
| Limpieza | `src/clean.py` | `data/processed/compras.parquet`, `reports/limpieza.json` |
| Estadística (IQR, ANOVA, Welch, Kruskal-Wallis, Tukey) | `src/stats.py` | `reports/estadistica.json` |
| Modelos, ajuste y evaluación | `src/models.py` | `reports/modelos.json` |
| Predicción y datos del dashboard | `src/export.py` | `reports/dashboard.json` |

```bash
pip install -r requirements.txt
python src/ingest.py && python src/clean.py && python src/stats.py && python src/models.py && (cd src && python export.py)
pip install -r requirements-dev.txt && pytest
```

`models.py` tarda unos 2 minutos en 4 núcleos.

### Decisiones

- **Limpieza:** salen las líneas sin cliente (243,007), las facturas anuladas, los precios o cantidades no positivos, los códigos que no son productos (envíos, comisiones, ajustes) y los duplicados exactos. Cada regla queda registrada con cuántas filas quita.
- **Atípicos:** con 1.5 × IQR, todo pedido sobre £947 es atípico. Son el 7.8% de los pedidos y el 39.5% de las ventas. Se quedan, porque son compras mayoristas reales.
- **ANOVA:** el país cambia el ticket (p < 0.001), pero solo explica el 2% de su variación. Con 36 mil pedidos, el tamaño del efecto importa más que el p-valor.
- **Evaluación:** corte temporal. Entrenamiento hasta el 2011-08-31 y prueba del 2011-09-01 al 2011-12-09. Los hiperparámetros se eligen con una validación previa (junio a agosto de 2011): 6 valores de vecinos y 72 combinaciones de ALS.
- **Señal implícita:** la matriz cuenta en cuántos pedidos distintos compró cada cliente cada producto, con confianza `log(1 + n)`.

## Límites

Son datos históricos de una sola tienda. En una empresa, el paso siguiente sería una prueba A/B, filtrar productos sin stock, ponderar por margen y tratar aparte a los clientes sin historial.

---

## English

End-to-end recommender system on two years of real sales from an online store: ingestion, cleaning, EDA, statistics (IQR and ANOVA), three models, hyperparameter tuning, leak-free evaluation and per-customer prediction.

On September to December 2011 purchases, counting only products new to each customer, matrix factorization (ALS) reached a 44.7% hit rate at 10, against 30.5% for recommending recent best sellers. Item-item collaborative filtering reached 41.0% and covers more of the catalog. Data: Online Retail II (UCI, CC BY 4.0). Run the scripts in the order shown above.

Dashboard: [ricardodulanto.com/en/projects/retail-recommender](https://ricardodulanto.com/en/projects/retail-recommender/)

Ricardo Dulanto · [LinkedIn](https://www.linkedin.com/in/rdulanto/) · MIT License
