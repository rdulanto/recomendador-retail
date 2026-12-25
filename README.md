# Which new product should we offer each customer?

*[Español más abajo](#español)*

End-to-end recommender system on two years of real sales from a UK online store: ingestion, documented cleaning, statistics, three models, hyperparameter tuning, a time-based evaluation with no look-ahead, and per-customer recommendations.

**Project page and dashboard:** [ricardodulanto.com/en/projects/retail-recommender](https://ricardodulanto.com/en/projects/retail-recommender/)

## Result

On purchases from 1 September to 9 December 2011, which no model saw during training or tuning, counting only products each customer had never bought before:

| Model | Hit@10 | Precision@10 | NDCG@10 | Catalog coverage |
| --- | --- | --- | --- | --- |
| Recent best sellers (baseline) | 30.5% | 5.0% | 0.053 | 2% |
| Item-item collaborative filtering | 41.0% | 7.3% | 0.084 | 36% |
| Matrix factorization (ALS) | **44.7%** | **7.6%** | **0.089** | 20% |

In the test, at least one of the 10 suggestions from ALS was right for 45 out of 100 customers, against 30 for recommending best sellers. Item-item filtering comes close and spreads recommendations across far more of the catalog, which matters if the business wants to move long-tail stock.

**How each metric is defined**

- **Customers evaluated:** 2,238. They bought before September 2011 and then bought at least one product that was new to them during the test window.
- **Hit@10:** share of those customers who bought at least one of the 10 recommended products.
- **Precision@10:** average share of the 10 recommendations that the customer bought.
- **NDCG@10:** like precision, but a hit in position 1 counts more than a hit in position 10 (1.0 is a perfect ranking).
- **Catalog coverage:** share of the 4,403 products in the training data that appear in at least one customer's top 10.

## Data

[Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii), UCI Machine Learning Repository, CC BY 4.0. Invoices from a UK online store, December 2009 to December 2011, 1,067,371 lines. The data is not stored in this repository: `src/ingest.py` downloads it.

## Key decisions

- **Cleaning:** removed lines with no customer ID (243,007), cancelled invoices (18,744), non-positive prices or quantities (71), codes that are not products such as postage and fees (2,917) and exact duplicates (26,055). 776,577 lines remain. Every rule is logged with the rows it removes in `reports/limpieza.json`.
- **Outliers:** with 1.5 × IQR, any order above £947 is an outlier. They are 7.8% of orders and 39.5% of sales, and they stay in: they are real wholesale purchases.
- **ANOVA:** country changes the order value (p < 0.001) but explains only 2% of its variance. With 36,000 orders, effect size matters more than the p-value.
- **Evaluation:** time-based split. Training up to 31 August 2011, test from 1 September to 9 December 2011. Hyperparameters were chosen on an earlier validation window (June to August 2011): 6 neighbor sizes for item-item and 72 ALS combinations.
- **Implicit signal:** the matrix counts in how many distinct orders each customer bought each product, with confidence `log(1 + n)`.

## How to run it

| Step | Script | Output |
| --- | --- | --- |
| Ingestion | `src/ingest.py` | `data/raw/online_retail_II.csv` |
| Cleaning | `src/clean.py` | `data/processed/compras.parquet`, `reports/limpieza.json` |
| Statistics (IQR, ANOVA, Welch, Kruskal-Wallis, Tukey) | `src/stats.py` | `reports/estadistica.json` |
| Models, tuning and evaluation | `src/models.py` | `reports/modelos.json` |
| Prediction and dashboard data | `src/export.py` | `reports/dashboard.json` |

```bash
pip install -r requirements.txt
python src/ingest.py && python src/clean.py && python src/stats.py && python src/models.py && (cd src && python export.py)
pip install -r requirements-dev.txt && pytest
```

`models.py` takes about 2 minutes on 4 cores. File names and code comments are in Spanish.

## Limits

- Historical data from a single store. The metrics show the model ranks products customers later bought; they do not prove the recommendation caused the purchase. That needs an A/B test.
- In production the next steps would be filtering out-of-stock products, weighting by margin, and a separate strategy for customers with no history (they are not evaluated here).

Stack: Python, pandas, SciPy, statsmodels, implicit, NumPy, pytest.

---

## Español

### ¿Qué producto nuevo le ofrezco a cada cliente?

Sistema de recomendación de punta a punta sobre dos años de ventas reales de una tienda en línea del Reino Unido: ingesta, limpieza documentada, estadística, tres modelos, ajuste de hiperparámetros, evaluación por corte temporal sin mirar el futuro y recomendaciones por cliente.

**Página del proyecto y dashboard:** [ricardodulanto.com/proyectos/recomendador-retail](https://ricardodulanto.com/proyectos/recomendador-retail/)

**Resultado.** Con compras del 1 de septiembre al 9 de diciembre de 2011, que ningún modelo vio, y contando solo productos que el cliente compraba por primera vez:

| Modelo | Hit@10 | Precisión@10 | NDCG@10 | Catálogo cubierto |
| --- | --- | --- | --- | --- |
| Popularidad reciente (base) | 30.5% | 5.0% | 0.053 | 2% |
| Filtrado colaborativo ítem-ítem | 41.0% | 7.3% | 0.084 | 36% |
| Factorización de matrices (ALS) | **44.7%** | **7.6%** | **0.089** | 20% |

- **Clientes evaluados:** 2,238, que compraron antes de septiembre de 2011 y luego compraron al menos un producto nuevo para ellos en el periodo de prueba.
- **Hit@10:** proporción de esos clientes que compró al menos uno de los 10 productos recomendados.
- **Precisión@10:** proporción promedio de las 10 recomendaciones que el cliente compró.
- **NDCG@10:** como la precisión, pero un acierto en el puesto 1 vale más que en el puesto 10.
- **Catálogo cubierto:** proporción de los 4,403 productos del entrenamiento que aparece en el top 10 de algún cliente.

**Datos.** [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii), UCI, licencia CC BY 4.0, 1,067,371 líneas de diciembre de 2009 a diciembre de 2011. `src/ingest.py` los descarga.

**Decisiones.** Se quitan las líneas sin cliente, las facturas anuladas, los precios o cantidades no positivos, los códigos que no son productos y los duplicados exactos; cada regla queda registrada. Los pedidos atípicos (sobre £947 con 1.5 × IQR) se quedan porque son compras mayoristas reales. El país cambia el ticket (ANOVA, p < 0.001) pero solo explica el 2% de su variación. Los hiperparámetros se eligen con una validación previa (junio a agosto de 2011).

**Cómo ejecutarlo.** Ver la tabla y los comandos de la sección en inglés: el orden es `ingest.py`, `clean.py`, `stats.py`, `models.py` y `export.py`.

**Límites.** Son datos históricos de una sola tienda: las métricas muestran que el modelo ordena bien lo que el cliente compró después, no que la recomendación causara la compra. Eso requiere una prueba A/B. En una empresa también habría que filtrar productos sin stock, ponderar por margen y tratar aparte a los clientes sin historial.

---

Ricardo Dulanto · [ricardodulanto.com](https://ricardodulanto.com) · [LinkedIn](https://www.linkedin.com/in/rdulanto/) · MIT License
