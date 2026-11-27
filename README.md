# rul4j: jet-engine remaining-useful-life prediction in pure Java

[![ci](https://github.com/Sushant-Dagar/rul4j/actions/workflows/ci.yml/badge.svg)](https://github.com/Sushant-Dagar/rul4j/actions/workflows/ci.yml)

rul4j predicts how many flight cycles a jet engine has left before failure, from its sensor history, on NASA's C-MAPSS turbofan dataset. This is the core of **predictive maintenance**: replace parts just before they fail.

The models are written from scratch in Java 21: **k-means++**, **ridge regression** (Cholesky solver) and a **histogram-based random forest**. There is no ML library. The only dependency is SQLite over JDBC, which serves as the feature store. Labels, the train/validation split and the normalisation statistics are computed in **SQL**. A REST API serves the trained model.

It is a Java re-implementation of my Python project [turbofan-rul](https://github.com/Sushant-Dagar/turbofan-rul) (scikit-learn + TensorFlow). The from-scratch forest matches scikit-learn's accuracy.

## Results

Scored on NASA's official test set: 707 engines across all four sub-datasets, with true RUL capped at 125 cycles as is standard for this benchmark.

| Model | Test RMSE (cycles) | MAE | PHM08 score (lower is better) |
|---|---|---|---|
| Mean baseline | 44.60 | 37.37 | 368,713 |
| Ridge regression (from scratch) | 17.63 | 14.05 | 4,625 |
| **Random forest (from scratch)** | **13.56** | **9.76** | **2,377** |
| *scikit-learn random forest, same features ([turbofan-rul](https://github.com/Sushant-Dagar/turbofan-rul))* | *13.6* | *9.9* | *2,368* |

| Sub-dataset | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| Random forest test RMSE | 12.65 | 13.38 | 13.00 | 14.29 |

- **The forest cuts error 3.3x** compared with always predicting the average.
- **Close to failure it is accurate to about 6 cycles.** For engines within 30 cycles of failure, RMSE is 5.88. That is the range where maintenance gets scheduled.
- **The errors lean late.** 76% of the forest's predictions in the last 30 cycles say the engine has more life left than it does. A late prediction keeps an engine flying past its safe point. So a safety margin should be subtracted before scheduling maintenance. The Python LSTM and forest showed the same pattern.
- **A linear model is not enough.** Ridge regression's error is 30% higher. Sensors stay flat for most of an engine's life and then climb steeply near failure, and a straight line cannot follow that bend.
- **Fast on a laptop.** The whole run takes about 15 seconds on 2 CPU cores: load 265k rows into SQL, cluster, build features, train all three models and score them. The 150 trees (1.5 million nodes) take 4.8 seconds of that.

| Error by distance to failure | Engines | Forest RMSE | Forest late predictions | Ridge RMSE |
|---|---|---|---|---|
| 0-29 cycles left | 157 | 5.88 | 76% | 13.44 |
| 30-79 cycles left | 182 | 15.99 | 71% | 21.86 |
| 80+ cycles left | 368 | 14.56 | 35% | 16.85 |

The most important features are the last value, mean and slope of sensor **s11** (HPC outlet static pressure), followed by **s17** (bleed enthalpy) and **s3** (HPC outlet temperature). Full numbers are in [`reports/metrics.json`](reports/metrics.json), and per-engine predictions are in [`reports/test_predictions.csv`](reports/test_predictions.csv).

## How it works

```
 train_FD00x.txt ─┐                               ┌─► MeanBaseline
 test_FD00x.txt  ─┼─► SQLite (JDBC) ──► windows ──┼─► RidgeRegression ──► metrics.json
 RUL_FD00x.txt   ─┘   labels, split,   last/mean/ └─► RandomForest ────► rul4j-forest.bin ──► REST API
                      per-condition     slope x 16
                      stats in SQL      sensors
                         ▲
                 k-means++ on the 3 operating settings → 6 flight conditions
```

1. **SQL feature store** ([`SensorStore`](src/main/java/io/github/sushantdagar/rul4j/data/SensorStore.java)). The 265,256 raw rows are batch-inserted over JDBC into SQLite. The RUL target is computed with `UPDATE … FROM (SELECT engine, MAX(cycle) … GROUP BY engine)`, and test engines are joined against NASA's RUL file. Per-condition means and standard deviations for all 21 sensors come from one `GROUP BY condition` query.
2. **Validation by engine, not by row.** 20% of engines per sub-dataset are held out. Splitting by row would put neighbouring cycles of the same engine on both sides and make validation look better than it is.
3. **Flight conditions found by clustering** ([`KMeans`](src/main/java/io/github/sushantdagar/rul4j/ml/KMeans.java)). k-means++ with restarts, on z-scored altitude, Mach number and throttle angle. It recovers C-MAPSS's six documented operating conditions (sea level / 100; 10k ft / 0.25 Mach; … ; 42k ft / 0.84 Mach) without being told what they are.
4. **Per-condition normalisation** ([`ConditionScaler`](src/main/java/io/github/sushantdagar/rul4j/features/ConditionScaler.java)). Each sensor is z-scored within its flight condition, using training engines only. This removes the jump in readings when an aircraft changes condition, so the slow wear trend shows. Five sensors that never vary within a condition are dropped automatically, leaving 16.
5. **Window features** ([`WindowFeatures`](src/main/java/io/github/sushantdagar/rul4j/features/WindowFeatures.java)). Each 30-cycle window is summarised per sensor by its last value, mean and least-squares slope, giving 48 features. Short engines are padded at the front.
6. **Models** ([`ml/`](src/main/java/io/github/sushantdagar/rul4j/ml)):
   - **Ridge regression**: standardised features; the normal equations (X'X + λI)w = X'y are solved by Cholesky decomposition.
   - **Histogram random forest**: features are quantised once into at most 64 quantile bins. Each split is then found by building a histogram and running a prefix-sum scan, O(rows × bins), instead of sorting at every node. This is the method LightGBM uses. Trees store nodes in flat arrays and grow with an explicit stack over in-place partitions of one row-index array. They are bootstrap-sampled with a random third of the features per split, trained in parallel on the fork-join pool, and seeded per tree, so results are identical on any number of cores.
7. **Evaluation** ([`Metrics`](src/main/java/io/github/sushantdagar/rul4j/eval/Metrics.java)). RMSE, MAE and the asymmetric PHM08 score, which penalises late predictions more than early ones.

## Run it

Requires Java 21 and Maven.

```bash
scripts/fetch-data.sh                 # NASA C-MAPSS files into data/raw (about 45 MB)
mvn package                           # unit tests + target/rul4j.jar
java -jar target/rul4j.jar train      # full run, about 15 s; --quick for a 20-tree smoke test
java -jar target/rul4j.jar serve      # REST API on :8080
```

Predict one engine by sending its raw readings, one cycle per line, oldest first (24 numbers, or the raw 26-column C-MAPSS format):

```bash
awk '$1==1' data/raw/test_FD001.txt | curl -s -X POST --data-binary @- localhost:8080/predict
# {"rul": 117.3, "condition": 0, "cycles_used": 30}        true RUL: 112
```

`GET /health` reports the loaded model. Bad input gets a `400` with a message.

The database is left at `cmapss.db`, so every intermediate table can be inspected with `sqlite3 cmapss.db`.

## Tests

19 JUnit 5 tests run in CI on every push. They cover:
- the Cholesky solver, and rejecting an indefinite matrix
- ridge regression recovering known coefficients
- k-means separating clusters whose features are on very different scales
- histogram bin edges matching raw-value thresholds
- a tree learning a step function while ignoring a noise feature
- the forest beating the baseline on a non-linear target, with importances summing to 1, and giving identical results for a fixed seed
- the SQL RUL labelling and its cap
- the engine-level split, and the per-condition statistics with sensor selection
- window last/mean/slope and front padding
- PHM08 asymmetry
- model save and load (with a deserialisation filter)
- the HTTP endpoints, including 400 and 405 errors

## Project layout

```
src/main/java/io/github/sushantdagar/rul4j/
  Main.java, Pipeline.java, RulModel.java
  data/      CmapssReader, SensorStore (JDBC + SQL)
  features/  ConditionScaler, WindowFeatures
  ml/        KMeans, RidgeRegression, Linalg, HistogramBinner, RegressionTree, RandomForest, MeanBaseline
  eval/      Metrics, Json
  serve/     PredictionServer (JDK HttpServer, virtual threads)
```

## Data

[NASA C-MAPSS](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/) (Saxena et al., 2008), simulated run-to-failure data for 709 training engines (160,359 rows) and 707 test engines (104,897 rows). Each row has 3 operating settings and 21 sensors.
