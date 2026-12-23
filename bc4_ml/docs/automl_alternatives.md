# AutoML Alternatives Evaluation

PyCaret 3.3.2 is incompatible with the BC4 ML pipeline environment because it pins `scikit-learn < 1.6` and `scipy <= 1.11.4`, which conflict with PyTorch nightly (cu128) and the installed `scikit-learn 1.9.0`. This document evaluates two alternatives.

---

## AutoGluon (Tabular)

**Version:** 1.2.0 | **License:** Apache 2.0

### Compatibility
- Python 3.8–3.11: **Yes** (3.11 supported)
- scikit-learn >= 1.2: **Yes** (no upper pin conflict)
- PyTorch coexistence: **Yes** (no DLL conflicts)
- Install size: ~2 GB (includes LightGBM, CatBoost, XGBoost, NN frameworks)

### Strengths
- **Ensemble stacking**: trains multiple base models and a stacker on top — often wins Kaggle tabular competitions
- **Native Python**: no Java dependency
- **Automatic feature engineering**: handles missing values, categorical encoding
- **Leaderboard**: built-in model comparison table
- **No scikit-learn pin conflict**: works with scikit-learn 1.9.0

### Weaknesses
- **Heavy install**: ~2 GB with all dependencies
- **Slower than FLAML**: no time-budget control (trains until convergence)
- **Less control over search space** vs Optuna HPO

### Usage Example
```python
from autogluon.tabular import TabularPredictor
predictor = TabularPredictor(label="thermal", path="results/models/autogluon_thermal")
predictor.fit(train_data=df_train, time_limit=300)
leaderboard = predictor.leaderboard(df_test)
```

### Verdict
**Best alternative.** Native Python, no DLL conflicts, strong ensemble performance. Recommended if FLAML's single-model selection is insufficient.

---

## H2O.ai (H2O AutoML)

**Version:** 3.46.0 | **License:** Apache 2.0

### Compatibility
- Python 3.8–3.11: **Yes**
- scikit-learn: **Independent** (Java-based, no scikit-learn dependency for core algorithms)
- PyTorch coexistence: **Yes** (separate JVM process)
- Requires: **Java 8+** (JDK/JRE)

### Strengths
- **No scikit-learn dependency**: core algorithms (GBM, DRF, GLM, Deep Learning) run in JVM
- **Fast**: Java-based implementations are highly optimized
- **Distributed**: supports cluster mode for large datasets
- **Explainability**: built-in model interpretability (variable importance, SHAP)

### Weaknesses
- **Requires Java 8+**: additional system dependency
- **Less Pythonic**: API is a wrapper around Java objects
- **Data transfer overhead**: DataFrames are converted to H2OFrame (Java objects)
- **No native PyTorch integration**: deep learning uses H2O's own DL framework

### Usage Example
```python
import h2o
from h2o.automl import H2OAutoML
h2o.init()
aml = H2OAutoML(max_models=20, seed=42)
aml.train(x=feature_cols, y="thermal", training_frame=h2o.H2OFrame(df_train))
```

### Verdict
**Viable but less convenient.** The Java dependency adds complexity. Better suited for large-scale or distributed environments.

---

## Recommendation

| Criterion | FLAML (current) | AutoGluon | H2O.ai |
|-----------|-----------------|-----------|--------|
| Install complexity | Low | Medium (~2GB) | High (Java + JVM) |
| scikit-learn conflict | None | None | None |
| PyTorch conflict | None | None | None |
| Ensemble stacking | No | **Yes** | Yes |
| Time budget control | **Yes** | Limited | Limited |
| Pythonic API | **Yes** | **Yes** | No (wrapper) |
| Best for | Quick single-model | **Max accuracy** | Large-scale |

**Primary recommendation:** Keep FLAML as the default AutoML (fast, lightweight, time-budgeted). Add AutoGluon as an optional ensemble approach when maximum accuracy is needed and the 2 GB install is acceptable.

**Secondary:** H2O.ai is viable for distributed or Java-heavy environments but is not recommended for this project due to the Java dependency and less Pythonic API.
