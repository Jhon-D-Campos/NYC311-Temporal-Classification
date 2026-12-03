import pandas as pd
from sklearn.base import clone

from src.config import CAT_FEATURES, NUM_FEATURES, RESULTS_DIR, TARGET
from src.evaluation import confusion_table, metrics
from src.io import Dataset
from src.models import candidates
from src.temporal import splits


def mature_validation_cuts(cuts):
    """Keep validation labels available before final testing."""
    test_start = cuts[-1][3]

    # Only use validation labels available before final testing.
    return [
        (
            name,
            tr,
            va if name == "test" else va.loc[va["label_ready"] <= test_start],
            a,
            b,
        )
        for name, tr, va, a, b in cuts
    ]


def train():
    df = Dataset().load_df_target()
    features = NUM_FEATURES + CAT_FEATURES
    df[CAT_FEATURES] = (
        df[CAT_FEATURES].astype(object).where(df[CAT_FEATURES].notna(), float("nan"))
    )
    cuts = list(splits(df))
    cuts = mature_validation_cuts(cuts)
    models = dict(candidates())
    rows = []
    sizes = []
    for name, tr, va, a, b in cuts:
        sizes.append(
            {
                "cut": name,
                "train_start": tr.created_date.min(),
                "train_end": tr.created_date.max(),
                "train_n": len(tr),
                "valid_start": a,
                "valid_end_exclusive": b,
                "valid_n": len(va),
            }
        )
        if name == "test":
            continue
        for key, model in models.items():
            fitted = clone(model).fit(tr[features], tr[TARGET])
            pred = fitted.predict(va[features])
            rows.append(dict(cut=name, model=key, **metrics(va[TARGET], pred)))
    scores = pd.DataFrame(rows)
    ranking = (
        scores.groupby("model").f1.mean().sort_values(ascending=False, kind="stable")
    )
    best = ranking.index[0]
    _, tr, va, _, _ = cuts[-1]
    fitted = clone(models[best]).fit(tr[features], tr[TARGET])
    pred = fitted.predict(va[features])
    final = pd.DataFrame([dict(model=best, **metrics(va[TARGET], pred))])
    cm = confusion_table(va[TARGET], pred)
    out = RESULTS_DIR
    out.mkdir(parents=True, exist_ok=True)
    for name, table in [
        ("cuts", pd.DataFrame(sizes)),
        ("validation", scores),
        ("ranking", ranking.rename("mean_f1").reset_index()),
        ("test", final),
        ("confusion", cm),
    ]:
        table.to_csv(out / f"{name}.csv", index=name == "confusion")
        print(name, table.to_string(), sep="\n")


if __name__ == "__main__":
    train()
