from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.preprocessor import build_preprocessor


def candidates():
    yield "dummy", Pipeline([("model", DummyClassifier(strategy="most_frequent"))])
    for c in [0.1, 1, 10]:
        yield (
            f"logistic_C={c}",
            Pipeline(
                [
                    ("preprocessor", build_preprocessor()),
                    ("model", LogisticRegression(C=c, max_iter=1000, random_state=42)),
                ]
            ),
        )
    for depth in [10, 20]:
        for leaf in [2, 10]:
            yield (
                f"rf_depth={depth}_leaf={leaf}",
                Pipeline(
                    [
                        ("preprocessor", build_preprocessor()),
                        (
                            "model",
                            RandomForestClassifier(
                                n_estimators=80,
                                max_depth=depth,
                                min_samples_leaf=leaf,
                                random_state=42,
                                n_jobs=2,
                            ),
                        ),
                    ]
                ),
            )
