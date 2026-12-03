import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from src.config import CAT_FEATURES, NUM_FEATURES
from src.models import candidates


@pytest.mark.parametrize("name,model", list(candidates()))
def test_candidate_unseen_category(name, model):
    train = pd.DataFrame({c: ["a", "b", "a", "b", "a", "b"] for c in CAT_FEATURES})
    for c in NUM_FEATURES:
        train[c] = [1.0, 2.0, 3.0, 4.0, 5.0, np.nan]
    test = train.iloc[:2].copy()
    for c in CAT_FEATURES:
        test[c] = ["unseen", np.nan]
    fitted = clone(model).fit(train, [0, 1, 0, 1, 0, 1])
    pred = fitted.predict(test)
    assert pred.shape == (2,)
    assert set(pred).issubset({0, 1})
    if name != "dummy":
        transformed = fitted.named_steps["preprocessor"].transform(test)
        values = (
            transformed.toarray() if hasattr(transformed, "toarray") else transformed
        )
        assert np.isfinite(values).all()
        encoder = (
            fitted.named_steps["preprocessor"]
            .named_transformers_["cat"]
            .named_steps["encode"]
        )
        assert all("unseen" not in categories for categories in encoder.categories_)
