"""
Pruebas del módulo src/temporal.py (cortes temporales de NYC 311).
"""

import numpy as np
import pandas as pd
import pytest

from src.temporal import splits


@pytest.fixture
def df_enero():
    """Una solicitud sintética por hora durante enero de 2025, con P_24h aleatorio."""
    rng = np.random.default_rng(42)
    df = pd.DataFrame({"created_date": pd.date_range("2025-01-01", "2025-01-31 23:00", freq="h")})
    df["P_24h"] = rng.integers(0, 2, len(df))
    return df


# ---------------------------------------------------------------- Fronteras

def test_frontera_inicio_entra_en_validacion(df_enero):
    for _, train, valid, a, _ in splits(df_enero):
        assert (valid["created_date"] == a).any()
        assert not (train["created_date"] == a).any()


def test_frontera_fin_queda_fuera(df_enero):
    cortes = list(splits(df_enero))
    for (_, _, valid, _, b), (_, _, valid_sig, _, _) in zip(cortes, cortes[1:]):
        assert not (valid["created_date"] == b).any()
        assert (valid_sig["created_date"] == b).any()


def test_validacion_dentro_del_intervalo(df_enero):
    for _, _, valid, a, b in splits(df_enero):
        assert valid["created_date"].min() >= a
        assert valid["created_date"].max() < b