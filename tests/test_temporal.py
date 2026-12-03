"""
Pruebas del módulo src/temporal.py (cortes temporales de NYC 311).
"""

import numpy as np
import pandas as pd
import pytest

from src.temporal import LABEL_HORIZON, splits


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


# ------------------------------------------------- Ausencia de solapamiento

def test_train_y_validacion_no_comparten_filas(df_enero):
    for _, train, valid, _, _ in splits(df_enero):
        assert train.index.intersection(valid.index).empty


def test_entrenamiento_solo_con_el_pasado(df_enero):
    for _, train, _, a, _ in splits(df_enero):
        assert train["created_date"].max() < a


def test_ventanas_de_validacion_no_se_enciman(df_enero):
    cortes = list(splits(df_enero))
    for i, (_, _, valid_i, _, _) in enumerate(cortes):
        for _, _, valid_j, _, _ in cortes[i + 1:]:
            assert valid_i.index.intersection(valid_j.index).empty


def test_ventanas_consecutivas_sin_huecos(df_enero):
    cortes = list(splits(df_enero))
    for (_, _, _, _, b), (_, _, _, a_sig, _) in zip(cortes, cortes[1:]):
        assert b == a_sig


def test_prueba_es_el_ultimo_bloque(df_enero):
    cortes = list(splits(df_enero))
    nombre, _, valid, a, b = cortes[-1]
    assert nombre == "test"
    assert all(otro_b <= a for _, _, _, _, otro_b in cortes[:-1])
    assert valid["created_date"].max() == df_enero["created_date"].max()


# ------------------------------------------------------ Madurez de etiquetas

def test_etiquetas_de_entrenamiento_ya_conocidas(df_enero):
    for _, train, _, a, _ in splits(df_enero):
        conocida_en = train["created_date"] + LABEL_HORIZON
        assert (conocida_en <= a).all()


def test_embargo_exacto_de_24_horas(df_enero):
    for _, train, _, a, _ in splits(df_enero):
        assert train["created_date"].max() == a - LABEL_HORIZON


def test_usa_label_ready_si_existe(df_enero):
    df = df_enero.copy()
    df["label_ready"] = df["created_date"] + pd.Timedelta(hours=48)
    for _, train, _, a, _ in splits(df):
        assert train["label_ready"].max() <= a
        assert train["created_date"].max() == a - pd.Timedelta(hours=48)