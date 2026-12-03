"""
Pruebas del módulo src/temporal.py (cortes temporales de NYC 311).
"""

import itertools

import numpy as np
import pandas as pd
import pytest

from src.temporal import (
    LABEL_HORIZON,
    N_FOLDS,
    TEST_DAYS,
    VALID_DAYS,
    cuts_summary,
    splits,
)


@pytest.fixture
def df_enero():
    """Una solicitud sintética por hora durante enero de 2025, con P_24h aleatorio."""
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {"created_date": pd.date_range("2025-01-01", "2025-01-31 23:00", freq="h")}
    )
    df["P_24h"] = rng.integers(0, 2, len(df))
    return df


# ---------------------------------------------------------------- Fronteras


def test_frontera_inicio_entra_en_validacion(df_enero):
    for _, train, valid, a, _ in splits(df_enero):
        assert (valid["created_date"] == a).any()
        assert not (train["created_date"] == a).any()


def test_frontera_fin_queda_fuera(df_enero):
    cortes = list(splits(df_enero))
    for (_, _, valid, _, b), (_, _, valid_sig, _, _) in itertools.pairwise(cortes):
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
        for _, _, valid_j, _, _ in cortes[i + 1 :]:
            assert valid_i.index.intersection(valid_j.index).empty


def test_ventanas_consecutivas_sin_huecos(df_enero):
    cortes = list(splits(df_enero))
    for (_, _, _, _, b), (_, _, _, a_sig, _) in itertools.pairwise(cortes):
        assert b == a_sig


def test_prueba_es_el_ultimo_bloque(df_enero):
    cortes = list(splits(df_enero))
    nombre, _, valid, a, _b = cortes[-1]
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


# --------------------------------------------------------------- Ventanas


def test_numero_y_tamano_de_las_ventanas(df_enero):
    cortes = list(splits(df_enero))
    assert len(cortes) == N_FOLDS + 1
    for nombre, _, _, a, b in cortes:
        dias = TEST_DAYS if nombre == "test" else VALID_DAYS
        assert b - a == pd.Timedelta(days=dias)


def test_ventana_expansiva_crece(df_enero):
    cortes = list(splits(df_enero))
    inicios = {train["created_date"].min() for _, train, _, _, _ in cortes}
    tamanos = [len(train) for _, train, _, _, _ in cortes]
    assert len(inicios) == 1
    assert tamanos == sorted(tamanos) and len(set(tamanos)) == len(tamanos)


def test_ventana_deslizante_tamano_fijo(df_enero):
    cortes = list(splits(df_enero, train_days=7))
    for _, train, _, a, _ in cortes:
        assert train["created_date"].min() >= a - pd.Timedelta(days=7)
    assert len({len(train) for _, train, _, _, _ in cortes}) == 1


# -------------------------------------------------------- Errores y aviso


@pytest.mark.parametrize("columna", ["created_date", "P_24h"])
def test_error_si_falta_columna(df_enero, columna):
    with pytest.raises(ValueError, match="Falta la columna"):
        list(splits(df_enero.drop(columns=columna)))


def test_error_si_la_fecha_es_texto(df_enero):
    df_enero["created_date"] = df_enero["created_date"].astype(str)
    with pytest.raises(ValueError, match="tipo fecha"):
        list(splits(df_enero))


def test_error_si_no_hay_historia(df_enero):
    with pytest.raises(ValueError, match="No hay datos anteriores"):
        list(splits(df_enero, valid_days=10))


def test_error_si_entrenamiento_tiene_una_clase(df_enero):
    df_enero["P_24h"] = 0
    with pytest.raises(ValueError, match="insuficiente"):
        list(splits(df_enero))


def test_aviso_si_validacion_tiene_una_clase(df_enero):
    df_enero.loc[df_enero["created_date"] >= "2025-01-10", "P_24h"] = 1
    with pytest.warns(UserWarning, match="una sola clase"):
        cortes = list(splits(df_enero))
    assert len(cortes) == N_FOLDS + 1


# ---------------------------------------------------------- Compatibilidad


def test_contrato_con_train_py(df_enero):
    cortes = list(splits(df_enero))
    nombres = [f"fold_{i}" for i in range(1, N_FOLDS + 1)] + ["test"]
    assert [corte[0] for corte in cortes] == nombres
    for nombre, train, valid, a, b in cortes:
        assert isinstance(nombre, str)
        assert isinstance(train, pd.DataFrame) and isinstance(valid, pd.DataFrame)
        assert isinstance(a, pd.Timestamp) and isinstance(b, pd.Timestamp)
        assert list(train.columns) == list(df_enero.columns)
        assert list(valid.columns) == list(df_enero.columns)


def test_equivalente_al_modulo_original(df_enero):
    df = df_enero.copy()
    df["label_ready"] = df["created_date"] + pd.Timedelta(hours=24)
    fechas_originales = [
        ("fold_1", "2025-01-09", "2025-01-14"),
        ("fold_2", "2025-01-14", "2025-01-19"),
        ("fold_3", "2025-01-19", "2025-01-25"),
        ("test", "2025-01-25", "2025-02-01"),
    ]
    for name, train, valid, a, b in splits(df, cuts=fechas_originales):
        # Reglas del temporal.py original del paquete
        train_original = df.loc[(df.created_date < a) & (df.label_ready <= a)]
        valid_original = df.loc[(df.created_date >= a) & (df.created_date < b)]
        assert train.index.equals(train_original.index)
        assert valid.index.equals(valid_original.index)


def test_resumen_coincide_con_splits(df_enero):
    resumen = cuts_summary(df_enero)
    cortes = list(splits(df_enero))
    assert len(resumen) == len(cortes)
    for fila, (nombre, train, valid, a, b) in zip(resumen.itertuples(), cortes):
        assert fila.cut == nombre
        assert fila.train_n == len(train)
        assert fila.valid_n == len(valid)
        assert fila.valid_start == a
        assert fila.valid_end_exclusive == b
        assert fila.train_end == a - LABEL_HORIZON
