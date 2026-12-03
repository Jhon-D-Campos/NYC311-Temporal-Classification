"""
Cortes temporales para validar modelos de NYC 311.

Cada corte entrena solo con el pasado (y con etiquetas ya conocidas)
y evalúa con el periodo inmediatamente posterior.
"""

import warnings

import pandas as pd

# Parámetros por defecto de los cortes
TEST_DAYS = 7  # bloque final reservado para la prueba (una semana completa)
VALID_DAYS = 5  # días de cada ventana de validación
N_FOLDS = 3  # número de cortes de validación
TRAIN_DAYS = None  # None = ventana expansiva; un número = ventana deslizante de N días
LABEL_HORIZON = pd.Timedelta(hours=24)  # tiempo para conocer P_24h


def temporal_cuts(df, test_days=TEST_DAYS, valid_days=VALID_DAYS, n_folds=N_FOLDS):
    """
    Calcula las fechas de cada corte a partir de los datos.

    Returns: lista de tuplas (nombre, inicio, fin) en orden cronológico.
    Cada intervalo es semiabierto [inicio, fin) y el último corte es 'test'.
    """
    end = df["created_date"].max().normalize() + pd.Timedelta(days=1)
    test_start = end - pd.Timedelta(days=test_days)

    cuts = [("test", test_start, end)]
    b = test_start
    for i in range(n_folds, 0, -1):
        a = b - pd.Timedelta(days=valid_days)
        cuts.insert(0, (f"fold_{i}", a, b))
        b = a

    if df["created_date"].min() >= cuts[0][1]:
        raise ValueError("No hay datos anteriores al primer corte para entrenar.")

    return cuts


def split_cut(df, a, b, train_days=TRAIN_DAYS, label_horizon=LABEL_HORIZON):
    """
    Separa entrenamiento y validación para un corte [a, b).

    Entrenamiento: solicitudes registradas antes de a cuya etiqueta ya se
    conocía en a (madurez). Con train_days, solo los últimos N días (ventana
    deslizante). Validación: solicitudes registradas en [a, b).

    Returns: (train, valid) como DataFrames con todas sus columnas.
    """
    if "label_ready" in df.columns:
        ready = df["label_ready"]
    else:
        ready = df["created_date"] + label_horizon

    train_mask = (df["created_date"] < a) & (ready <= a)
    if train_days is not None:
        train_mask &= df["created_date"] >= a - pd.Timedelta(days=train_days)

    valid_mask = (df["created_date"] >= a) & (df["created_date"] < b)

    return df.loc[train_mask], df.loc[valid_mask]


def _check_input(df):
    """Verifica que df tenga las columnas y tipos que necesita el módulo."""
    for col in ["created_date", "P_24h"]:
        if col not in df.columns:
            raise ValueError(f"Falta la columna '{col}' en los datos.")
    if not pd.api.types.is_datetime64_any_dtype(df["created_date"]):
        raise ValueError("La columna 'created_date' debe ser de tipo fecha.")


def splits(
    df,
    cuts=None,
    test_days=TEST_DAYS,
    valid_days=VALID_DAYS,
    n_folds=N_FOLDS,
    train_days=TRAIN_DAYS,
    label_horizon=LABEL_HORIZON,
):
    """
    Genera los cortes temporales uno por uno.

    Si cuts es None, las fechas se calculan con temporal_cuts. También acepta
    una lista explícita de tuplas (nombre, inicio, fin).

    Yields: (nombre, train, valid, a, b) para fold_1 ... fold_n y al final 'test'.
    """
    _check_input(df)
    if cuts is None:
        cuts = temporal_cuts(df, test_days, valid_days, n_folds)

    for name, start, end in cuts:
        a, b = pd.Timestamp(start), pd.Timestamp(end)
        train, valid = split_cut(df, a, b, train_days, label_horizon)

        if train.empty or valid.empty or train["P_24h"].nunique() != 2:
            raise ValueError(f"Corte {name} insuficiente: revisa fechas o datos.")
        if valid["P_24h"].nunique() != 2:
            warnings.warn(
                f"La validación de {name} tiene una sola clase; "
                "algunas métricas no serán informativas."
            )

        yield name, train, valid, a, b


def cuts_summary(df, **kwargs):
    """
    Resume cada corte: fechas, número de solicitudes y % de P_24h = 1.

    Acepta los mismos parámetros opcionales que splits (cuts, train_days, ...).

    Returns: DataFrame con una fila por corte.
    """
    rows = []
    for name, train, valid, a, b in splits(df, **kwargs):
        rows.append(
            {
                "cut": name,
                "train_start": train["created_date"].min(),
                "train_end": train["created_date"].max(),
                "train_n": len(train),
                "train_pct_p24h": round(train["P_24h"].mean() * 100, 1),
                "valid_start": a,
                "valid_end_exclusive": b,
                "valid_n": len(valid),
                "valid_pct_p24h": round(valid["P_24h"].mean() * 100, 1),
            }
        )
    return pd.DataFrame(rows)
