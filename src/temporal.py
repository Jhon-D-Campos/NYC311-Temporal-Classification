"""
Cortes temporales para validar modelos de NYC 311.

Cada corte entrena solo con el pasado (y con etiquetas ya conocidas)
y evalúa con el periodo inmediatamente posterior.
"""

import pandas as pd

# Parámetros por defecto de los cortes
TEST_DAYS = 7        # bloque final reservado para la prueba (una semana completa)
VALID_DAYS = 5       # días de cada ventana de validación
N_FOLDS = 3          # número de cortes de validación
TRAIN_DAYS = None    # None = ventana expansiva; un número = ventana deslizante de N días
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