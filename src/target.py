import pandas as pd


def make_target(df, observed_until=None):
    df = df.copy()
    df["created_date"] = pd.to_datetime(df["created_date"], errors="coerce")
    df["closed_date"] = pd.to_datetime(df["closed_date"], errors="coerce")
    df = df.dropna(subset=["created_date", "unique_key"])
    if df["unique_key"].duplicated().any():
        raise ValueError("Identificadores duplicados")
    df = df.loc[df.closed_date.isna() | (df.closed_date >= df.created_date)].copy()
    df["label_ready"] = df.created_date + pd.Timedelta(hours=24)
    if observed_until is None:
        raise ValueError("Indicar fecha local de observación de la fuente")
    df = df.loc[df.label_ready <= pd.Timestamp(observed_until)].copy()
    df["P_24h"] = (df.closed_date.notna() & (df.closed_date < df.label_ready)).astype(
        int
    )
    df["hour"] = df.created_date.dt.hour
    df["weekday"] = df.created_date.dt.day_name()
    return df.sort_values(["created_date", "unique_key"]).reset_index(drop=True)
