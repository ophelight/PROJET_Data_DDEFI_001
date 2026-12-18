"""
Ajout de variables météo (Open-Meteo, archive ERA5) à un DataFrame de consommation.

Usage :
    from weather import add_weather
    df = add_weather(df, date_col="Date - Heure")            # plage du DataFrame
    df = add_weather(df, start="2020-01-01", end="2025-12-31")  # plage forcée
"""

import time
from pathlib import Path

import pandas as pd
import requests

URL = "https://archive-api.open-meteo.com/v1/archive"


WEATHER_VARS = [
    "temperature_2m",
    "apparent_temperature",
    "wind_speed_10m",
    "cloud_cover",
    "precipitation",
]

CITIES = {
    "Paris": (48.8566, 2.3522, 12.3),
    "Lyon": (45.7640, 4.8357, 2.3),
    "Marseille": (43.2965, 5.3698, 1.9),
    "Lille": (50.6292, 3.0573, 1.2),
    "Toulouse": (43.6047, 1.4442, 1.4),
    "Bordeaux": (44.8378, -0.5792, 1.4),
    "Nantes": (47.2184, -1.5536, 1.0),
    "Strasbourg": (48.5734, 7.7521, 0.8),
}


HDD_BASE = 17.0


CDD_BASE = 22.0


def _fetch_city(lat, lon, start, end, retries=4):
    """Météo horaire (UTC) d'un point. Réessaie en cas de limite de débit (429)."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start,
        "end_date": end,
        "hourly": ",".join(WEATHER_VARS),
        "timezone": "GMT",  # UTC : pas d'ambiguïté lors des changements d'heure
    }
    for attempt in range(retries):
        r = requests.get(URL, params=params, timeout=120)
        if r.status_code == 429:
            time.sleep(10 * (attempt + 1))
            continue
        r.raise_for_status()
        h = pd.DataFrame(r.json()["hourly"])
        h["time"] = pd.to_datetime(h["time"], utc=True)
        return h.set_index("time")[WEATHER_VARS]
    raise RuntimeError("Open-Meteo : limite de débit dépassée, réessaie plus tard.")


def fetch_weather(start, end, cache_path="meteo_cache.csv"):
    """Météo nationale horaire (moyenne pondérée des villes), avec cache CSV."""
    cities = CITIES
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    cache = Path(cache_path) if cache_path else None
    if cache is not None and cache.exists():
        w = pd.read_csv(cache, index_col=0, parse_dates=True)
        w.index = pd.to_datetime(w.index, utc=True)
        if w.index.min() <= start.tz_localize("UTC") + pd.Timedelta(
            days=1
        ) and w.index.max() >= end.tz_localize("UTC") - pd.Timedelta(days=1):
            print(f"Météo chargée depuis le cache : {cache}")
            return w

    total_w, acc = 0.0, None
    for name, (lat, lon, weight) in cities.items():
        print(f"Open-Meteo : {name}...")
        h = _fetch_city(lat, lon, start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))
        acc = h * weight if acc is None else acc.add(h * weight)
        total_w += weight
        time.sleep(1)  # politesse envers l'API gratuite
    weather = acc / total_w

    if cache is not None:
        weather.to_csv(cache)
    return weather


# --------------------------------------------------------------------------
# Variables dérivées
# --------------------------------------------------------------------------
def _derive_features(w):
    """Features utiles pour la conso. Calculées en UTC, donc sur une grille continue.
    Les fenêtres glissantes ne regardent que le passé (pas de fuite temporelle)."""
    t = w["temperature_2m"]
    w["hdd"] = (HDD_BASE - t).clip(lower=0)
    w["cdd"] = (t - CDD_BASE).clip(lower=0)
    w["temp_mean_24h"] = t.rolling(24, min_periods=24).mean()
    w["temp_mean_72h"] = t.rolling(72, min_periods=72).mean()
    # w["temp_lag_24h"] = t.shift(24)
    # w["temp_delta_24h"] = t - t.shift(24)
    return w


# --------------------------------------------------------------------------
# Fonction principale
# --------------------------------------------------------------------------
def add_weather(
    df,
    date_col="Date - Heure",
    start=None,
    end=None,
    cache_path="meteo_cache.csv",
    prefix="meteo_",
):
    """
    Ajoute les variables météo à `df`.

    - date_col : colonne datetime en heure de Paris, sans fuseau (comme dans Vulcain_Process).
    - start/end : par défaut, plage de dates de `df`.
    - Le pas de `df` (30 min) est comblé : chaque créneau reçoit la météo de son heure.
    """
    cities = CITIES
    d = df[date_col]
    start = start or d.min().normalize() - pd.Timedelta(
        days=4
    )  # marge pour les fenêtres glissantes
    end = end or d.max().normalize() + pd.Timedelta(days=1)

    weather = _derive_features(fetch_weather(start, end, cache_path))

    # UTC -> heure de Paris sans fuseau, comme la colonne date du DataFrame
    weather = weather.add_prefix(prefix)
    weather["_hour"] = weather.index.tz_convert("Europe/Paris").tz_localize(None)
    # Fin d'octobre : une heure locale apparaît deux fois ; on garde la première
    weather = weather.drop_duplicates("_hour")

    out = df.copy()
    out["_hour"] = out[date_col].dt.floor("h")
    out = out.merge(weather, on="_hour", how="left").drop(columns="_hour")
    out.index = df.index

    n_nan = out[f"{prefix}temperature_2m"].isna().sum()
    print(
        f"Météo ajoutée : {weather.shape[1] - 1} colonnes, "
        f"{n_nan} lignes sans météo sur {len(out)}"
    )
    return out
