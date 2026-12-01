"""(Substituído por f1core/realdata.py, que traz 4 fontes com cache; mantido por compatibilidade.)

Carrega corridas REAIS com a biblioteca FastF1 e devolve o mesmo esquema do gerador
sintético: race, driver, stint, compound, tyre_age, lap, track_temp, lap_time.

Uso (precisa de internet e `pip install fastf1`):
    from fastf1_loader import load_races
    df = load_races([(2023, "Bahrain"), (2024, "Bahrain"), (2025, "Bahrain")])

ATENÇÃO: este módulo foi escrito conforme a API pública do FastF1, mas NÃO foi
executado no ambiente em que o projeto foi construído (sem acesso à internet).
Teste e ajuste nomes de colunas se a versão instalada diferir.
"""
import pandas as pd


def load_races(events, cache_dir="fastf1_cache"):
    import fastf1  # import tardio: dependência opcional
    fastf1.Cache.enable_cache(cache_dir)
    frames = []
    for k, (year, gp) in enumerate(events):
        ses = fastf1.get_session(year, gp, "R")
        ses.load(laps=True, weather=True, telemetry=False, messages=False)
        laps = ses.laps.copy()
        laps = laps[laps["IsAccurate"] & laps["PitInTime"].isna() & laps["PitOutTime"].isna()
                    & (laps["TrackStatus"].astype(str) == "1") & laps["LapTime"].notna()]
        laps = laps[laps["Compound"].isin(["SOFT", "MEDIUM", "HARD"])]
        temp = float(ses.weather_data["TrackTemp"].mean())
        df = pd.DataFrame({
            "race": k, "driver": laps["Driver"].values, "stint": laps["Stint"].values,
            "compound": laps["Compound"].map({"SOFT": "S", "MEDIUM": "M", "HARD": "H"}).values,
            "tyre_age": laps["TyreLife"].values, "lap": laps["LapNumber"].values,
            "track_temp": temp, "lap_time": laps["LapTime"].dt.total_seconds().values})
        frames.append(df)
    return pd.concat(frames, ignore_index=True)
