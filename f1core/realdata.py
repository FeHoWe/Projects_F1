"""Camada de dados REAIS de F1 — quatro fontes gratuitas com a mesma saída normalizada.

Fontes (todas gratuitas, sem chave):
  • TracingInsights (GitHub, JSON)  -> `ti_*`        ✅ TESTADA com dados reais (2026)
  • OpenF1 (REST, 2023+)            -> `openf1_*`    ⚠ NÃO TESTADA (sem acesso de rede no ambiente de desenvolvimento)
  • Jolpica-F1 (Ergast, 1950+)      -> `jolpica_*`   ⚠ NÃO TESTADA
  • FastF1 (biblioteca Python)      -> `fastf1_*`    ⚠ NÃO TESTADA

Saída normalizada de voltas (DataFrame): race, driver, team, lap, time_s, compound, tyre_age, stint,
track_temp, air_temp, pit_in, pit_out, status, valid.  Telemetria de uma volta: dict de arrays numpy
(t [s], dist [m], speed [m/s], throttle, brake, x, y [m]).
Todos os pedidos usam cache em disco (F1_CACHE, padrão ~/.f1cache) e respeitam limites de taxa.
"""
from __future__ import annotations
import hashlib, json, os, time
from pathlib import Path
from urllib.parse import quote
import numpy as np, pandas as pd

CACHE = Path(os.environ.get("F1_CACHE", Path.home() / ".f1cache")); CACHE.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "f1-portfolio/1.0 (estudo; github)"}
_last = {}


def _get(url: str, params: dict | None = None, min_interval: float = 0.0, as_json=True):
    """GET com cache em disco, espera mínima entre chamadas ao mesmo host e 3 tentativas."""
    import requests
    key = hashlib.sha1((url + json.dumps(params or {}, sort_keys=True)).encode()).hexdigest()
    f = CACHE / (key + ".json")
    if f.exists():
        return json.loads(f.read_text())
    host = url.split("/")[2]
    for k in range(3):
        wait = min_interval - (time.time() - _last.get(host, 0))
        if wait > 0: time.sleep(wait)
        _last[host] = time.time()
        r = requests.get(url, params=params, headers=UA, timeout=60)
        if r.status_code == 429: time.sleep(2 ** (k + 1)); continue
        r.raise_for_status()
        data = r.json() if as_json else r.text
        f.write_text(json.dumps(data)); return data
    raise RuntimeError(f"falha ao obter {url}")


def _norm_laps(df: pd.DataFrame, race: str) -> pd.DataFrame:
    df = df.copy(); df["race"] = race
    cols = ["race", "driver", "team", "lap", "time_s", "compound", "tyre_age", "stint", "track_temp", "air_temp", "pit_in", "pit_out", "status", "valid"]
    for c in cols:
        if c not in df: df[c] = np.nan
    return df[cols]


# =============================================================== TracingInsights (TESTADA)
TI_BASE = "https://raw.githubusercontent.com/TracingInsights/{year}/main/{event}/{session}/{file}"


def _ti(year, event, session, file):
    return _get(TI_BASE.format(year=year, event=quote(event), session=quote(session), file=quote(file)))


def ti_laps(event: str, session: str = "Race", year: int = 2026) -> pd.DataFrame:
    """Voltas de uma sessão (todos os pilotos) já normalizadas."""
    d = _ti(year, event, session, "session_laptimes.json")
    n = len(d["lap"]); num = lambda v: pd.to_numeric(pd.Series(v), errors="coerce")
    df = pd.DataFrame(dict(driver=d["drv"], team=d["team"], lap=d["lap"], time_s=num(d["time"]), compound=d["compound"],
                           tyre_age=num(d["life"]), stint=num(d["stint"]), track_temp=num(d["wTT"]), air_temp=num(d["wAT"]),
                           pit_in=[str(x) != "None" for x in d["pin"]], pit_out=[str(x) != "None" for x in d["pout"]],
                           status=[str(x) for x in d["status"]], deleted=[str(x) == "True" for x in d["del"]]))
    df["valid"] = (df.status == "1") & ~df.pit_in & ~df.pit_out & ~df.deleted & df.time_s.notna() & (df.lap > 1)   # 1 = pista livre
    return _norm_laps(df, f"{year}-{event}")


def ti_fastest_lap_telemetry(event: str, session: str = "Qualifying", driver: str | None = None, year: int = 2026) -> dict:
    """Telemetria da volta mais rápida (do piloto dado, ou da sessão toda)."""
    lt = ti_laps(event, session, year)
    lt = lt[lt.valid | (session != "Race") & lt.time_s.notna() & (lt.lap > 1)]
    if driver: lt = lt[lt.driver == driver]
    best = lt.loc[lt.time_s.idxmin()]
    t = _ti(year, event, session, f"{best.driver}/{int(best.lap)}_tel.json")["tel"]
    out = dict(driver=best.driver, lap=int(best.lap), lap_time=float(best.time_s), t=np.array(t["time"], float), dist=np.array(t["distance"], float),
               speed=np.array(t["speed"], float) / 3.6, throttle=np.array(t["throttle"], float), brake=np.array(t["brake"], float),
               x=np.array(t["x"], float) / 10.0, y=np.array(t["y"], float) / 10.0)          # X/Y vêm em décimos de metro
    return out


# =============================================================== OpenF1 (NÃO TESTADA)
OPENF1 = "https://api.openf1.org/v1"


def openf1(endpoint: str, **params):
    """Consulta genérica (limite gratuito: 3 req/s, 30/min -> espera 2,2 s)."""
    return _get(f"{OPENF1}/{endpoint}", params, min_interval=2.2)


def openf1_session_key(year: int, country: str, session_name: str = "Race") -> int:
    s = openf1("sessions", year=year, country_name=country, session_name=session_name)
    if not s: raise LookupError("sessão não encontrada no OpenF1")
    return s[-1]["session_key"]


def openf1_laps(year: int, country: str, session_name: str = "Race") -> pd.DataFrame:
    sk = openf1_session_key(year, country, session_name)
    drivers = {d["driver_number"]: d for d in openf1("drivers", session_key=sk)}
    laps = pd.DataFrame(openf1("laps", session_key=sk)); stints = pd.DataFrame(openf1("stints", session_key=sk))
    weather = pd.DataFrame(openf1("weather", session_key=sk))
    rows = []
    for _, l in laps.iterrows():
        st = stints[(stints.driver_number == l.driver_number) & (stints.lap_start <= l.lap_number) & (stints.lap_end >= l.lap_number)]
        comp, age0, stn = (st.iloc[0].compound, st.iloc[0].tyre_age_at_start, st.iloc[0].stint_number) if len(st) else (None, 0, np.nan)
        age = l.lap_number - (st.iloc[0].lap_start if len(st) else l.lap_number) + (age0 or 0) + 1
        tt = float(weather.track_temperature.mean()) if len(weather) else np.nan
        rows.append(dict(driver=drivers.get(l.driver_number, {}).get("name_acronym", str(l.driver_number)), team=drivers.get(l.driver_number, {}).get("team_name"),
                         lap=l.lap_number, time_s=l.lap_duration, compound=comp, tyre_age=age, stint=stn, track_temp=tt, air_temp=float(weather.air_temperature.mean()) if len(weather) else np.nan,
                         pit_in=False, pit_out=bool(l.get("is_pit_out_lap", False)), status="1"))
    df = pd.DataFrame(rows); df["valid"] = df.time_s.notna() & ~df.pit_out & (df.lap > 1)
    return _norm_laps(df, f"{year}-{country}")


def openf1_fastest_lap_telemetry(year: int, country: str, driver_number: int, session_name: str = "Qualifying") -> dict:
    """car_data (≈3,7 Hz: speed, throttle, brake) + location (x, y) da volta mais rápida do piloto."""
    sk = openf1_session_key(year, country, session_name)
    laps = pd.DataFrame(openf1("laps", session_key=sk, driver_number=driver_number)).dropna(subset=["lap_duration"])
    lap = laps.loc[laps.lap_duration.idxmin()]; t0 = pd.Timestamp(lap.date_start); t1 = t0 + pd.Timedelta(seconds=float(lap.lap_duration))
    q = dict(session_key=sk, driver_number=driver_number); win = {"date>": t0.isoformat(), "date<": t1.isoformat()}
    car = pd.DataFrame(openf1("car_data", **q, **win)); loc = pd.DataFrame(openf1("location", **q, **win))
    ts = lambda d: (pd.to_datetime(d.date) - t0).dt.total_seconds().to_numpy()
    tc = ts(car); tl = ts(loc)
    x = np.interp(tc, tl, loc.x.to_numpy() / 10.0); y = np.interp(tc, tl, loc.y.to_numpy() / 10.0)   # location em décimos de metro
    v = car.speed.to_numpy() / 3.6; dist = np.concatenate([[0], np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(tc))])
    return dict(driver=str(driver_number), lap=int(lap.lap_number), lap_time=float(lap.lap_duration), t=tc, dist=dist, speed=v,
                throttle=car.throttle.to_numpy(float), brake=car.brake.to_numpy(float), x=x, y=y)


# =============================================================== Jolpica-F1 / Ergast (NÃO TESTADA)
JOLPICA = "https://api.jolpi.ca/ergast/f1"


def jolpica_laps(year: int, rnd: int) -> pd.DataFrame:
    """Tempos de volta oficiais (sem pneu) — pagina em blocos de 100."""
    rows, off = [], 0
    while True:
        d = _get(f"{JOLPICA}/{year}/{rnd}/laps.json", dict(limit=100, offset=off), min_interval=0.5)["MRData"]
        races = d["RaceTable"]["Races"]
        if not races: break
        for lap in races[0]["Laps"]:
            for t in lap["Timings"]:
                m, s = t["time"].split(":"); rows.append(dict(driver=t["driverId"], lap=int(lap["number"]), time_s=int(m) * 60 + float(s), position=int(t["position"])))
        off += 100
        if off >= int(d["total"]): break
    return pd.DataFrame(rows)


def jolpica_results(year: int, rnd: int) -> pd.DataFrame:
    d = _get(f"{JOLPICA}/{year}/{rnd}/results.json", min_interval=0.5)["MRData"]["RaceTable"]["Races"][0]
    return pd.DataFrame([dict(pos=int(r["position"]), driver=r["Driver"]["code"], team=r["Constructor"]["name"], grid=int(r["grid"]), status=r["status"]) for r in d["Results"]])


def jolpica_pitstops(year: int, rnd: int) -> pd.DataFrame:
    d = _get(f"{JOLPICA}/{year}/{rnd}/pitstops.json", dict(limit=100), min_interval=0.5)["MRData"]["RaceTable"]["Races"]
    return pd.DataFrame(d[0]["PitStops"]) if d else pd.DataFrame()


# =============================================================== FastF1 (NÃO TESTADA)
def fastf1_laps(year: int, gp: str, session: str = "R", cache: str | None = None) -> pd.DataFrame:
    import fastf1
    fastf1.Cache.enable_cache(cache or str(CACHE / "fastf1")) if (cache or CACHE).exists() else None
    s = fastf1.get_session(year, gp, session); s.load(telemetry=False, weather=True, messages=False)
    L = s.laps.copy(); w = s.weather_data
    df = pd.DataFrame(dict(driver=L.Driver, team=L.Team, lap=L.LapNumber, time_s=L.LapTime.dt.total_seconds(), compound=L.Compound, tyre_age=L.TyreLife,
                           stint=L.Stint, track_temp=float(w.TrackTemp.mean()), air_temp=float(w.AirTemp.mean()), pit_in=L.PitInTime.notna(), pit_out=L.PitOutTime.notna(),
                           status=L.TrackStatus.astype(str)))
    df["valid"] = (df.status == "1") & ~df.pit_in & ~df.pit_out & df.time_s.notna() & (df.lap > 1) & L.IsAccurate.fillna(False).to_numpy()
    return _norm_laps(df, f"{year}-{gp}")


def fastf1_fastest_lap_telemetry(year: int, gp: str, session: str = "Q", driver: str | None = None) -> dict:
    import fastf1
    s = fastf1.get_session(year, gp, session); s.load(telemetry=True, weather=False, messages=False)
    lap = (s.laps.pick_drivers(driver) if driver else s.laps).pick_fastest(); tel = lap.get_telemetry().add_distance()
    return dict(driver=lap.Driver, lap=int(lap.LapNumber), lap_time=lap.LapTime.total_seconds(), t=tel.Time.dt.total_seconds().to_numpy(), dist=tel.Distance.to_numpy(),
                speed=tel.Speed.to_numpy() / 3.6, throttle=tel.Throttle.to_numpy(float), brake=tel.Brake.to_numpy(float), x=tel.X.to_numpy() / 10.0, y=tel.Y.to_numpy() / 10.0)


# =============================================================== fachada com fallback
def load_laps(event: str, year: int = 2026, session: str = "Race", sources=("tracinginsights", "openf1", "fastf1"), country: str | None = None, gp: str | None = None):
    """Tenta as fontes na ordem dada e devolve (DataFrame, nome_da_fonte)."""
    err = []
    for s in sources:
        try:
            if s == "tracinginsights": return ti_laps(event, session, year), s
            if s == "openf1": return openf1_laps(year, country or event.replace(" Grand Prix", ""), session), s
            if s == "fastf1": return fastf1_laps(year, gp or event, "R" if session == "Race" else session), s
        except Exception as e:
            err.append(f"{s}: {type(e).__name__}: {str(e)[:80]}")
    raise RuntimeError("nenhuma fonte respondeu: " + " | ".join(err))


def track_and_traces(tel: dict, ds: float = 5.0, name: str = "pista real"):
    """Telemetria de uma volta -> (Track fechada a partir do XY, velocidade real e freio [0/1] reamostrados em s)."""
    from .track import track_from_xy
    tr = track_from_xy(tel["x"], tel["y"], ds=ds, name=name)
    arc = np.r_[0, np.cumsum(np.hypot(np.diff(tel["x"]), np.diff(tel["y"])))]; sr = arc * tr.length / arc[-1]
    return tr, np.interp(tr.s, sr, tel["speed"]), (np.interp(tr.s, sr, tel["brake"]) > 0.5).astype(float)
