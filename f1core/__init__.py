"""f1core: núcleo compartilhado (aerodinâmica, pista, simulador de volta)."""
from .aero import WingModel
from .track import Track, make_track
from .lapsim import Vehicle, simulate_lap
from .active import active_mode, simulate_active

__all__ = ["WingModel", "Track", "make_track", "Vehicle", "simulate_lap", "active_mode", "simulate_active"]
