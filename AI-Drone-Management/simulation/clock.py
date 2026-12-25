"""Simulation clock: simulated seconds advance from wall-clock time x a speed factor (1x .. 200x).

State lives in the settings table (sim_t, sim_wall, sim_speed), so every viewer sees the same clock. Time only
advances while a page is polling: a wall-clock gap longer than MAX_GAP_S is not simulated, so a drone never jumps
ahead because nobody was watching. Speed 0 pauses the simulation.
"""
import threading
import time

from database.db import get_setting, set_setting

LOCK = threading.RLock()      # one stepper at a time (Streamlit sessions are threads of one process)
MAX_GAP_S = 10.0
DEFAULT_SPEED = 20.0


def speed():
    return max(0.0, float(get_setting("sim_speed", DEFAULT_SPEED)))


def set_speed(x):
    sync()                                   # settle the old speed first
    set_setting("sim_speed", max(0.0, float(x)))


def sim_time():
    """Current simulated time in seconds (read-only)."""
    return float(get_setting("sim_t", 0.0))


def sync(now=None):
    """Advance the stored clock to now. Returns (t_before, t_after) in simulated seconds."""
    with LOCK:
        now = time.time() if now is None else now
        t0 = float(get_setting("sim_t", 0.0))
        w0 = get_setting("sim_wall")
        dt = 0.0 if w0 is None else min(max(0.0, now - float(w0)), MAX_GAP_S) * speed()
        set_setting("sim_t", t0 + dt)
        set_setting("sim_wall", now)
        return t0, t0 + dt


def fmt(t):
    h, m = int(t // 3600), int(t % 3600 // 60)
    return f"{h:02d}:{m:02d}:{int(t % 60):02d}"
