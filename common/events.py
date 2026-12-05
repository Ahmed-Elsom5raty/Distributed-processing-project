"""Small event helpers shared by every mode (no Dask dependency)."""
import time


def emit_event(events, on_event, event):
    # record an event and hand it to the live callback immediately
    events.append(event)
    if on_event:
        on_event(event)


def stopped_event(events, on_event):
    emit_event(events, on_event, {"time": time.time(), "event": "stopped"})
