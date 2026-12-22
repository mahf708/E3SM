"""Models of different emulated components that share one embedded interpreter can see each other here.

The ocean and sea-ice emulators run as separate CPL7 components, but on the same root rank their Python models live
in the same interpreter: the sea ice reports the ice the ocean emulator predicts (Samudra carries it as a prognostic)
by asking for the ocean model registered under ``"ocn"``.
"""

from __future__ import annotations

_MODELS: dict[str, object] = {}


def register(role: str, model: object) -> None:
    _MODELS[role] = model


def peek(role: str) -> object | None:
    """The model registered under ``role``, or None."""
    return _MODELS.get(role)


def get(role: str) -> object:
    if role not in _MODELS:
        raise RuntimeError(
            f"no emulated {role!r} model in this process; the sea ice emulator reads its ice from the ocean "
            f"emulator, so both must run on the same root rank (same ROOTPE for OCN and ICE)")
    return _MODELS[role]
