"""Toy package for test.toy@1, with ways to misbehave (to test error paths):
x < -100 gives NaN; x == -999 raises; option forget=1 leaves output z unwritten."""
import numpy as np


class Toy:
    def __init__(self, config):
        self.scale = float(config.get("scale", "1.0"))
        self.forget = config.get("forget", "0") == "1"

    def infer(self, inputs, outputs):
        x, w, dt = inputs["x"], inputs["w"], inputs["dt"][0]
        if np.any(x == -999.0):
            raise ValueError("toy: x == -999")
        y = self.scale * x * dt
        y[x < -100.0] = np.nan
        outputs["y"][:] = y
        if not self.forget:
            outputs["z"][:] = w
        outputs["valid"][:] = (x > 0).astype(np.float64)


def create_emulator(config):
    return Toy(config)
