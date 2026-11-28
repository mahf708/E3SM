"""Toy package for test.toy@1. x < -100 produces NaN (to test error paths)."""
import numpy as np


class Toy:
    def __init__(self, config):
        self.scale = float(config.get("scale", "1.0"))

    def infer(self, inputs, outputs):
        x, w, dt = inputs["x"], inputs["w"], inputs["dt"][0]
        y = self.scale * x * dt
        y[x < -100.0] = np.nan
        outputs["y"][:] = y
        outputs["z"][:] = w
        outputs["valid"][:] = (x > 0).astype(np.float64)


def create_emulator(config):
    return Toy(config)
