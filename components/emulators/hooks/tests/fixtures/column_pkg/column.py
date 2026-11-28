"""test.column@1: arrays arrive shaped by their dims."""
import numpy as np


class Column:
    def infer(self, inputs, outputs):
        t, tsfc, dt = inputs["t"], inputs["tsfc"], inputs["dt"][0]
        assert t.ndim == 2 and tsfc.ndim == 1 and t.shape[0] == tsfc.shape[0], (t.shape, tsfc.shape)
        tend = (t - tsfc[:, None]) * dt
        outputs["tend"][...] = tend
        outputs["colsum"][...] = tend.sum(axis=1)
        outputs["ok"][...] = (tsfc > 0).astype(np.float64)


def create_emulator(config):
    return Column()
