"""Stateless provider for the external_aerosol process: five constants.

Options: nccn [1/kg], tau_sw and tau_lw (per layer), ssa_sw, g_sw.
"""

DEFAULTS = {"nccn": 5.0e7, "tau_sw": 0.0, "ssa_sw": 1.0, "g_sw": 0.7,
            "tau_lw": 0.0}


class Provider:
    def __init__(self, options):
        unknown = set(options) - set(DEFAULTS)
        if unknown:
            raise KeyError(f"unknown provider options {sorted(unknown)}")
        self.values = {k: float(options.get(k, v))
                       for k, v in DEFAULTS.items()}

    def step(self, timestamp, dt, fields):
        fields["nccn"][...] = self.values["nccn"]
        for key in ("tau_sw", "ssa_sw", "g_sw", "tau_lw"):
            fields["aero_" + key][...] = self.values[key]


def create_provider(context, options):
    return Provider(options)
