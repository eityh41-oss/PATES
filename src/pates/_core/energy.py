"""Energy consumption model.

PATES uses the polynomial law of the efficiency ``phi(v)``:

    phi(v) = w1*v^4 + w2*v^3 + w3*v^2 + w4*v + w5          (v in km/h)
    xi(v)  = v / (L_max * phi(v))                          (battery fraction / hour)

The polynomial is fitted on ``[v_floor_kmh, v_valid_max_kmh]`` (default
``[1, 60]`` km/h). Speeds below ``v_floor_kmh`` use ``xi(v_floor_kmh)``; speeds
above ``v_valid_max_kmh`` are extrapolated.

``energy.model`` may be omitted or set to ``polynomial``; other models are not
supported.
"""
import numpy as np

POLYNOMIAL = "polynomial"
#: Accepted alternative names of the energy model.
_ALIASES = {"legacy_qbm": POLYNOMIAL}


class EnergyModel:
    def __init__(self, omega, L_max_km, v_floor_kmh=1.0, v_valid_max_kmh=60.0,
                 model=POLYNOMIAL):
        # omega = [w1, w2, w3, w4, w5], highest degree first (np.polyval order).
        self.omega = np.asarray(omega, dtype=float)
        self.L_max_km = float(L_max_km)
        self.v_floor_kmh = float(v_floor_kmh)
        self.v_valid_max_kmh = float(v_valid_max_kmh)
        self.model = _ALIASES.get(str(model), str(model))
        if self.model != POLYNOMIAL:
            raise ValueError(f"energy.model must be {POLYNOMIAL!r}, got {model!r}")

    @classmethod
    def from_config(cls, cfg):
        e = cfg["energy"]
        return cls(
            e["omega"],
            e["L_max_km"],
            v_floor_kmh=e.get("v_floor_kmh", 1.0),
            v_valid_max_kmh=e.get("v_valid_max_kmh", 60.0),
            model=e.get("model", POLYNOMIAL),
        )

    def phi(self, v_kmh):
        """Efficiency polynomial phi(v); the output has the shape of ``v_kmh``."""
        v = np.asarray(v_kmh, dtype=float)
        return np.polyval(self.omega, v)

    def xi(self, v_kmh):
        """Energy consumption rate xi(v) (battery fraction per hour), non-negative.

        Speeds below ``v_floor_kmh`` are raised to the floor. A non-positive
        ``phi`` gives a rate of 0, so the result is always finite.
        """
        v = np.asarray(v_kmh, dtype=float)
        v_eff = np.maximum(v, self.v_floor_kmh)
        phi = self.phi(v_eff)
        with np.errstate(divide="ignore", invalid="ignore"):
            rate = np.where(phi > 0.0, v_eff / (self.L_max_km * phi), 0.0)
        return np.maximum(rate, 0.0)
