"""Minimal 1D Ekman model for single runs and parameter ensembles """

from copy import deepcopy
from pathlib import Path
from typing import Sequence
import yaml

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

from src.configs.config import EkmanConfig



# ======================================================================================================================

class EkmanEns:
    """ Ekman run for single-member OR ensemble   ||   all members share a grid and clock """

    def __init__(
        self, 
        ug: float | Sequence[float], 
        vg: float | Sequence[float], 
        K: float | Sequence[float], 
        config: EkmanConfig, 
        random_seed: int =14
        ):
        
        self.config = config
        self.random_seed = random_seed
    
        # --- Handle vertical coordinate-system
        self.lz = config.domain["lz"]
        self.nz = config.domain["nz"]
        self.dz = config.domain["dz"]
        self.z = np.linspace(0, self.lz, self.nz + 1)


        # --- Handle timing
        self.t_spinup = config.timing["spinup_seconds"]
        self.dt_max = config.timing["dt_max"]
        self.t_tot = config.timing["total_run_time"]
        self.dt_write = config.timing["output_interval"]

        # --- Handle forcing
        self.fcor = config.parameters["fcor"]
        self.kappa = config.parameters["kappa"]
        # Make parameters 1d, s.t. we can they can be assinged to each ensemble member
        self.ug, self.vg, self.K = [
            a.copy() for a in np.broadcast_arrays(
                *[np.array(x, dtype=float, ndmin=1) for x in (ug, vg, K)]
            )
        ]

        self.n_members = len(self.K)
        self.is_ensemble = self.n_members > 1
        
        if np.any(self.K <= 0):
            raise ValueError("K must be positive")

        self.u = self.ug[:, None] * self.z[None, :] / self.lz
        self.v = np.broadcast_to(self.vg[:, None], self.u.shape).copy()
        self.time = 0.0
        self._boundaries()
        self.history = [self._snapshot()]

    @property
    def dt(self):
        """ One stable step for every member, based on the largest K """
        return min(0.45 * self.dz**2 / self.K.max(), self.dt_max)

    def _boundaries(self):
        self.u[:, 0], self.v[:, 0] = 0.0, 0.0
        self.u[:, -1], self.v[:, -1] = self.ug, self.vg


    def non_local_step(self, u, v, dt):
        h = self.lz
        z0 = self.z0
        ug = self.ug
        vg = self.ug
        fcor = self.fcor
        kappa = self.kappa





        self.u[:, 1:-1] += dt * du
        self.v[:, 1:-1] += dt * dv
        # --- Update timestep
        self.time += dt


    def step(self, dt=None):
        """ Forward Euler; both tendencies use the old wind fields """
        dt = self.dt if dt is None else dt

        # Constant eddy-diffusivity 
        Km = self.K[:, None]

        # Laplacian of wind (diffusion term)
        d2udz2 = 1 / self.dz**2 * (self.u[:, 2:] - 2*self.u[:, 1:-1] + self.u[:, :-2])
        d2vdz2 = 1 / self.dz**2 * (self.v[:, 2:] - 2*self.v[:, 1:-1] + self.v[:, :-2])

        # Ageostrophic Corilois force: f(v-v_g) and f(u-u_g)
        def _acc_ageo(wind, gwind): 
            return self.fcor * (wind[:, 1:-1] - gwind[:, None])
        
        # Tendencies: du / dt = f(v-v_g) + K d2u/dz2    &&      dv / dt = -f(u-u_g) + K d2v/dz2
        du = Km * d2udz2 + _acc_ageo(self.v, self.vg) 
        dv = Km * d2vdz2 - _acc_ageo(self.u, self.ug) 

        self.u[:, 1:-1] += dt * du
        self.v[:, 1:-1] += dt * dv
        
        # --- Update timestep
        self.time += dt


    def _snapshot(self):
        return (self.time, self.u.copy(), self.v.copy(),
                self.ug.copy(), self.vg.copy(), self.K.copy())

    def _record(self):
        state = self._snapshot()
        if abs(self.history[-1][0] - self.time) < 1e-9:
            self.history[-1] = state  # At an analysis time, keep posterior in history.
        else:
            self.history.append(state)

    def _integrate(self, until, record):
        if until < self.time - 1e-9:
            raise ValueError("Cannot integrate backwards")
        while self.time < until - 1e-9:
            if record:
                interval = self.dt_write
                next_output = (int((self.time + 1e-9) / interval) + 1) * interval
                target = min(until, next_output)
            else:
                target = until
            self.step(min(self.dt, target - self.time))
            if abs(self.time - target) < 1e-9:
                self.time = float(target)
                if record:
                    self._record()

    def spin_up(self):
        """ Independently spin up all members, then reset the clock to t0=0 """
        if self.time != 0:
            raise ValueError("Spin-up must precede the forecast")
        self._integrate(self.config.timing["spinup_seconds"], record=False)
        self.time = 0.0
        self.history = [self._snapshot()]
        return self

    def run(self, until):
        """ Run until absolute time (seconds after spin-up); return history """
        self._integrate(float(until), record=True)
        return self.dataset()

    def _parameter(self, value):
        return np.broadcast_to(np.asarray(value, float), (self.n_members,)).copy()

    def _profile(self, value):
        """Broadcast a full/interior profile to (ensemble, interior z) """
        a = np.asarray(value, dtype=float)
        if a.ndim == 1 and a.size in (len(self.z), len(self.z)-2):
            a = a[None, :]
        if a.ndim and a.shape[-1] == len(self.z):
            a = a[..., 1:-1]  # Boundary levels are prescribed, not estimated.
        return np.broadcast_to(a, (self.n_members, len(self.z)-2))

    def update(self, u=None, v=None, ug=None, vg=None, K=None, du=None, dv=None):
        """ Replace profiles/parameters or add wind increments at current time """
        if K is not None and np.any(self._parameter(K) <= 0):
            raise ValueError("K must be positive")
        if u is not None:
            self.u[:, 1:-1] = self._profile(u)
        if v is not None:
            self.v[:, 1:-1] = self._profile(v)
        if du is not None:
            self.u[:, 1:-1] += self._profile(du)
        if dv is not None:
            self.v[:, 1:-1] += self._profile(dv)
        for name, value in (("ug", ug), ("vg", vg), ("K", K)):
            if value is not None:
                setattr(self, name, self._parameter(value))
        self._boundaries()
        self._record()
        return self


    def state_vector(self, variables=("u", "v", "ug", "vg", "K")):
        """ (N, D) matrix for the EnKF; u and v exclude fixed boundary levels """
        if isinstance(variables, str):
            variables = (variables,)
        parts = [getattr(self, v) if v in ("u", "v")
                 else getattr(self, v)[:, None] for v in variables]
        return np.concatenate(parts, axis=1).copy()

    def set_state_vector(self, X, variables=("u", "v", "ug", "vg", "K")):
        """Apply an EnKF posterior shaped (N, D) or (N, *, *) """
        if isinstance(variables, str):
            variables = (variables,)
        X = np.asarray(X, float).reshape(self.n_members, -1)
        sizes = [self.nz+1 if v in ("u", "v") else 1 for v in variables]
        if X.shape[1] != sum(sizes):
            raise ValueError("Posterior size does not match selected variables")
        values = {}
        i = 0
        for name, size in zip(variables, sizes):
            block = X[:, i:i+size]
            values[name] = block if name in ("u", "v") else block[:, 0]
            i += size
        self.update(**values)


    def copy(self):
        """ Independent copy for branching forecasts """
        return deepcopy(self)


    def current(self):
        """ Return xr.Dataset of current state (wihtout history) """
        return xr.Dataset(
            {"u": (("ensemble", "z"), self.u.copy()),
             "v": (("ensemble", "z"), self.v.copy()),
             "u_g": ("ensemble", self.ug.copy()),
             "v_g": ("ensemble", self.vg.copy()),
             "K": ("ensemble", self.K.copy())},
            coords={"ensemble": np.arange(1, self.n_members+1),
                    "z": self.z, "time": self.time},
        )


    def dataset(self):
        """
        Return saved profiles with shared 1D time coordinate 
            TODO: if dt will be member dependent, round times to dt_write
        """
        ds = xr.Dataset(
            {"u": (("ensemble", "time", "z"), np.stack([h[1] for h in self.history], axis=1)),
             "v": (("ensemble", "time", "z"), np.stack([h[2] for h in self.history], axis=1)),
             "u_g": (("ensemble", "time"), np.stack([h[3] for h in self.history], axis=1)),
             "v_g": (("ensemble", "time"), np.stack([h[4] for h in self.history], axis=1)),
             "K": (("ensemble", "time"), np.stack([h[5] for h in self.history], axis=1))},
            coords={"ensemble": np.arange(1, self.n_members+1),
                    "time": [h[0] for h in self.history], 
                    "z": self.z},
        )

        if ds.ensemble.size==1:
            return ds.squeeze()
        else:
            return ds


def _error(forecast, reference):
    """Require identical coordinates rather than silently aligning by intersection """
    forecast, reference = xr.align(forecast, reference, join="exact")
    return forecast - reference


def rmse(forecast, reference, dim=None):
    return np.sqrt((_error(forecast, reference)**2).mean(dim=dim))


def bias(forecast, reference, dim=None):
    return _error(forecast, reference).mean(dim=dim)


def mae(forecast, reference, dim=None):
    return abs(_error(forecast, reference)).mean(dim=dim)


def vector_rmse(forecast, reference, dim=None):
    return np.sqrt((_error(forecast.u, reference.u)**2 +
                    _error(forecast.v, reference.v)**2).mean(dim=dim))


