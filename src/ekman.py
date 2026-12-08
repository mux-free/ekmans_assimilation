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
        config: EkmanConfig, 
        random_seed: int =14
        ):
        
        self.config = config
        self.random_seed = random_seed
    

        # --- Handle vertical coordinate-system
        self.lz = config.domain["lz"]
        self.nz = config.domain["nz"]
        self.dz = config.domain["dz"]
        
        self.zh = np.linspace(0, self.lz, self.nz + 1)
        self.z = 0.5 * (self.zh[:-1] + self.zh[1:])
        # self.z = np.linspace(0, self.lz, self.nz + 1)


        # --- Handle timing
        self.t_spinup = config.timing["spinup_seconds"]
        self.dt_max = config.timing["dt_max"]
        self.t_tot = config.timing["total_run_time"]
        self.dt_write = config.timing["output_interval"]

        # --- Handle forcings (for now ug and vg)
        # Make parameters 1d, s.t. we can they can be assinged to each ensemble member
        self.ug, self.vg = [
            a.copy() for a in np.broadcast_arrays(
                *[np.array(x, dtype=float, ndmin=1) for x in (ug, vg)]
            )
        ]
        

        # --- Handle parameters
        self.fcor = config.parameters["fcor"]
        self.kappa = config.parameters["kappa"]
        self.z0 = config.parameters["z0"]
        self.n_members = len(self.ug)
        self.is_ensemble = self.n_members > 1
        

        # --- Initialise Model 
        self.u = self.ug[:, None] * self.z[None, :] / self.lz
        self.v = np.broadcast_to(self.vg[:, None], self.u.shape).copy()
        self.time = 0.0
        self.history = [self._snapshot()]

        self._apply_top_boundary()


    def _compute_Km(self):
        M1 = np.hypot(self.u[:, 0], self.v[:, 0])
        ustar = self.kappa * M1 / np.log(self.z[0] / self.z0)
        zh = self.zh[None, :]
        return self.kappa * ustar[:, None] * zh * (1 - zh / self.lz)**2


    @property
    def dt(self):
        
        # Surface drag and friction velocity
        M1 = np.hypot(self.u[:, 0], self.v[:, 0])
        CD = (self.kappa / np.log(self.z[0] / self.z0))**2
        
        # Interior faces only: shape (n_members, nz - 1)
        Km_int = self._compute_Km()[:, 1:-1]

        rate = np.zeros_like(self.u)
        rate[:, :-1] += Km_int / self.dz**2
        rate[:, 1:]  += Km_int / self.dz**2

        # Nonlinear surface drag
        rate[:, 0] += 2 * CD * M1 / self.dz

        ustar = np.sqrt(CD) * M1
        # Interior flux levels
        zh = self.zh[1:-1]
        
        # Last wind level is prescribed, not prognostic
        max_rate = rate[:, :-1].max()
        return min(self.dt_max, 0.8 / max_rate) if max_rate > 0 else self.dt_max
        
        

    def _apply_top_boundary(self):
        self.u[:, -1] = self.ug
        self.v[:, -1] = self.vg


    def step_K_nonlocal(self, dt: float):
        """ Time-step for u and v using non-local diffusion scheme"""

        # --- Ensure top boundaries (geo-wind)        
        self._apply_top_boundary()
        
        # --- Surface properties: wind-speed and surface drag
        M1 = np.hypot(self.u[:, 0], self.v[:, 0])
        CD = (self.kappa / np.log(self.z[0] / self.z0))**2  # Neutral surface drag

        # --- Compute Km(z) profile
        Km = self._compute_Km()
        Km_int = Km[:, 1:-1]

        # --- Compute Momentum fluxes
        uw = np.zeros((self.n_members, self.nz + 1))
        vw = np.zeros_like(uw)
        
        # Interior momentum fluxes
        uw[:, 1:-1] = -Km_int * np.diff(self.u, axis=-1) / self.dz    # Km_{i+1/2} * (u_{i+1}-u_{i}) / dz
        vw[:, 1:-1] = -Km_int * np.diff(self.v, axis=-1) / self.dz    # Km_{i+1/2} * (v_{i+1}-v_{i}) / dz
                
        # Lower Boundary momentum fluxes
        uw[:, 0] = -CD * M1 * self.u[:, 0]
        vw[:, 0] = -CD * M1 * self.v[:, 0]
        
        # Both tendencies use the old winds
        du =  self.fcor * (self.v - self.vg[:, None]) - np.diff(uw, axis=-1) / self.dz
        dv = -self.fcor * (self.u - self.ug[:, None]) - np.diff(vw, axis=-1) / self.dz
    
        # --- Update all prognostic wind levels (except the prescribed last level)
        self.u[:, :-1] += dt * du[:, :-1]
        self.v[:, :-1] += dt * dv[:, :-1]

        self.time += dt

        # # Top momentum flux = 0
        # uw[:, -1], vw[:, -1] = 0, 0
        
        

    def _snapshot(self):
        return (
            self.time,
            self.u.copy(), self.v.copy(),
            self.ug.copy(), self.vg.copy(),
            self._compute_Km(),
        )


    def _record(self):
        state = self._snapshot()
        if abs(self.history[-1][0] - self.time) < 1e-9:
            self.history[-1] = state  # At an analysis time, keep posterior in history.
        else:
            self.history.append(state)


    def _integrate(self, until, record):
        ## --- Select integration scheme        
        if until < self.time - 1e-9:
            raise ValueError("Cannot integrate backwards")
        
        # --- Integrate Model until desired stopping time
        while self.time < until - 1e-9:
            if record:
                interval = self.dt_write
                next_output = (int((self.time + 1e-9) / interval) + 1) * interval
                target = min(until, next_output)
            else:
                target = until
            
            # --- Integration step
            self.step_K_nonlocal(min(self.dt, target - self.time))
            
            # -- Record data at given time-steps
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
        """ Broadcast profile to (ensemble, nz) """
        a = np.asarray(value, dtype=float)
        return np.broadcast_to(a, (self.n_members, self.nz))


    def update(
        self, u=None, v=None,
        ug=None, vg=None,
        du=None, dv=None
    ):
        """ Replace profiles/parameters or add wind increments """
        
        if u is not None:
            self.u[:] = self._profile(u)

        if v is not None:
            self.v[:] = self._profile(v)

        if du is not None:
            self.u += self._profile(du)

        if dv is not None:
            self.v += self._profile(dv)

        for name, value in (("ug", ug), ("vg", vg)):
            if value is not None:
                setattr(self, name, self._parameter(value))

        # Set top wind to geo-wind
        self._apply_top_boundary()
        self._record()

        return self


    def state_vector(self, variables=("u", "v", "ug", "vg")):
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
        sizes = [self.nz if var in ("u", "v") else 1 for var in variables]
        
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
            data_vars={
                "u":  (("ensemble", "z"),  self.u.copy()),
                "v":  (("ensemble", "z"),  self.v.copy()),
                "Km": (("ensemble", "zh"), self.Km.copy()),
                "u_g": ("ensemble",        self.ug.copy()),
                "v_g": ("ensemble",        self.vg.copy()),
                },
            coords={
                "ensemble": np.arange(1, self.n_members+1),
                "z": self.z, 
                "zh":self.zh, 
                "time": self.time},
        )


    def dataset(self):
        """
        Return saved profiles with shared 1D time coordinate 
            TODO: if dt will be member dependent, round times to dt_write
        """
        ds = xr.Dataset(
            data_vars={
                "u":   (("ensemble", "time", "z"),  np.stack([h[1] for h in self.history], axis=1)),
                "v":   (("ensemble", "time", "z"),  np.stack([h[2] for h in self.history], axis=1)),
                "u_g": (("ensemble", "time"),       np.stack([h[3] for h in self.history], axis=1)),
                "v_g": (("ensemble", "time"),       np.stack([h[4] for h in self.history], axis=1)),
                "Km":  (("ensemble", "time", "zh"), np.stack([h[5] for h in self.history], axis=1)),
                # "z0":  (("ensemble"), np.stack([h[6] for h in self.history], axis=1)),
                },
            
            coords={
                "ensemble": np.arange(1, self.n_members+1),
                "time": [h[0] for h in self.history], 
                "z": self.z,
                "zh": self.zh
                },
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


