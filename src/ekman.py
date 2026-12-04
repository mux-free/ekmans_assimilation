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

        # --- Handle parameters
        self.scheme = config.parameters["scheme"]
        self.fcor = config.parameters["fcor"]
        self.kappa = config.parameters["kappa"]
        self.z0 = config.parameters["z0"]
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

        # --- Checks
        if self.scheme not in ["local", "non_local"]:
            raise ValueError(
                "Scheme parameter in yaml not recongnised!\n"
                f"Must either be local or non_local, but {self.scheme} was provided")
    


    # @property
    # def dt(self):
    #     """ One stable step for every member, based on the largest K """
    #     return min(0.45 * self.dz**2 / self.K.max(), self.dt_max)
    @property
    def dt(self):
        if self.scheme == "local":
            return min(
                0.45 * self.dz**2 / self.K.max(),
                self.dt_max,
            )

        # Current surface drag and K-profile.
        M1 = np.hypot(self.u[:, 1], self.v[:, 1])
        CD = (self.kappa / np.log(self.z[1] / self.z0))**2
        ustar = np.sqrt(CD) * M1

        zh = 0.5 * (self.z[1:-1] + self.z[2:])
        Km = (
            self.kappa * ustar[:, None]
            * zh * (1 - zh / self.lz)**2
        )

        thickness = np.full(self.nz, self.dz, dtype=float)
        thickness[0] *= 1.5
        thickness[-1] *= 0.5

        # Sum of diffusion and surface-drag loss rates in each cell.
        rate = np.zeros((self.n_members, self.nz))
        rate[:, :-1] += Km / self.dz / thickness[:-1]
        rate[:, 1:] += Km / self.dz / thickness[1:]
        rate[:, 0] += CD * M1 / thickness[0]

        max_rate = rate.max()
        return (
            min(self.dt_max, 0.8 / max_rate)
            if max_rate > 0 else self.dt_max
        )

    def _boundaries(self):
        self.u[:, 0], self.v[:, 0] = 0.0, 0.0
        self.u[:, -1], self.v[:, -1] = self.ug, self.vg

    def step_K_nonlocal(self, dt: float):
        """ Time-step for u and v using non-local diffusion scheme"""
        ### --- Short-hands
        # Index 0 is unused; winds at indices 1,...,Lz are prognostic.
        u = self.u[..., 1:]
        v = self.v[..., 1:]
        n = u.shape[-1] # number of model-levels except surface wind-speed

        # --- Surface propertie
        # Neutral surface Drag
        M1 = np.hypot(u[...,0], v[...,0])
        CD = (self.kappa / np.log(self.z[1] / self.z0))**2
        ustar = np.sqrt(CD) * M1

        # --- Calculate analytical Km-profile --- Km = ustar * kappa * F(z/h)
        # define zh (between grid-points) --> Interior flux locations: 7.5, 12.5, ..., 497.5m
        zh = 0.5 * (self.z[1:-1] + self.z[2:])
        eta = zh / self.lz
        Km = self.kappa * ustar[:, None] * zh * (1 - eta)**2

        # --- Calculate momentum fluxes
        uw = np.zeros((u.shape[0], n + 1))
        vw = np.zeros_like(uw) 
        uw[..., 1:-1] = -Km * np.diff(u, axis=-1) / self.dz  # Km_{i+1/2} * (u_{i+1}-u_{i}) / dz
        vw[..., 1:-1] = -Km * np.diff(v, axis=-1) / self.dz   # Km_{i+1/2} * (v_{i+1}-v_{i}) / dz
        # Momentum fluxes at ground (z=0)
        uw[..., 0] = -CD * M1 * u[:, 0]
        vw[..., 0] = -CD * M1 * v[:, 0]
        # Momentum fluxes at top are 0!

        # Control-volume thicknesses for the retained wind heights.
        thickness = np.full(n, self.dz, dtype=float)
        thickness[0] = 1.5 * self.dz   # Ground to first interior flux
        thickness[-1] = 0.5 * self.dz  # Last interior flux to model top

        du =  self.fcor * (v - self.vg[:, None]) - np.diff(uw, axis=-1) / thickness
        dv = -self.fcor * (u - self.ug[:, None]) - np.diff(vw, axis=-1) / thickness
        
        # --- Update field (except z0)
        self.u[:, 1:] += dt * du
        self.v[:, 1:] += dt * dv
        self.time += dt
        
    def get_CD_Km(self):
        # Current surface drag and K-profile.
        M1 = np.hypot(self.u[:, 1], self.v[:, 1])
        CD = (self.kappa / np.log(self.z[1] / self.z0))**2
        ustar = np.sqrt(CD) * M1

        zh = 0.5 * (self.z[1:-1] + self.z[2:])
        Km = self.kappa * ustar[:, None] * zh * (1 - zh / self.lz)**2

        thickness = np.full(self.nz, self.dz, dtype=float)
        thickness[0] *= 1.5
        thickness[-1] *= 0.5



    def step_K_local(self, dt):
        """ Forward Euler; both tendencies use the old wind fields """
    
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
     
        ## --- Select integration scheme
        advance = (
            self.step_K_nonlocal
            if self.scheme == "non_local"
            else self.step_K_local
        )
        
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
        
            advance(min(self.dt, target - self.time))
            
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


