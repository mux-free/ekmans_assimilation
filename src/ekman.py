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
        ug:  float | Sequence[float], 
        vg:  float | Sequence[float], 
        h: float | Sequence[float],
        z0:  float | Sequence[float],
        n_members: int, 
        config: EkmanConfig, 
        random_seed: int,
        ):
        
        self.config = config
        self.random_seed = random_seed
    
        # --- Handle vertical coordinate-system
        self.lz = config.domain["lz"]
        self.nz = config.domain["nz"]
        self.dz = config.domain["dz"]
        self.zh = np.linspace(0, self.lz, self.nz + 1)
        self.z = 0.5 * (self.zh[:-1] + self.zh[1:])

        # --- Handle timing
        self.t_spinup = config.timing["spinup_seconds"]
        self.dt_max = config.timing["dt_max"]
        self.t_tot = config.timing["total_run_time"]
        self.dt_write = config.timing["output_interval"]
        self.time = 0.0

    
        # --- Handle forcings (for now ug and vg)
        # Make parameters 1d, s.t. we can they can be assinged to each ensemble member
        self.ug, self.vg, self.h, self.z0 = [
            a.copy() for a in np.broadcast_arrays(
                *[np.array(x, dtype=float, ndmin=1) for x in (ug, vg, h, z0)]
            )
        ]

        # Min Value for x0 after assim updates
        self.z0_min = 1e-10
        
        self.n_members = n_members #config.ensemble["ensemble_size"]
        self.is_ensemble = self.n_members > 1

        # --- Innit BL-hieghts and Set BL-mask
        self.h = self._snap_h(self.h)
        self._set_bl_mask()

        # --- Handle parameters
        self.fcor = config.parameters["fcor"]
        self.kappa = config.parameters["kappa"]

        
        # --- Initialise Model 
        # Linear initial wind profile, capped at BL height
        factor = np.minimum(self.z[None, :] / self.h[:, None], 1.0)
        self.u = self.ug[:, None] * factor
        self.v = self.vg[:, None] * factor
        self._apply_top_boundary()
        self.history = [self._snapshot()]
        
        
        # --- CHEKCS
        self._checks()



    def _set_bl_mask(self):
        self.bl_mask = self.z[None, :] < self.h[:, None]
        # self.bl_mask[:, -1] = False # Ensures that top level is always nudged to geo-wind

    def _checks(self):
        if not np.all(np.isfinite(self.h)):
            raise ValueError("BL heights must be finite")
        if np.any((self.h <= self.z[0]) | (self.h > self.lz)):
            raise ValueError("BL heights must satisfy z[0] < h <= lz")
        if not ((0 < self.z0) & (self.z0 < self.z[0])).all():
            raise ValueError("Invalid surface roughness length")


    def clip_update_z0(self, z0_post):
        return np.clip(z0_post, self.z0_min, None)

    def constrain_update_h(self, h_post):
        return np.clip(h_post, 0, self.lz)

    def _snap_h(self, h):
        """Snap to the nearest wind level; ties select the lower level."""
        h = np.asarray(h, dtype=float)

        if self.nz < 2:
            raise ValueError("At least two wind levels are required")
        if not np.all(np.isfinite(h)):
            raise ValueError("BL heights must be finite")
        if np.any((h <= self.z[0]) | (h > self.lz)):
            raise ValueError("BL heights must satisfy z[0] < h <= lz")

        # Exclude the first level: at least one level must remain prognostic.
        levels = self.z[1:]
        indices = np.abs(h[:, None] - levels[None, :]).argmin(axis=1)
        return levels[indices].copy()


    def _compute_Km(self):
        """ Compute eddy viscotiy profile from ground up to BL-HEIGHT! (Not top of domain, which might be higher) """
        M1 = np.hypot(self.u[:, 0], self.v[:, 0])
        
        ustar = self.kappa * M1 / np.log(self.z[0] / self.z0)
        zh = self.zh[None, :]
        h = self.h[:, None]
        Km = self.kappa * ustar[:, None] * zh * (np.maximum(1 - zh / h, 0))**2
        return Km

    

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
                
        # Last wind level is prescribed, not prognostic
        # max_rate = rate[:, :-1].max()
        max_rate = np.max(rate, where=self.bl_mask, initial=0.0)
        return min(self.dt_max, 0.8 / max_rate) if max_rate > 0 else self.dt_max
        
        

    def _apply_top_boundary(self):
        """Prescribe geostrophic wind at and above each BL height."""
        np.copyto(self.u, self.ug[:, None], where=~self.bl_mask)
        np.copyto(self.v, self.vg[:, None], where=~self.bl_mask)


    def step_K_nonlocal(self, dt: float):
        """ Time-step for u and v using non-local diffusion scheme"""

        # --- Ensure top boundaries (geo-wind)        
        self._apply_top_boundary()
        
        # --- Surface properties: wind-speed and surface drag
        M1 = np.hypot(self.u[:, 0], self.v[:, 0])
        CD = (self.kappa / np.log(self.z[0] / self.z0))**2  # Neutral surface drag
        ustar = np.sqrt(CD) * M1
        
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
        # phi = np.mod(np.arctan2(-self.u[:, 0], -self.v[:, 0]), 2 * np.pi)
        # uw[:, 0] = ustar_squared * np.sin(phi)
        uw[:, 0] = -CD * M1 * self.u[:, 0]     #  ustar**2 * cos(phi)
        vw[:, 0] = -CD * M1 * self.v[:, 0]
        
        # Both tendencies use the old winds
        du =  self.fcor * (self.v - self.vg[:, None]) - np.diff(uw, axis=-1) / self.dz
        dv = -self.fcor * (self.u - self.ug[:, None]) - np.diff(vw, axis=-1) / self.dz
    
        self.u[self.bl_mask] += dt * du[self.bl_mask]
        self.v[self.bl_mask] += dt * dv[self.bl_mask]

        self.time += dt
            

    def _snapshot(self):
        return (
            self.time,
            self.u.copy(),
            self.v.copy(),
            self.ug.copy(),
            self.vg.copy(),
            self._compute_Km(),
            self.z0.copy(),
            self.h.copy(),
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
        self, 
        u=None, v=None,
        ug=None, vg=None,
        z0=None, h=None,
        du=None, dv=None
    ):
        """ Replace profiles/parameters or add wind increments """

        # Validate and snap heights before changing any model state.
        new_h = self.h if h is None else self._snap_h(self._parameter(h))
        
    
    
        if u is not None:
            self.u[:] = self._profile(u)

        if v is not None:
            self.v[:] = self._profile(v)

        if du is not None:
            self.u += self._profile(du)

        if dv is not None:
            self.v += self._profile(dv)

        for name, value in (("ug", ug), ("vg", vg), ("z0", z0)):
            if value is not None:
                setattr(self, name, self._parameter(value))
        
        if h is not None:
            self.h = new_h
            self._set_bl_mask()
        
        # Enforce the updated forcing at and above the updated BL boundary.
        self._apply_top_boundary()
        self._record()

        return self


    def state_vector(self, variables=("u", "v", "ug", "vg")):
        """ (N, D) matrix for the EnKF; u and v exclude fixed boundary levels """
        if isinstance(variables, str):
            variables = (variables,)
        parts = [getattr(self, var) if var in ("u", "v")
                 else getattr(self, var)[:, None] for var in variables]
        return np.concatenate(parts, axis=1).copy()



    def set_state_vector(self, X, variables=("u", "v", "ug", "vg")):
        """ Update state / parameters with EnKF-posterior shaped (N, D)"""
        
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
        # --- Update state / parameters!
        self.update(**values)


    def copy(self):
        """ Independent copy for branching forecasts """
        return deepcopy(self)


    def current(self):
        """ Return xr.Dataset of current state (wihtout history) """
        return xr.Dataset(
            data_vars={
                "u":  (("ensemble", "z"),  self.u.copy(),  {"units": "m/s"}),
                "v":  (("ensemble", "z"),  self.v.copy(),  {"units": "m/s"}),
                "Km": (("ensemble", "zh"), self._compute_Km().copy(),  {"units": "m^2/s"}),
                "u_g": ("ensemble",        self.ug.copy(),  {"units": "m/s"}),
                "v_g": ("ensemble",        self.vg.copy(),  {"units": "m/s"}),
                "z0": ("ensemble",         self.z0.copy(),   {"units": "m"}),
                "h": ("ensemble",          self.h.copy(),    {"units": "m"}),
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
                "u":   (("ensemble", "time", "z"),  np.stack([hist[1] for hist in self.history], axis=1), {"units": "m/s"}),
                "v":   (("ensemble", "time", "z"),  np.stack([hist[2] for hist in self.history], axis=1), {"units": "m/s"}),
                "u_g": (("ensemble", "time"),       np.stack([hist[3] for hist in self.history], axis=1), {"units": "m/s"}),
                "v_g": (("ensemble", "time"),       np.stack([hist[4] for hist in self.history], axis=1), {"units": "m/s"}),
                "Km":  (("ensemble", "time", "zh"), np.stack([hist[5] for hist in self.history], axis=1), {"units": "m^2/s"}),
                "z0":  (("ensemble", "time"),       np.stack([hist[6] for hist in self.history], axis=1), {"units": "m"}),
                "h":   (("ensemble", "time"),       np.stack([hist[7] for hist in self.history], axis=1), {"units": "m"},),
                },
            
            coords={
                "ensemble": np.arange(1, self.n_members+1),
                "time": [hist[0] for hist in self.history], 
                "z": self.z,
                "zh": self.zh
                },
            )

        if ds.ensemble.size == 1:
            return ds.squeeze("ensemble", drop=True)
        return ds



def _error(forecast, reference, z_bounds=[None,None]):
    """Require identical coordinates rather than silently aligning by intersection """
    forecast, reference = xr.align(
        forecast.sel(z=slice(z_bounds[0], z_bounds[1])), 
        reference.sel(z=slice(z_bounds[0], z_bounds[1])), 
        join="exact"
        )
    return forecast - reference


def rmse(forecast, reference, dim=None, z_bounds=[None,None]):
    return np.sqrt((_error(forecast, reference, z_bounds=[None,None])**2).mean(dim=dim))


def bias(forecast, reference, dim=None):
    return _error(forecast, reference).mean(dim=dim)


def mae(forecast, reference, dim=None):
    return abs(_error(forecast, reference)).mean(dim=dim)

def vector_rmse(forecast, reference, dim=None):
    return np.sqrt((_error(forecast.u, reference.u)**2 +
                    _error(forecast.v, reference.v)**2).mean(dim=dim))


