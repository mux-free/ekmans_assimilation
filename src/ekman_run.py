import numpy as np 
import xarray as xr

from typing import  Sequence, Union
from pathlib import Path
from dataclasses import dataclass

from src.ekman import EkmanEns, rmse
from src.create_ensemble import EnsembleCreator
from src.enkf import EnsembleKalmanFilter
from src.observation_operator import ObservationOperator, get_obs_matrix, get_height_indices
from src.configs.config import EkmanConfig


@dataclass
class AssimilationState:
    Xb: np.ndarray
    Xa: np.ndarray
    X_true: np.ndarray
    kalman_gain: np.ndarray
    enkf: EnsembleKalmanFilter

@dataclass
class ObservationState:
    H: np.ndarray
    obs_vars: Sequence
    obs_std: float
    ds_obs: xr.Dataset

@dataclass
class ParameterState:
    ug_true: np.ndarray
    ug_prior: np.ndarray
    ug_posterior: np.ndarray
    h_true: np.ndarray
    h_prior: np.ndarray
    h_posterior: np.ndarray
    z0_true: np.ndarray
    z0_prior: np.ndarray
    z0_posterior: np.ndarray

@dataclass
class ExpState:
    ds_true: xr.Dataset
    ds_ctrl: xr.Dataset
    ds_assim: xr.Dataset
    rmse_dict: dict
    assim_state: AssimilationState | Sequence[AssimilationState]
    obs_state: ObservationState | Sequence[ObservationState]
    parameter_state: ParameterState



class EkmanRun:
    def __init__(self, config: EkmanConfig):
        self.config = config
        
        self.random_seed = 20

        # --- short-hands
        self.obs_std = config.observations["obs_error"]
        self.obs_vars = config.observations["obs_vars"]
        self.num_obs_state = len(self.obs_vars)

        self.perturb_vars = config.ensemble["perturb_vars"]
        self.state_vars = config.data_assimilation["state_vars"]
        self.localization_distance = config.data_assimilation["localization_distance"]

        # --- Observation Hieghts
        self.obs_heights = self.config.observations["z_obs"]
        
        # --- Define model grid  (vertical column)
        self.lz = config.domain["lz"]
        self.nz = config.domain["nz"]
        self.dz = config.domain["dz"]
        self.zh = np.linspace(0, self.lz, self.nz + 1)
        self.z = 0.5 * (self.zh[:-1] + self.zh[1:])
        
        # ---
        self.n_members = config.ensemble["ensemble_size"]
        
        self.obs_indices = np.array([np.abs(self.z - h).argmin() for h in self.obs_heights])
        if len(np.unique(self.obs_indices)) != len(self.obs_indices):
            raise ValueError("Multiple observation heights map to the same grid index.")

        # --- Num states and Num Parametes
        self.num_states = 0
        self.state_order = []
        for state in ["u","v"]:
            if state in self.state_vars:
                self.num_states += 1
                self.state_order.append(state)

        self.num_params = 0
        self.param_order = []
        for param in ["ug","z0","h"]:
            if param in self.state_vars:
                self.num_params += 1
                self.param_order.append(param)

        # --- Perform checks to 
        self._checks()


    def __repr__(self):
        pass
    def __str__(self):
            pass


    def _checks(self):
        """ Run Checks that verify everything is passed in necessary format """
        if "ug" in self.state_vars and self.state_vars.index("ug") != 0:
            raise ValueError("'ug' must be the first element.")
        # if "K" in self.state_vars and self.state_vars.index("K") != 1:
        #     raise ValueError("'K' must be the second element.")

    def _checks(self):
        """Require parameters first, followed by ordered wind blocks."""
        canonical = ["ug", "z0", "h", "u", "v"]
        variables = list(self.state_vars)

        if not variables or len(variables) != len(set(variables)):
            raise ValueError("state_vars must be nonempty and contain no duplicates")

        unknown = set(variables) - set(canonical)
        if unknown:
            raise ValueError(f"Unsupported state_vars: {sorted(unknown)}")

        expected = [name for name in canonical if name in variables]
        if variables != expected:
            raise ValueError(f"state_vars must follow this order: {expected}")


    def perturb_params(self):
        enscr = EnsembleCreator(self.config, random_seed=self.random_seed)
        ens_dict = enscr()
        
        n_ens = self.config.ensemble["ensemble_size"]
        
        ug_sim = self.config.parameters["ug_truth"] + self.config.parameters["ug_error"]
        self.ug_ens = ens_dict["ug_ens"] if "ug" in self.perturb_vars else np.ones(n_ens) * ug_sim

        h_sim = self.config.parameters["h_truth"] + self.config.parameters["h_error"]
        self.h_ens = ens_dict["h_ens"] if "h" in self.perturb_vars else np.ones(n_ens) * h_sim

        z0_sim = self.config.parameters["z0_truth"] + self.config.parameters["z0_error"]
        self.z0_ens =  ens_dict["z0_ens"] if "z0" in self.perturb_vars else np.ones(n_ens) * z0_sim


    def setup_simulation(self, ug, vg=0, h=1000, z0=0.1, n_members=1):
        """ 
        SetUp a simulation. If ug, vg are single values, one single run is setup. 
        If either ug or vg is a array of numbers, an ensemble of runs is setup
        """
        sim = EkmanEns(ug=ug, vg=vg, h=h, z0=z0, n_members=n_members, config=self.config, random_seed=self.random_seed)
        return sim

    def spin_up(self, sim: EkmanEns):
        """ Run the spin-up as specified in config file """
        sim.spin_up()

    def copy_state(self, sim: EkmanEns):
        return sim.copy()

    def integrate(self, sim: EkmanEns, t_stop: int, return_dataset: bool = True):
        """ Integrate the model state from its current time until t_stop in seconds """
        ds = sim.run(until=t_stop)
        if return_dataset:
            return ds


    def get_synthetic_obs(
        self, 
        sim_truth, 
        ) -> ObservationState:
                
        # --- Get Observation matrix 
        obs_operator =  ObservationOperator(
            obs_states=np.array([0, 1]),  # u and v
            obs_indices=self.obs_indices,
            state_dim=self.config.state_dim,
            num_states=self.num_obs_state,
            obs_std=self.obs_std,
            random_seed=self.random_seed
        )
        H = obs_operator.obs_matrix
        y_true = (sim_truth.state_vector(("u", "v")) @ H.T)[0]
        y_obs = obs_operator.synthetic_obs(y_true, self.obs_std)
        
        # Unstack observations into an xarray Dataset
        values = np.asarray(y_obs).reshape(len(self.obs_vars), len(self.obs_indices))

        ds_obs = xr.Dataset(
            {var: ("zi", values[i]) for i, var in enumerate(self.obs_vars)},
            coords={
                "zi": self.obs_indices,
                "z": ("zi", self.z[self.obs_indices]),
                "time": self.config.data_assimilation["t0_assim"]
            },
        )
        ds_obs["z"].attrs["units"] = "m"
        ds_obs["zi"].attrs["units"] = "column_index"
        ds_obs["time"].attrs["units"] = "seconds after t_0"

        return ObservationState(
            H=H,
            obs_vars=self.obs_vars,
            obs_std=self.obs_std,
            ds_obs=ds_obs,
        )


    # def postprocess_K(self, Xa, Xb):
    #     # --- 5) Post-process K, s.t. it is NOT negative
    #     if "K" in self.state_vars:
    #         if self.state_vars[1] == "K":
    #             # If K is negative, reject!
    #             Xa[:,1] = np.where(Xa[:,1]>=0, Xa[:,1], Xb[:,1])
    #         else:
    #             raise ValueError("If K is in state-vector, it should be second column in state vector")
    #     return Xa


    def assimilate(
        self, 
        sim_prior: EkmanEns, 
        sim_truth: EkmanEns,
        observation_state: ObservationState, 
        ) -> AssimilationState:
        
        # --- 1) Retireve syntehtic obs as stacked array
        y_obs = np.concatenate([observation_state.ds_obs[var].values for var in self.obs_vars])

        # --- 2) Define StateVector & Predicted Obs
        H = observation_state.H
        Xb = sim_prior.state_vector(self.state_vars)
        Yb = sim_prior.state_vector(self.obs_vars) @ H.T

        # --- 3) Define ObsError CovMatrix and obs-postions for all obs-variables (assume that we have same obs for u and v)
        R = self.obs_std**2 * np.eye(len(y_obs))
        obs_positions = np.tile(self.obs_indices, self.num_obs_state)


        # --- 4) Perform analysis
        enkf = EnsembleKalmanFilter(
            ensemble_size = Xb.shape[0],
            R=R,
            state_dim=self.config.state_dim,
            num_states=self.num_states,
            num_params=self.num_params,
            localization_distance=self.localization_distance,
            obs_positions=obs_positions,
            random_seed=self.random_seed,
            )
        
        Xa = enkf.analysis_step(Xb, Yb, y_obs)
        # Xa = self.postprocess_K(Xa, Xb)

        # --- 5) Update Ensemble State of Ekman Model ensemble
        # Capture the actual prior parameters, including already-snapped heights.
        prior_params = {
            name: getattr(sim_prior, name).copy()
            for name in ("ug", "z0", "h")
        }

        # Apply the analysis: this snaps h and reapplies boundary conditions.
        sim_prior.set_state_vector(Xa, self.state_vars)
        
        
        # Diagnostics must describe the state actually used by the model.
        Xa = sim_prior.state_vector(self.state_vars)
        # --- 6) Update parameter state
        posterior_params = {
            name: (
                getattr(sim_prior, name).copy()
                if name in self.state_vars else None
            )
            for name in ("ug", "z0", "h")
        }

        
        self.parameter_state = ParameterState(
            ug_true=sim_truth.state_vector("ug"),
            ug_prior=prior_params["ug"],
            ug_posterior=posterior_params["ug"],

            z0_true=float(sim_truth.z0[0]),
            z0_prior=prior_params["z0"],
            z0_posterior=posterior_params["z0"],

            h_true=float(sim_truth.h[0]),
            h_prior=prior_params["h"],
            h_posterior=posterior_params["h"],
        )

        return AssimilationState(
            Xb=Xb,
            Xa=Xa,
            kalman_gain=enkf.kalman_gain,
            X_true=sim_truth.state_vector(self.state_vars),
            enkf=enkf
        )


    def create_exp_title(self, assim_state: AssimilationState):
        exp_title = []
        for i, name in enumerate(self.state_vars):
            if name in ["ug"]:
                tit = (
                    f"{name:<3}:  "
                    f"true = {assim_state.X_true[:,i].mean():4.1f}  |  "
                    f"prior = {assim_state.Xb[:, i].mean():5.2f}  |  "
                    f"post = {assim_state.Xa[:, i].mean():5.2f}"
                    )
                exp_title.append(tit)
        exp_title = "\n".join(exp_title)
        return exp_title

    
    def compute_rmse(da_sim: xr.DataArray, da_true: xr.DataArray, dim: str|list[str]):
        return rmse(da_sim, da_true, dim)


    def __call__(self):
        """ Run Experiment with single assimilation step """

        # ======================================================
        # --- 1) Ensemble Generation Create perturbed parameters (NOTE: only if they are in state-vectr)
        # ======================================================
        self.perturb_params()

        # ======================================================
        # --- 2) SpinUp Truth and Ensemble
        # ======================================================
        sim_truth = self.setup_simulation(
            ug=self.config.parameters["ug_truth"], 
            h=self.config.parameters["h_truth"],
            z0=self.config.parameters["z0_truth"],
            n_members=1
            )
        sim_ens = self.setup_simulation(
            ug=self.ug_ens,
            h=self.h_ens,
            z0=self.z0_ens,
            n_members=self.n_members
            )
        self.spin_up(sim_truth)
        self.spin_up(sim_ens)
        sim_ctrl = self.copy_state(sim_ens)


        # ======================================================
        # --- 3) Data Assimilation
        # ======================================================
        if self.config.data_assimilation["active"]:
            # --- 3.1) Loop over all DA increments
            n_assim = self.config.data_assimilation["n_assim"]
            t0_assim = self.config.data_assimilation["t0_assim"]
            dt_assim = self.config.data_assimilation["dt_assim"]
            
            for da_step in range(n_assim):
                t_assim = t0_assim + da_step*dt_assim
                print("\nt_assim: ", t_assim)
                self.integrate(sim_truth, t_stop=t_assim, return_dataset=False)
                self.integrate(sim_ens,   t_stop=t_assim, return_dataset=False)
                obs_state   = self.get_synthetic_obs(sim_truth)
                assim_state = self.assimilate(sim_prior=sim_ens, observation_state=obs_state, sim_truth=sim_truth)
        else:
            obs_state  = None
            assim_state= None


        # --- 4) Integrate until end
        tstop = self.config.timing["total_run_time"]
        ds_true = self.integrate(sim_truth, t_stop=tstop)
        ds_da   = self.integrate(sim_ens,   t_stop=tstop)
        ds_ctrl = self.integrate(sim_ctrl,  t_stop=tstop)

        # --------------------------------------
        rmse_dict = {
            "Control": rmse(ds_ctrl, ds_true, dim=["z","ensemble"], z_bounds=[None, self.config.parameters["h_truth"]])["u"],
            "Members": rmse(ds_da, ds_true, dim="z", z_bounds=[None, self.config.parameters["h_truth"]])["u"],
            "EnsMean": rmse(ds_da, ds_true, dim=["z","ensemble"], z_bounds=[None, self.config.parameters["h_truth"]])["u"]
            }

        return ExpState(
            ds_true=ds_true,
            ds_ctrl=ds_ctrl,
            ds_assim=ds_da,
            rmse_dict=rmse_dict,
            assim_state=assim_state,
            obs_state=obs_state,
            parameter_state=self.parameter_state,
        )
