import numpy as np
import jax.numpy as jnp
from typing import Union, Optional, Sequence, Callable, Any

from .observation_operator import ObservationOperator






def gaspari_cohn_localization(
    positions_a: np.ndarray,
    positions_b: np.ndarray,
    r_influ: float | None,
    period: float | None = None,
) -> np.ndarray:
    """
    Construct Gaspari-Cohn localization matrix, where r_influ is the cutoff radius in grid cells.
    
    positions_a & positions_b: Arrays with position (state-)indexes of either state or observations
            If both are state (e.g. np.tile(np.arange(101)),2 ) then we produce rho_xx
            For state and obs (e.g. np.tile([50,100,150,200],2), we produce rho_xy
    
    r_influ: cutoff radius in grid cells
    period:  Is domain periodic?
    """

    positions_a = np.asarray(positions_a)
    positions_b = np.asarray(positions_b)

    dist = np.abs(positions_a[:, None] - positions_b[None, :])

    if r_influ is None:
        return np.ones_like(dist, dtype=float)

    if r_influ <= 0:
        raise ValueError("Localization radius must be positive.")

    if period is not None:
        dist = dist % period
        dist = np.minimum(dist, period - dist)

    z = np.minimum(2.0 * dist / r_influ, 2.0)
    z_safe = np.where(z > 0, z, 1.0)

    gc_near = (
        -0.25 * z**5
        + 0.5 * z**4
        + 5 / 8 * z**3
        - 5 / 3 * z**2
        + 1
    )

    gc_far = (
        1 / 12 * z**5
        - 0.5 * z**4
        + 5 / 8 * z**3
        + 5 / 3 * z**2
        - 5 * z
        + 4
        - 2 / (3 * z_safe)
    )

    rho = np.where(dist >= r_influ, 0.0, np.where(z <= 1.0, gc_near, gc_far))

    return np.clip(rho, 0.0, 1.0)




class EnsembleKalmanFilter:
    """Ensemble Kalman Filter."""

    def __init__(
        self,
        ensemble_size: int,
        R: np.ndarray,
        num_params: int = 2,
        num_states: int = 2,
        state_dim: int = 101, 
        obs_positions: np.ndarray | None = None,
        name: str = "enkf",
        inflation_factor: float = 1.0,
        localization_distance: Optional[int] = None,
        periodic: bool = False,
        random_seed: int = 14
    ) -> None:
        """
        Initialize the Ensemble Kalman Filter.
        Args:
        ensemble_size (int): Number of ensemble members.
        R (numpy.array): Observation error covariance matrix.
        num_params (int): Number of GLOBAL parameters (e.g. ug and K)
        num_states (int): Number of state-variables (e.g u and v)
        state_dim (int):  Number of dimension per state-variable (e.g. in column model with 101 heights, this is 101)
        obs_positions: Observation position given in grid-point indices
        inflation_factor (float): Inflation factor.
        obs_operator (Callable[[np.ndarray], np.ndarray]): Observation operator.
        localization_distance (int): Localization distance.
        periodic (bool): Are boundaries periodic? 
        """

        self.name = name
        self.ensemble_size = ensemble_size
        self.inflation_factor = inflation_factor
        self.random_seed = random_seed
        self.rng = np.random.default_rng(random_seed)

        self.num_params = num_params
        self.num_states = num_states
        self.state_dim = state_dim
        
        # degrees of freedom of state only and of state-parameter
        self.state_dofs = self.num_states * self.state_dim
        self.dofs = self.state_dofs + self.num_params
        
        self.R = R
        self.localization_distance = localization_distance
        self.periodic = periodic
        
        # Spatial positions
        self.state_positions = np.tile(np.arange(state_dim), num_states)
        self.obs_positions = obs_positions
        # self.obs_positions = np.tile(obs_positions, num_states)
        
        num_obs = self.R.shape[0]

        # Construct localization matrices
        if localization_distance is None:
            self.rho_xy = np.ones((self.state_dofs, num_obs))
            self.rho_yy = np.ones((num_obs, num_obs))
        
        else:

            if self.obs_positions is None:
                raise ValueError("obs_positions required for localization")
            if len(self.obs_positions) != num_obs:
                raise ValueError(f"obs_positions {self.obs_positions} must match observation dimension {num_obs}.")

            period = state_dim if periodic else None


            self.rho_xy = gaspari_cohn_localization(
                self.state_positions,
                self.obs_positions,
                localization_distance,
                period,
            )

            self.rho_yy = gaspari_cohn_localization(
                self.obs_positions,
                self.obs_positions,
                localization_distance,
                period,
            )

        # Augmented cross-covariance mask for diagnostics
        self.rho_theta_y = np.ones((self.num_params, num_obs))
        self.rho_aug = np.vstack([self.rho_theta_y, self.rho_xy])
        


    def analysis_step(
        self, 
        X: np.ndarray, 
        Y: np.ndarray, 
        y: np.ndarray, 
        ) -> np.ndarray:
        """
        X: (N, D) prior ensemble of estimated variables
        Y: (N, M) predicted observations
        y: (M,) observed values

        with D: EnsSize, N: StateDim, M: NrObs
        """
        N = self.ensemble_size
        
        X = X.reshape(N, self.dofs).T   # State-Matrix has state in rows and ensemble in columns(dofs, N)
        Y = Y.reshape(N, -1).T          # ... also here: Ensemble members are columns

        # Ensemble anomalies
        Xp = X - X.mean(axis=1, keepdims=True)
        Yp = Y - Y.mean(axis=1, keepdims=True)

        # Covariances
        self.Pxy = Xp @ Yp.T / (N - 1)
        self.Pyy = Yp @ Yp.T / (N - 1)
        # self.Pxx = Xp @ Xp.T / (N - 1)

        # Split spatial and parameter cross-covariances
        self.Pxy_param = self.Pxy[:self.num_params]
        self.Pxy_state = self.Pxy[self.num_params:]
    
        # Localized spatial covariances
        self.Pxy_state_loc = self.rho_xy * self.Pxy_state
        self.Pyy_loc = self.rho_yy * self.Pyy

        # Combined Kalman gain for -- Localized state -- Global parameter
        self.K_state = np.linalg.solve(self.Pyy_loc + self.R, self.Pxy_state_loc.T).T
        self.K_param = np.linalg.solve(self.Pyy + self.R, self.Pxy_param.T).T
        self.kalman_gain = np.vstack([self.K_param, self.K_state])

        # Perturbed observations
        noise = self.rng.multivariate_normal(np.zeros(len(y)), self.R, size=self.ensemble_size).T
        noise -= noise.mean(axis=1, keepdims=True)

        # Joint analysis
        self.innovation = y[:, None] + noise - Y

        # Analysis
        Xa = X + self.kalman_gain @ self.innovation

        # Return again, where ens members are given by columns
        return Xa.T
