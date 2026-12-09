import numpy as np
import matplotlib.pyplot as plt
from src.configs.config import EkmanConfig

class EnsembleCreator:
    def __init__(
        self,
        config: EkmanConfig,
        random_seed: int = 14,
        K_ens_distri: str = "uniform" # OR "lognormal"
    ):  

        self.c = config
        self.n_members = config.ensemble["ensemble_size"]
        
        self.params = config.parameters
        self.ug_sim = self.params["ug_truth"] + self.params["ug_error"]
        self.sigma_ug = config.ensemble["sigma_ug"]
        
        self.h_sim = self.params["h_truth"] + self.params["h_error"]
        self.sigma_h = config.ensemble["sigma_h"]
        
        self.z0_sim = self.params["z0_truth"] + self.params["z0_error"]
        self.z0_spread = config.ensemble["spread_z0"]
        
        self.rng = np.random.default_rng(random_seed)
    
        self.random_seed = random_seed

        
    def param_ensemble_ug_gauss(self):
        # -- Normal distribution around a mean
        self.ug_ens = self.rng.normal(self.ug_sim, self.sigma_ug, self.n_members)
        
    def param_ensemble_h_gauss(self):
        # -- Normal distribution around a mean
        self.h_ens = self.rng.normal(self.h_sim, self.sigma_h, self.n_members)


    def param_ensemble_z0_uniform(self):
        # -- Uniform distirbutioon with specified bounds
        z0_min = 1e-3
        z0_max = self.z0_sim + self.z0_spread
        self.z0_ens = self.rng.uniform(z0_min, z0_max, self.n_members)  
        
    def param_ensemble_z0_lognorm(self, mu_z0, sigma_lnz0):
        # -- Log-Normal distribution 
        self.z0_ens = mu_z0 * np.exp(sigma_lnz0 * self.rng.standard_normal(self.n_members))


    def plot_params_spread(self):
        ncols=1
        ylabel=""
        fig,ax=plt.subplots(figsize=(10,3))
        if hasattr(self, 'ug_ens') and "ug" in self.c.data_assimilation["state_vars"]:
            ax.scatter(np.arange(1, self.n_members+1, dtype=int), self.ug_ens, color="tab:blue", label="Ug")
            ncols+=1
            ax.axhline(y=self.params["ug_truth"], color="tab:blue", label="truth")
            ylabel+="Ug [m/s]   &   "
            if self.params["ug_truth"] != self.ug_sim:
                ncols+=1
                ax.axhline(y=self.ug_sim, color="tab:blue", linestyle="--", label="model")
            
        if hasattr(self, 'h_ens') and "h" in self.c.data_assimilation["state_vars"]:
            ncols+=1
            ax.scatter(np.arange(1,self.n_members+1, dtype=int), self.h_ens, color="tab:orange", label="h")
            ax.axhline(y=self.params["h_truth"], color="tab:orange")
            if self.params["h_truth"] != self.h_sim:
                ax.axhline(y=self.h_sim, color="tab:orange", linestyle="--")
            ylabel+="h [m]"

        ax.set_xlabel("Member")
        ax.set_ylabel(ylabel)
        ax.set_xticks([int(i) for i in range(1,self.n_members+1)])
        ax.grid()
        ax.legend(bbox_to_anchor=(0.5,1.1), frameon=True, ncols=ncols, loc="center")

    def __call__(self):
        param_ens_dict = {}

        if "ug" in self.c.ensemble["perturb_vars"]:
            self.param_ensemble_ug_gauss()
            param_ens_dict["ug_ens"] = self.ug_ens

        if "h" in self.c.ensemble["perturb_vars"]:
            self.param_ensemble_h_gauss()
            param_ens_dict["h_ens"] = self.h_ens

        if "z0" in self.c.ensemble["perturb_vars"]:
            self.param_ensemble_z0_uniform()
            param_ens_dict["z0_ens"] = self.z0_ens

        return param_ens_dict