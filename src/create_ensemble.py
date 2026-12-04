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
        self.K_sim  = self.params["K_truth"] + self.params["K_error"]
        self.sigma_ug = config.ensemble["sigma_ug"]
        self.rng = np.random.default_rng(random_seed)
        
        self.K_ens_distri = K_ens_distri
        if K_ens_distri == "uniform":
            sigma_K = config.ensemble["spread_K"]
            self.low_K  = max(0.01, self.K_sim - sigma_K) 
            self.high_K = self.K_sim + sigma_K
        else:
            raise ValueError(f"Not implemented parameter ensemble of K with distribution: {K_ens_distri}")
        self.random_seed = random_seed

        
    def param_ensemble_ug_gauss(self):
        # -- Normal distribution around a mean
        self.ug_ens = self.rng.normal(self.ug_sim, self.sigma_ug, self.n_members)
        
    def param_ensemble_K_uniform(self):
        # -- Uniform distirbutioon with specified bounds
        self.K_ens = self.rng.uniform(self.low_K, self.high_K, self.n_members)  
        
    def param_ensemble_K_lognorm(self, mu_K, sigma_lnK):
        # -- Log-Normal distribution 
        self.K_ens = mu_K * np.exp(sigma_lnK * self.rng.standard_normal(self.n_members))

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
            
        if hasattr(self, 'K_ens') and "K" in self.c.data_assimilation["state_vars"]:
            ncols+=1
            ax.scatter(np.arange(1,self.n_members+1, dtype=int), self.K_ens, color="tab:orange", label="K")
            ax.axhline(y=self.params["K_truth"], color="tab:orange")
            if self.params["K_truth"] != self.K_sim:
                ax.axhline(y=self.K_sim, color="tab:orange", linestyle="--")
            ylabel+="K [m^2/s]"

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

        if "K" in self.c.ensemble["perturb_vars"]:
            if self.K_ens_distri == "uniform":
                self.param_ensemble_K_uniform()
                param_ens_dict["K_ens"] = self.K_ens

        return param_ens_dict