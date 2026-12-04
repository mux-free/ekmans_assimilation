from dataclasses import dataclass
from pathlib import Path
import yaml
import numpy as np

@dataclass
class EkmanConfig:
    timing: dict   
    domain: dict
    parameters: dict
    ensemble: dict
    data_assimilation: dict
    observations: dict

    def __post_init__(self):
        self.parameters["ug_sim"] = self.parameters["ug_truth"] + self.parameters["ug_error"]
        self.parameters["K_sim"]  = self.parameters["K_truth"]+ self.parameters["K_error"]


        if self.domain["dz"] is None:
            if self.domain["nz"] is None: 
                raise ValueError("Both dz and nz were set to None, specify at least one!")
            self.domain["dz"] = self.domain["lz"] / self.domain["nz"]
        else:
            ratio = self.domain["lz"] / self.domain["dz"]
            if not np.isclose(ratio, round(ratio)):
                raise ValueError("lz must be divisible by dz")
            self.domain["nz"] = int(round(ratio))

        # # OLD
        # self.state_dim = self.domain["nz"] + 1
        self.state_dim = self.domain["nz"]
    
    @classmethod
    def from_yaml(cls, path: str | Path):
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        return cls(**data)



# @dataclass
# class SimConfig:
#     total_run_time: int
#     ug_truth: float
#     K_truth: float
#     ug_error: float
#     K_error: float
#     ensemble_size: int

#     data_assimilation: dict
#     observations: dict

#     @classmethod
#     def from_yaml(cls, path: str | Path) -> "SimConfig":
#         with open(path, "r") as f:
#             data = yaml.safe_load(f)
#         return cls(**data)

