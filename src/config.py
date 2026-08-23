import os
from pathlib import Path

# Global seed for model fitting (LightGBM, etc.) so training scripts are reproducible.
RANDOM_STATE = 42

_env = os.environ.get("DATA_DIR")
if _env:
    DATA_DIR = Path(_env)
else:
    _here = Path(__file__).parent
    for _candidate in [_here, _here.parent, _here.parent.parent, _here.parent.parent.parent]:
        # checks upwards for the data directory
        if (_candidate / "data" / "UNSW_NB15_training-set.csv").exists():
            DATA_DIR = _candidate / "data"
            break
    else:
        DATA_DIR = _here / "data"
