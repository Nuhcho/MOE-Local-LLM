from .base import ModelContext, NonePredictor, Predictor, PromptInfo
from .combined import CombinedPredictor
from .frequency import FrequencyPredictor
from .lookahead_gate import LookaheadGatePredictor
from .prompt_profile import PromptProfilePredictor
from .semantic import SemanticPredictor

PREDICTORS = {
    "none": NonePredictor,
    "frequency": FrequencyPredictor,
    "prompt_profile": PromptProfilePredictor,
    "lookahead": LookaheadGatePredictor,
    "combined": CombinedPredictor,
    "semantic": SemanticPredictor,
}


# Function: make_predictor
# Params:
#     spec (str): 'name' or 'name:key=value,...', e.g. 'lookahead:extra=0,min_prob=0.05'.
#         Values containing '.' are parsed as float, everything else as int.
# Returns:
#     Predictor: a new, unbound predictor instance.
# Description:
#     Looks the name up in PREDICTORS and passes the key=value pairs to its constructor.
#     Raises ValueError for an unknown name.
# Usage:
#     p = make_predictor("combined:depth=2")
#     load_offloaded_model(store, predictor="lookahead:depth=1")   # strings go through here
def make_predictor(spec: str) -> Predictor:
    name, _, params = spec.partition(":")
    kwargs = {}
    for item in filter(None, params.split(",")):
        k, _, v = item.partition("=")
        try:
            kwargs[k.strip()] = float(v) if "." in v else int(v)
        except ValueError:  # a word, e.g. semantic:signal=terms
            kwargs[k.strip()] = v.strip()
    try:
        cls = PREDICTORS[name]
    except KeyError:
        raise ValueError(f"unknown predictor {name!r}; choose from {sorted(PREDICTORS)}") from None
    return cls(**kwargs)


__all__ = ["ModelContext", "Predictor", "PromptInfo", "PREDICTORS", "make_predictor"]
