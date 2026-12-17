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
        kwargs[k.strip()] = float(v) if "." in v else int(v)
    try:
        cls = PREDICTORS[name]
    except KeyError:
        raise ValueError(f"unknown predictor {name!r}; choose from {sorted(PREDICTORS)}") from None
    return cls(**kwargs)


# The predictor used when none is named. Plain one-layer lookahead (top-k of the next layer's
# router, no profile) had the best recall on 14 scripted multi-turn users: 0.794 without layer 0
# vs combined 0.720 on Qwen1.5-MoE NF4, and 0.889 vs 0.837 on Granite (2026-12-16).
DEFAULT_PREDICTOR = "lookahead:depth=1,min_prob=0,extra=0"

__all__ = ["DEFAULT_PREDICTOR", "ModelContext", "Predictor", "PromptInfo", "PREDICTORS", "make_predictor"]
