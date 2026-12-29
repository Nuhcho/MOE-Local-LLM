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


# Make a predictor from a spec such as "lookahead:depth=2,extra=1"
def make_predictor(spec: str) -> Predictor:
    name, _, params = spec.partition(":")
    kwargs = {}
    for item in filter(None, params.split(",")):
        param, _, value = item.partition("=")
        kwargs[param.strip()] = float(value) if "." in value else int(value)
    try:
        predictor_class = PREDICTORS[name]
    except KeyError:
        raise ValueError(f"unknown predictor {name!r}; choose from {sorted(PREDICTORS)}") from None
    return predictor_class(**kwargs)


# Used when no predictor is named: lookahead by one layer had the best recall of all
DEFAULT_PREDICTOR = "lookahead:depth=1,min_prob=0,extra=0"

__all__ = ["DEFAULT_PREDICTOR", "ModelContext", "Predictor", "PromptInfo", "PREDICTORS", "make_predictor"]
