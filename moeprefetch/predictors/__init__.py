from .base import ModelContext, NonePredictor, Predictor
from .combined import CombinedPredictor
from .frequency import FrequencyPredictor
from .lookahead_gate import LookaheadGatePredictor
from .prompt_profile import PromptProfilePredictor

PREDICTORS = {
    "none": NonePredictor,
    "frequency": FrequencyPredictor,
    "prompt_profile": PromptProfilePredictor,
    "lookahead": LookaheadGatePredictor,
    "combined": CombinedPredictor,
}


def make_predictor(spec: str) -> Predictor:
    """'name' or 'name:key=value,...', e.g. 'lookahead:extra=0,min_prob=0.05'."""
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


__all__ = ["ModelContext", "Predictor", "PREDICTORS", "make_predictor"]
