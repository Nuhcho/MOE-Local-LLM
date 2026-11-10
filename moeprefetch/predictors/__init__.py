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


def make_predictor(name: str) -> Predictor:
    try:
        return PREDICTORS[name]()
    except KeyError:
        raise ValueError(f"unknown predictor {name!r}; choose from {sorted(PREDICTORS)}") from None


__all__ = ["ModelContext", "Predictor", "PREDICTORS", "make_predictor"]
