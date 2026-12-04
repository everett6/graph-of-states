"""Shared helper: the base causal LM under an optional PEFT wrapper."""
from peft import PeftModel


def inner_lm(model):
    return model.get_base_model() if isinstance(model, PeftModel) else model
