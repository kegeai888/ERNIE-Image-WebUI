from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import get_default_values_for_model


def test_turbo_defaults():
    defaults = get_default_values_for_model("ERNIE-Image-Turbo")
    assert defaults["num_inference_steps"] == 8
    assert defaults["guidance_scale"] == 1.0


def test_standard_defaults():
    defaults = get_default_values_for_model("ERNIE-Image")
    assert defaults["num_inference_steps"] == 50
    assert defaults["guidance_scale"] == 4.0
