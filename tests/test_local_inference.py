from pathlib import Path
import sys
from unittest.mock import Mock, patch

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.local_inference import DEFAULT_MODEL_CONFIG, ModelManager, build_output_path, generate_images


def test_default_model_config_values():
    assert DEFAULT_MODEL_CONFIG["ERNIE-Image"]["num_inference_steps"] == 50
    assert DEFAULT_MODEL_CONFIG["ERNIE-Image"]["guidance_scale"] == 4.0
    assert DEFAULT_MODEL_CONFIG["ERNIE-Image-Turbo"]["num_inference_steps"] == 8
    assert DEFAULT_MODEL_CONFIG["ERNIE-Image-Turbo"]["guidance_scale"] == 1.0


def test_switch_model_clears_previous_pipeline():
    manager = ModelManager()
    manager._active_model_name = "ERNIE-Image"
    manager._pipeline = object()

    with patch("src.local_inference.gc.collect") as gc_collect, patch("src.local_inference.torch.cuda.is_available", return_value=True), patch("src.local_inference.torch.cuda.empty_cache") as empty_cache, patch("src.local_inference.torch.cuda.ipc_collect") as ipc_collect:
        manager._clear_pipeline()

    assert manager._pipeline is None
    gc_collect.assert_called_once()
    empty_cache.assert_called_once()
    ipc_collect.assert_called_once()


def test_load_model_uses_low_memory_path_without_direct_cuda_move(tmp_path):
    model_dir = tmp_path / "ERNIE-Image-Turbo"
    model_dir.mkdir()
    manager = ModelManager()
    pipeline = Mock()

    with patch.dict("src.local_inference.MODEL_PATHS", {"ERNIE-Image-Turbo": model_dir}, clear=False), patch("src.local_inference.torch.cuda.is_available", return_value=True), patch("diffusers.ErnieImagePipeline.from_pretrained", return_value=pipeline) as from_pretrained:
        loaded = manager.load_model("ERNIE-Image-Turbo")

    assert loaded is pipeline
    assert manager._pipeline is pipeline
    from_pretrained.assert_called_once_with(str(model_dir), torch_dtype=torch.float16, low_cpu_mem_usage=True)
    pipeline.to.assert_not_called()
    pipeline.enable_attention_slicing.assert_called_once_with()
    pipeline.enable_vae_slicing.assert_called_once_with()
    pipeline.enable_model_cpu_offload.assert_called_once_with()


def test_generate_images_clears_pipeline_after_cuda_oom():
    manager = ModelManager()
    pipe = Mock(side_effect=RuntimeError("CUDA out of memory"))
    manager.load_model = Mock(return_value=pipe)
    manager.handle_inference_oom = Mock()

    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        generate_images(
            manager=manager,
            model_name="ERNIE-Image-Turbo",
            prompt="test",
            width=512,
            height=512,
            num_inference_steps=8,
            guidance_scale=1.0,
            use_pe=False,
            seed=None,
        )

    manager.handle_inference_oom.assert_called_once_with()


def test_output_filename_prefix_and_suffix():
    path = build_output_path(index=0, timestamp="20260417010101")
    assert path.name.startswith("outputs_")
    assert path.suffix == ".png"


def test_invalid_model_name_raises_value_error():
    manager = ModelManager()
    with pytest.raises(ValueError):
        manager.load_model("unknown-model")
