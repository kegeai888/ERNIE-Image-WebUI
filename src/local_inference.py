import gc
from datetime import datetime
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATHS = {
    "ERNIE-Image": MODELS_DIR / "ERNIE-Image",
    "ERNIE-Image-Turbo": MODELS_DIR / "ERNIE-Image-Turbo",
}

DEFAULT_MODEL_CONFIG = {
    "ERNIE-Image": {"num_inference_steps": 50, "guidance_scale": 4.0},
    "ERNIE-Image-Turbo": {"num_inference_steps": 8, "guidance_scale": 1.0},
}

OOM_MESSAGE_FRAGMENT = "cuda out of memory"


class ModelManager:
    def __init__(self):
        self._active_model_name: str | None = None
        self._pipeline = None

    def _clear_pipeline(self):
        if self._pipeline is not None:
            try:
                self._pipeline.to("cpu")
            except Exception:
                pass
            del self._pipeline
            self._pipeline = None
            self._active_model_name = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()

    def _configure_low_memory_pipeline(self, pipeline):
        if hasattr(pipeline, "enable_attention_slicing"):
            pipeline.enable_attention_slicing()
        if hasattr(pipeline, "enable_vae_slicing"):
            pipeline.enable_vae_slicing()
        if hasattr(pipeline, "enable_model_cpu_offload"):
            pipeline.enable_model_cpu_offload()
        elif hasattr(pipeline, "enable_sequential_cpu_offload"):
            pipeline.enable_sequential_cpu_offload()
        return pipeline

    def handle_inference_oom(self):
        self._clear_pipeline()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

    def load_model(self, model_name: str):
        if model_name not in MODEL_PATHS:
            raise ValueError(f"Unsupported model: {model_name}")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for local inference")
        model_path = MODEL_PATHS[model_name]
        if not model_path.exists():
            raise FileNotFoundError(f"Model directory not found: {model_path}")
        if self._active_model_name == model_name and self._pipeline is not None:
            return self._pipeline

        from diffusers import ErnieImagePipeline

        self._clear_pipeline()
        pipeline = ErnieImagePipeline.from_pretrained(
            str(model_path),
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
        )
        self._pipeline = self._configure_low_memory_pipeline(pipeline)
        self._active_model_name = model_name
        return self._pipeline


def build_output_path(index: int = 0, timestamp: str | None = None):
    timestamp = timestamp or datetime.now().strftime("%Y%m%d%H%M%S")
    suffix = "" if index == 0 else f"_{index:02d}"
    candidate = OUTPUTS_DIR / f"outputs_{timestamp}{suffix}.png"
    dedupe_index = index
    while candidate.exists():
        dedupe_index += 1
        suffix = f"_{dedupe_index:02d}"
        candidate = OUTPUTS_DIR / f"outputs_{timestamp}{suffix}.png"
    return candidate


def generate_images(
    manager: ModelManager,
    model_name: str,
    prompt: str,
    width: int,
    height: int,
    num_inference_steps: int,
    guidance_scale: float,
    use_pe: bool,
    seed: int | None,
):
    pipe = manager.load_model(model_name)
    generator = None
    if seed is not None:
        generator = torch.Generator(device="cuda").manual_seed(seed)

    try:
        result = pipe(
            prompt=prompt,
            width=width,
            height=height,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            use_pe=use_pe,
            generator=generator,
        )
    except RuntimeError as exc:
        if OOM_MESSAGE_FRAGMENT in str(exc).lower():
            manager.handle_inference_oom()
        raise

    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    saved_paths = []
    for index, image in enumerate(result.images):
        output_path = build_output_path(index=index, timestamp=timestamp)
        image.save(output_path)
        saved_paths.append(str(output_path))

    revised_prompt = getattr(result, "revised_prompts", None)
    return saved_paths, revised_prompt
