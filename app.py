import os

from src.local_inference import DEFAULT_MODEL_CONFIG, OOM_MESSAGE_FRAGMENT, ModelManager, generate_images

import gradio as gr

manager = ModelManager()


def get_default_values_for_model(model_name: str):
    return DEFAULT_MODEL_CONFIG[model_name]


def generate_handler(model_name, prompt, width, height, num_inference_steps, guidance_scale, use_pe, seed):
    if not prompt.strip():
        raise gr.Error("prompt 不能为空")

    try:
        saved_paths, revised_prompt = generate_images(
            manager=manager,
            model_name=model_name,
            prompt=prompt,
            width=int(width),
            height=int(height),
            num_inference_steps=int(num_inference_steps),
            guidance_scale=float(guidance_scale),
            use_pe=bool(use_pe),
            seed=None if seed in (None, "") else int(seed),
        )
    except FileNotFoundError as exc:
        raise gr.Error(f"模型未下载：{exc}") from exc
    except RuntimeError as exc:
        if OOM_MESSAGE_FRAGMENT in str(exc).lower():
            raise gr.Error("显存不够。先用 ERNIE-Image-Turbo、512x512、关闭 Use Prompt Enhancer 再试。") from exc
        raise gr.Error(f"推理失败：{exc}") from exc

    return saved_paths, revised_prompt or ""


def on_model_change(model_name):
    defaults = get_default_values_for_model(model_name)
    return (
        gr.update(value=defaults["num_inference_steps"]),
        gr.update(value=defaults["guidance_scale"]),
    )


with gr.Blocks(title="ERNIE-Image Local WebUI") as demo:
    gr.Markdown("# ERNIE-Image Local WebUI")
    with gr.Row():
        with gr.Column():
            model_name = gr.Dropdown(
                choices=["ERNIE-Image", "ERNIE-Image-Turbo"],
                value="ERNIE-Image-Turbo",
                label="Model",
            )
            prompt = gr.Textbox(label="Prompt", lines=5)
            width = gr.Dropdown(choices=[512, 768, 1024], value=512, label="Width")
            height = gr.Dropdown(choices=[512, 768, 1024], value=512, label="Height")
            num_inference_steps = gr.Slider(1, 60, value=8, step=1, label="Steps")
            guidance_scale = gr.Slider(0.0, 10.0, value=1.0, step=0.1, label="CFG")
            use_pe = gr.Checkbox(value=False, label="Use Prompt Enhancer")
            seed = gr.Number(value=None, precision=0, label="Seed (optional)")
            run_button = gr.Button("Generate")
        with gr.Column():
            gallery = gr.Gallery(label="Outputs")
            revised_prompt = gr.Textbox(label="Revised Prompt", lines=8)

    model_name.change(on_model_change, inputs=[model_name], outputs=[num_inference_steps, guidance_scale])
    run_button.click(
        generate_handler,
        inputs=[model_name, prompt, width, height, num_inference_steps, guidance_scale, use_pe, seed],
        outputs=[gallery, revised_prompt],
    )


if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("GRADIO_SERVER_PORT") or 7860),
    )
