from PIL import Image

from diffsynth_engine import WanPipelineConfig
from diffsynth_engine.pipelines import WanVideoPipeline
from diffsynth_engine.utils.download import fetch_model
from diffsynth_engine.utils.video import save_video

import intel_extension_for_pytorch
import oneccl_bindings_for_pytorch

model_dir = "/llm/models/Wan2.2-TI2V-5B/"
model_files = [
    "diffusion_pytorch_model-00001-of-00003.safetensors",
    "diffusion_pytorch_model-00002-of-00003.safetensors",
    "diffusion_pytorch_model-00003-of-00003.safetensors",
]
model_path_list = [model_dir + file for file in model_files]

if __name__ == "__main__":
    config = WanPipelineConfig.basic_config(
        model_path=model_path_list,
        parallelism=2,
        offload_mode="cpu_offload",
    )
    # config.t5_path = "/llm/models/Wan2.2-TI2V-5B/models_t5_umt5-xxl-enc-bf16.pth"
    # config.vae_path = "/llm/models/Wan2.2-TI2V-5B/Wan2.2_VAE.pth"

    config.t5_path = "/llm/workspace/safetensors-converter/wan2.2-t5/models_t5_umt5-xxl-enc-bf16.safetensors"
    config.vae_path = "/llm/workspace/safetensors-converter/wan2.2-vae/Wan2.2_VAE.safetensors"


    pipe = WanVideoPipeline.from_pretrained(config)

    image = Image.open("input/wan_i2v_input.jpg").convert("RGB")
    video = pipe(
        prompt="Summer beach vacation style, a white cat wearing sunglasses sits on a surfboard. The fluffy-furred feline gazes directly at the camera with a relaxed expression. Blurred beach scenery forms the background featuring crystal-clear waters, distant green hills, and a blue sky dotted with white clouds. The cat assumes a naturally relaxed posture, as if savoring the sea breeze and warm sunlight. A close-up shot highlights the feline's intricate details and the refreshing atmosphere of the seaside.",
        negative_prompt="",
        input_image=image,
        num_frames=121,
        width=704,
        height=1280,
        seed=42,
    )
    save_video(video, "wan_ti2v.mp4", fps=pipe.config.fps)

    del pipe
