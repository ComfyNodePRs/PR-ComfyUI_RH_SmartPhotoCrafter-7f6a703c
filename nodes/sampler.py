import torch
from PIL import Image

from .utils import MAX_SEED, images_to_tensor, make_progress_wrapper, normalize_seed, set_seed, tensor_to_pil


CATEGORY = "RunningHub/SmartPhotoCrafter"


class RunningHubSmartPhotoCrafterImageEdit:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "editor": ("RH_SMARTPHOTOCRAFTER_EDITOR", {"tooltip": "Editor object returned by RunningHub SmartPhotoCrafter ModelLoader."}),
                "image": ("IMAGE", {"tooltip": "Input photo to analyze and automatically enhance."}),
                "width": ("INT", {"default": 0, "min": 0, "max": 4096, "step": 16, "tooltip": "Output width. Set 0 with height 0 to preserve aspect ratio and resize by target_pixels."}),
                "height": ("INT", {"default": 0, "min": 0, "max": 4096, "step": 16, "tooltip": "Output height. Set 0 with width 0 to preserve aspect ratio and resize by target_pixels."}),
                "target_pixels": ("INT", {"default": 1048576, "min": 65536, "max": 4194304, "step": 65536, "tooltip": "Target total pixels used when width and height are both 0. Larger values use more VRAM and time."}),
                "num_inference_steps": ("INT", {"default": 20, "min": 1, "max": 100, "step": 1, "tooltip": "Diffusion sampling steps. Higher values are slower and may improve detail."}),
                "seed": ("INT", {"default": 42, "min": 0, "max": MAX_SEED, "tooltip": "Random seed for image generation. Values outside 0 to 2^32-1 are normalized before execution."}),
                "tiled": ("BOOLEAN", {"default": False, "tooltip": "Enable tiled VAE decoding to reduce peak memory usage at the cost of speed."}),
                "tile_size": ("INT", {"default": 128, "min": 64, "max": 1024, "step": 16, "tooltip": "Tile size for tiled VAE decoding. Larger tiles may improve consistency but use more memory."}),
                "tile_stride": ("INT", {"default": 64, "min": 16, "max": 512, "step": 16, "tooltip": "Tile stride for tiled VAE decoding. Smaller stride increases overlap and processing time."}),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "analysis_text")
    FUNCTION = "generate"
    CATEGORY = CATEGORY
    DESCRIPTION = "Runs SmartPhotoCrafter automatic photo analysis and image editing using a loaded editor object."

    def generate(
        self,
        editor,
        image,
        width,
        height,
        target_pixels,
        num_inference_steps,
        seed,
        tiled,
        tile_size,
        tile_stride,
    ):
        try:
            from ..infer import user_prompt
        except Exception as exc:
            raise ImportError(
                "SmartPhotoCrafter 需要安装 requirements.txt 中的 diffsynth、transformers、peft 等依赖。"
            ) from exc

        seed = normalize_seed(seed)
        editor.seed = seed
        editor._set_seed()
        set_seed(seed)

        input_image = tensor_to_pil(image)
        if int(width) <= 0 or int(height) <= 0:
            height, width = editor.calc_hw(
                input_image.width,
                input_image.height,
                target_pixels=int(target_pixels),
            )
        width = max(16, int(round(int(width) / 16.0) * 16))
        height = max(16, int(round(int(height) / 16.0) * 16))
        edit_image = [input_image.resize((width, height), Image.LANCZOS)]

        kwargs = {}
        progress_wrapper = make_progress_wrapper(num_inference_steps)
        if progress_wrapper is not None:
            kwargs["progress_bar_cmd"] = progress_wrapper

        with torch.inference_mode():
            output = editor.pipeline(
                prompt=user_prompt,
                negative_prompt="",
                cfg_scale=1.0,
                edit_image=edit_image,
                height=height,
                width=width,
                num_inference_steps=int(num_inference_steps),
                tiled=bool(tiled),
                tile_size=int(tile_size),
                tile_stride=int(tile_stride),
                **kwargs,
            )
        analysis = getattr(editor.pipeline, "_last_decoder_outputs", None) or ""
        return (images_to_tensor(output), analysis)
