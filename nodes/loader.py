import torch

from .utils import clear_memory, resolve_device, smartphotocrafter_paths, torch_dtype
from .utils import DEFAULT_DIT, DEFAULT_DIT_LORA, DEFAULT_VAE, DEFAULT_VLM, DEFAULT_VLM_LORA


CATEGORY = "RunningHub/SmartPhotoCrafter"

_CACHED_EDITOR = None
_CACHED_KEY = None


def _qwen_low_vram_config(dtype, device):
    if device != "cuda":
        return {}

    preparing_dtype = getattr(torch, "float8_e4m3fn", torch.float16)
    return {
        "offload_dtype": "disk",
        "offload_device": "disk",
        "onload_dtype": preparing_dtype,
        "onload_device": "cpu",
        "preparing_dtype": preparing_dtype,
        "preparing_device": "cuda",
        "computation_dtype": torch_dtype(dtype),
        "computation_device": "cuda",
    }


def _resolve_vram_limit(vram_limit_gb, device):
    value = float(vram_limit_gb or 0)
    if value > 0:
        return value
    if device == "cuda" and torch.cuda.is_available():
        total_gb = torch.cuda.mem_get_info("cuda")[1] / (1024 ** 3)
        return max(total_gb - 0.5, 1.0)
    return None


def load_editor(
    use_dit_lora,
    use_vlm_lora,
    dtype,
    device,
    vram_limit_gb,
):
    global _CACHED_EDITOR, _CACHED_KEY

    resolved_device = resolve_device(device)
    dit_path, vlm_path, resolved_vae_path, dit_lora_path, vlm_lora_path = smartphotocrafter_paths(
        dit_path=DEFAULT_DIT,
        vlm_path=DEFAULT_VLM,
        vae_path=DEFAULT_VAE,
        dit_lora_path=DEFAULT_DIT_LORA,
        vlm_lora_path=DEFAULT_VLM_LORA,
        use_dit_lora=use_dit_lora,
        use_vlm_lora=use_vlm_lora,
    )
    cache_key = (
        dit_path,
        vlm_path,
        resolved_vae_path,
        dit_lora_path or "",
        vlm_lora_path or "",
        dtype,
        resolved_device,
        float(vram_limit_gb or 0),
    )
    if _CACHED_EDITOR is not None and _CACHED_KEY == cache_key:
        return _CACHED_EDITOR

    if _CACHED_EDITOR is not None:
        _CACHED_EDITOR = None
        _CACHED_KEY = None
        clear_memory()

    try:
        from ..infer import ModelConfig, QwenImageEdit
    except Exception as exc:
        raise ImportError(
            "SmartPhotoCrafter 需要安装 requirements.txt 中的 diffsynth、transformers、peft 等依赖。"
        ) from exc

    vram_config = _qwen_low_vram_config(dtype, resolved_device)
    dit_config = ModelConfig(
        model_id="Qwen/Qwen-Image-Edit-2509",
        origin_file_pattern=dit_path,
        **vram_config,
    )
    vae_config = ModelConfig(
        model_id="Qwen/Qwen-Image",
        origin_file_pattern=resolved_vae_path,
        **vram_config,
    )
    vram_limit = _resolve_vram_limit(vram_limit_gb, resolved_device)
    editor = QwenImageEdit(
        model_configs=[dit_config],
        vlm_path=vlm_path,
        vae_config=vae_config,
        dit_lora_path=dit_lora_path,
        vlm_lora_path=vlm_lora_path,
        device=resolved_device,
        torch_dtype=torch_dtype(dtype),
        vram_limit=vram_limit,
    )
    _CACHED_EDITOR = editor
    _CACHED_KEY = cache_key
    return editor


class RunningHubSmartPhotoCrafterModelLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "use_dit_lora": ("BOOLEAN", {"default": True, "tooltip": "Load the SmartPhotoCrafter DiT LoRA adapter from models/SmartPhotoCrafter/dit_lora when available."}),
                "use_vlm_lora": ("BOOLEAN", {"default": True, "tooltip": "Load the SmartPhotoCrafter VLM LoRA adapter from models/SmartPhotoCrafter/vlm_lora when available."}),
                "dtype": (["bfloat16", "float16", "float32"], {"default": "bfloat16", "tooltip": "Model computation dtype. bfloat16 is recommended on CUDA for this Qwen-based pipeline."}),
                "device": (["auto", "cuda", "cpu"], {"default": "auto", "tooltip": "Device used for model execution. auto selects CUDA when available, otherwise CPU."}),
                "vram_limit_gb": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 128.0, "step": 0.5, "tooltip": "DiffSynth VRAM management limit in GB. Set 0 to use total CUDA VRAM minus 0.5 GB automatically."}),
            }
        }

    RETURN_TYPES = ("RH_SMARTPHOTOCRAFTER_EDITOR",)
    RETURN_NAMES = ("editor",)
    FUNCTION = "load_model"
    CATEGORY = CATEGORY
    DESCRIPTION = "Loads SmartPhotoCrafter models from fixed paths under ComfyUI/models and prepares a cached editor object for the ImageEdit node."

    def load_model(
        self,
        use_dit_lora,
        use_vlm_lora,
        dtype,
        device,
        vram_limit_gb,
    ):
        editor = load_editor(
            use_dit_lora=use_dit_lora,
            use_vlm_lora=use_vlm_lora,
            dtype=dtype,
            device=device,
            vram_limit_gb=vram_limit_gb,
        )
        return (editor,)
