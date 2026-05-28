import gc
import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image

try:
    import folder_paths
except Exception:  # pragma: no cover - only available inside ComfyUI.
    folder_paths = None


MODEL_ROOT = "SmartPhotoCrafter"
DEFAULT_DIT = "SmartPhotoCrafter/dit.safetensors"
DEFAULT_VLM = "SmartPhotoCrafter/vlm"
DEFAULT_DIT_LORA = "SmartPhotoCrafter/dit_lora"
DEFAULT_VLM_LORA = "SmartPhotoCrafter/vlm_lora"
DEFAULT_VAE = "diffusers/Qwen-Image-Edit-2509/vae/diffusion_pytorch_model.safetensors"
MAX_SEED = 0xFFFFFFFF


def models_dir() -> Path:
    if folder_paths is not None:
        return Path(folder_paths.models_dir)
    custom_nodes_dir = Path(__file__).resolve().parents[2]
    sibling_comfy = custom_nodes_dir / "ComfyUI" / "models"
    if sibling_comfy.exists():
        return sibling_comfy
    standard_comfy = custom_nodes_dir.parent / "models"
    if standard_comfy.exists():
        return standard_comfy
    return sibling_comfy


def resolve_model_path(path_value: str, *, required: bool = True) -> Optional[str]:
    value = str(path_value or "").strip()
    if not value:
        if required:
            raise ValueError("模型路径不能为空。")
        return None
    path = Path(value)
    if not path.is_absolute():
        path = models_dir() / path
    if required and not path.exists():
        raise FileNotFoundError(f"模型路径不存在: {path}")
    if not required and not path.exists():
        return None
    return str(path)


def smartphotocrafter_paths(
    dit_path: str,
    vlm_path: str,
    vae_path: str,
    dit_lora_path: str,
    vlm_lora_path: str,
    use_dit_lora: bool,
    use_vlm_lora: bool,
):
    dit = resolve_model_path(dit_path or DEFAULT_DIT)
    vlm = resolve_model_path(vlm_path or DEFAULT_VLM)
    vae = resolve_model_path(vae_path or DEFAULT_VAE)
    dit_lora = resolve_model_path(dit_lora_path or DEFAULT_DIT_LORA, required=False) if use_dit_lora else None
    vlm_lora = resolve_model_path(vlm_lora_path or DEFAULT_VLM_LORA, required=False) if use_vlm_lora else None
    return dit, vlm, vae, dit_lora, vlm_lora


def torch_dtype(dtype_name: str):
    if dtype_name == "float16":
        return torch.float16
    if dtype_name == "float32":
        return torch.float32
    return torch.bfloat16


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def normalize_seed(seed: int) -> int:
    return int(seed) % (MAX_SEED + 1)


def set_seed(seed: int):
    seed = normalize_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def tensor_to_pil(image) -> Image.Image:
    if isinstance(image, list):
        image = image[0]
    if image.dim() == 4:
        image = image[0]
    array = image.detach().cpu().numpy()
    array = np.clip(array * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(array[:, :, :3], mode="RGB")


def pil_to_tensor(image: Image.Image):
    array = np.asarray(image.convert("RGB")).astype(np.float32) / 255.0
    return torch.from_numpy(array)


def images_to_tensor(images):
    if isinstance(images, Image.Image):
        images = [images]
    if not isinstance(images, (list, tuple)) or not images:
        raise ValueError("SmartPhotoCrafter 未返回有效图片。")
    return torch.stack([pil_to_tensor(image) for image in images], dim=0)


def make_progress_wrapper(total_steps: int):
    try:
        import comfy.utils
    except Exception:
        return None

    progress = comfy.utils.ProgressBar(int(total_steps))

    def wrapper(iterable):
        for item in iterable:
            yield item
            progress.update(1)

    return wrapper


def clear_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
