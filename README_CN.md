# ComfyUI_RH_SmartPhotoCrafter

- [RunningHub 中国站](https://www.runninghub.cn/?inviteCode=rh-v1367)
- [RunningHub 国际站](https://www.runninghub.ai/?inviteCode=rh-v1367)

vivoCameraResearch SmartPhotoCrafter 的 RunningHub ComfyUI 封装插件。

插件保留上游 `infer.py` 推理实现，并封装为 `ModelLoader + ImageEdit` 两个节点。

## 来源与相关链接

- 上游代码仓库：https://github.com/vivoCameraResearch/SmartPhotoCrafter
- SmartPhotoCrafter 权重：https://huggingface.co/katelyn2333/SmartPhotoCrafter
- Qwen-Image-Edit-2509 模型：https://huggingface.co/Qwen/Qwen-Image-Edit-2509
- 论文：https://arxiv.org/abs/2604.19587
- 协议：https://creativecommons.org/licenses/by-nc-sa/4.0/

## 节点

- `RunningHub SmartPhotoCrafter ModelLoader`
  - 加载 DiT、VLM、VAE、DiT LoRA 和 VLM LoRA。
  - 缓存 editor 对象，避免每次执行都重新加载大模型。
  - 只负责模型加载和显存策略，不包含随机种子。
- `RunningHub SmartPhotoCrafter ImageEdit`
  - 输入一张 `IMAGE`。
  - 执行 SmartPhotoCrafter 的图片质量/美学分析和自动修图流程。
  - 输出修图后的 `IMAGE` 和模型生成的 `analysis_text`。
  - `seed` 只在该推理节点上生效，范围为 `0` 到 `4294967295`。

## 模型目录

请将模型权重放到 ComfyUI 的 `models` 目录下：

```text
ComfyUI/models/
  SmartPhotoCrafter/
    dit.safetensors
    vlm/
      config.json
      ...
    dit_lora/
      adapter_config.json
      ...
    vlm_lora/
      adapter_config.json
      ...
  Qwen-Image-Edit-2509/
    vae/
      diffusion_pytorch_model.safetensors
  diffusers/
    Qwen-Image-Edit-2509/
      vae/
        diffusion_pytorch_model.safetensors
```

loader 固定使用以下 `ComfyUI/models` 相对路径：

- `SmartPhotoCrafter/dit.safetensors`
- `SmartPhotoCrafter/vlm`
- `diffusers/Qwen-Image-Edit-2509/vae/diffusion_pytorch_model.safetensors`
- `SmartPhotoCrafter/dit_lora`
- `SmartPhotoCrafter/vlm_lora`

这些路径不会作为节点输入暴露。运行工作流前，请先按上述目录准备模型文件。

可在 ComfyUI 模型目录下按需执行以下准备命令：

```bash
cd /workspace/ComfyUI/models
hf download katelyn2333/SmartPhotoCrafter --local-dir SmartPhotoCrafter
hf download Qwen/Qwen-Image-Edit-2509 vae/diffusion_pytorch_model.safetensors --local-dir diffusers/Qwen-Image-Edit-2509
```

## 显存策略

CUDA 环境下，loader 会对 Qwen DiT 和 VAE 启用 DiffSynth disk offload。

- `vram_limit_gb = 0`：自动使用 CUDA 总显存减 0.5 GB。
- `vram_limit_gb > 0`：使用用户指定的更严格显存上限。

不要通过 `requirements.txt` 替换 ComfyUI 容器已有的 PyTorch/CUDA 环境。

## 基础工作流

```text
LoadImage -> RunningHub SmartPhotoCrafter ImageEdit -> SaveImage
RunningHub SmartPhotoCrafter ModelLoader -> RunningHub SmartPhotoCrafter ImageEdit
```

`width` 和 `height` 设为 `0` 时，会按 `target_pixels` 自动保持比例缩放，最终尺寸会对齐到 16 的倍数。

API 格式示例工作流：

```text
examples/smartphotocrafter_basic_api.json
```

提交前请将 `replace_with_input_photo.png` 替换为 ComfyUI 可访问的图片文件。

## 依赖说明

`requirements.txt` 只包含非 PyTorch 依赖，刻意不包含：

- `torch`
- `torchvision`
- CUDA/NVIDIA 相关包

这些基础运行环境应使用 ComfyUI 容器中已有版本。

## 许可证

上游 SmartPhotoCrafter 项目 README 声明代码、权重和 demo 等材料使用 Creative Commons BY-NC-SA 4.0 协议发布。该协议包含非商业和相同方式共享限制。
