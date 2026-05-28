from .loader import RunningHubSmartPhotoCrafterModelLoader
from .sampler import RunningHubSmartPhotoCrafterImageEdit

NODE_CLASS_MAPPINGS = {
    "RunningHubSmartPhotoCrafterModelLoader": RunningHubSmartPhotoCrafterModelLoader,
    "RunningHubSmartPhotoCrafterImageEdit": RunningHubSmartPhotoCrafterImageEdit,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "RunningHubSmartPhotoCrafterModelLoader": "RunningHub SmartPhotoCrafter ModelLoader",
    "RunningHubSmartPhotoCrafterImageEdit": "RunningHub SmartPhotoCrafter ImageEdit",
}
