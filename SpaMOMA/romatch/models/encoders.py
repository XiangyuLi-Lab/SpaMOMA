from collections import OrderedDict

import torch
import torch.nn as nn
import torchvision.models as tvm
from SpaMOMA.romatch.utils.utils import get_autocast_params

class VGG19(nn.Module):
    def __init__(self, pretrained=True, amp = False, amp_dtype = torch.float16) -> None:
        super().__init__()
        if pretrained:
            weights = tvm.vgg.VGG19_BN_Weights.IMAGENET1K_V1
        else:
            weights = None
        self.layers = nn.ModuleList(tvm.vgg19_bn(weights=weights).features[:40])
        self.amp = amp
        self.amp_dtype = amp_dtype

    def forward(self, x, **kwargs):
        autocast_device, autocast_enabled, autocast_dtype = get_autocast_params(x.device, self.amp, self.amp_dtype)
        with torch.autocast(device_type=autocast_device, enabled=autocast_enabled, dtype = autocast_dtype):
            feats = {}
            scale = 1
            for layer in self.layers:
                if isinstance(layer, nn.MaxPool2d):
                    feats[scale] = x
                    scale = scale*2
                x = layer(x)
            return feats

class CNNandDinov2(nn.Module):
    def __init__(self, cnn_kwargs = None, amp = False, dinov2_weights = None, amp_dtype = torch.float16):
        super().__init__()
        if dinov2_weights is None:
            dinov2_weights = torch.hub.load_state_dict_from_url("https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth", map_location="cpu")
        from .transformer import vit_large
        vit_kwargs = dict(img_size= 518,
            patch_size= 14,
            init_values = 1.0,
            ffn_layer = "mlp",
            block_chunks = 0,
        )

        dinov2_vitl14 = vit_large(**vit_kwargs).eval()
        dinov2_vitl14.load_state_dict(dinov2_weights)
        cnn_kwargs = cnn_kwargs if cnn_kwargs is not None else {}
        self.cnn = VGG19(**cnn_kwargs)
        self.amp = amp
        self.amp_dtype = amp_dtype
        if self.amp:
            dinov2_vitl14 = dinov2_vitl14.to(self.amp_dtype)
        # Keep the historical state_dict contract: DINO is frozen and its
        # pretrained weights live separately from adaptation checkpoints.
        dinov2_vitl14.requires_grad_(False)
        self.dinov2_vitl14 = [dinov2_vitl14]
        self.cache_dino_features = False
        self.max_dino_cache_size = 32
        self._dino_cache = OrderedDict()
        self.dino_cache_hits = 0
        self.dino_cache_misses = 0
    
    
    def train(self, mode: bool = True):
        self.training = mode
        self.cnn.train(mode)
        # Cached features are valid in both modes because DINO stays frozen
        # and in evaluation mode. CNN features are never cached.
        self.dinov2_vitl14[0].eval()
        return self

    def clear_dino_cache(self):
        self._dino_cache.clear()
        self.dino_cache_hits = 0
        self.dino_cache_misses = 0

    def _run_dino(self, x):
        backbone = self.dinov2_vitl14[0]
        parameter = next(backbone.parameters())
        if parameter.device != x.device or parameter.dtype != self.amp_dtype:
            backbone = backbone.to(device=x.device, dtype=self.amp_dtype)
            self.dinov2_vitl14[0] = backbone
        tokens = backbone.forward_features(x.to(self.amp_dtype))["x_norm_patchtokens"]
        return tokens.permute(0, 2, 1).reshape(
            len(x), tokens.shape[-1], x.shape[-2] // 14, x.shape[-1] // 14,
        )

    def _dino_features(self, x, cache_keys=None):
        if not self.cache_dino_features or cache_keys is None:
            return self._run_dino(x)
        if len(cache_keys) != len(x):
            raise ValueError("One DINO cache key is required per input image")
        if self.max_dino_cache_size < 1:
            return self._run_dino(x)
        signature = (x.shape[-2], x.shape[-1], str(x.device), str(self.amp_dtype))
        output = [None] * len(x)
        pending = {}
        compute_indices = []
        compute_keys = []
        for index, key in enumerate(cache_keys):
            key = None if key is None else (str(key),) + signature
            if key is not None and key in self._dino_cache:
                output[index] = self._dino_cache[key]
                self._dino_cache.move_to_end(key)
                self.dino_cache_hits += 1
            elif key is not None and key in pending:
                pending[key].append(index)
            else:
                compute_indices.append(index)
                compute_keys.append(key)
                if key is not None:
                    pending[key] = [index]
                    self.dino_cache_misses += 1
        if compute_indices:
            features = self._run_dino(x[compute_indices])
            for offset, (index, key) in enumerate(zip(compute_indices, compute_keys)):
                if key is None:
                    output[index] = features[offset]
                    continue
                # A clone avoids retaining the whole freshly computed A+B
                # batch through a cached view of a single image.
                feature = features[offset].detach().clone()
                self._dino_cache[key] = feature
                for position in pending[key]:
                    output[position] = feature
                while len(self._dino_cache) > self.max_dino_cache_size:
                    self._dino_cache.popitem(last=False)
        return torch.stack(output)

    def forward(self, x, upsample=False, dino_cache_keys=None):
        feature_pyramid = self.cnn(x)
        if not upsample:
            with torch.no_grad():
                feature_pyramid[16] = self._dino_features(x, dino_cache_keys)
        return feature_pyramid
