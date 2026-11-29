"""HARP-Net for medical image segmentation."""

from collections import OrderedDict

import torch
from torch import nn
from torch.nn import functional as F

from kan import KANLinear


__all__ = ["HARPNet", "DSA", "DCAF"]


def _resize(features, size):
    return F.interpolate(features, size=size, mode="bilinear", align_corners=False)


class DSA(nn.Module):
    """Generate a sample-specific spatial gate for an encoder skip."""

    def __init__(self, channels, kernel_size=3, reduction=8):
        super().__init__()
        self.kernel_size = kernel_size
        hidden = max(1, channels // reduction)
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
            nn.Sigmoid(),
        )
        self.kernel_generator = nn.Sequential(
            nn.Conv2d(channels, channels, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, kernel_size ** 2, 1),
        )

    def forward(self, skip):
        batch, _, height, width = skip.shape
        descriptor = F.adaptive_avg_pool2d(skip * self.channel_att(skip), 1)
        kernels = self.kernel_generator(descriptor).reshape(
            batch, 1, self.kernel_size, self.kernel_size
        )

        # Treat samples as convolution groups so each uses its own kernel.
        spatial = skip.mean(dim=1, keepdim=True).reshape(1, batch, height, width)
        gate = F.conv2d(spatial, kernels, padding=self.kernel_size // 2, groups=batch)
        return skip * gate.reshape(batch, 1, height, width).sigmoid()


class _DilatedContext(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.dw_conv1 = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.dw_conv2 = nn.Conv2d(channels, channels, 3, padding=2, dilation=2, groups=channels)
        self.dw_conv3 = nn.Conv2d(channels, channels, 3, padding=4, dilation=4, groups=channels)
        self.pw_conv = nn.Conv2d(3 * channels, channels, 1)
        self.bn = nn.BatchNorm2d(channels)
        self.act = nn.GELU()

    def forward(self, features):
        context = torch.cat(
            [self.dw_conv1(features), self.dw_conv2(features), self.dw_conv3(features)], dim=1
        )
        return self.act(self.bn(self.pw_conv(context)))


class _ChannelGate(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, channels, 1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, features):
        return features * self.fc(self.pool(features))


class DCAF(nn.Module):
    """Fuse aligned decoder and skip features using spatial and channel gates."""

    def __init__(self, channels, kernel_size=5):
        super().__init__()
        joint = 2 * channels
        self.dwconv = nn.Conv2d(joint, joint, kernel_size, padding=kernel_size // 2, groups=joint)
        self.pwconv = nn.Conv2d(joint, channels, 1)
        self.context_extractor = _DilatedContext(joint)
        self.gate_generator = nn.Sequential(
            nn.Conv2d(2 * joint, channels, 1),
            nn.GELU(),
            nn.Conv2d(channels, 3, 1),
        )
        self.residual_conv = nn.Conv2d(channels, channels, 1)
        self.residual_gate = _ChannelGate(channels)
        self.act = nn.GELU()
        self.norm = nn.BatchNorm2d(channels)

    def forward(self, decoder, skip):
        joint = torch.cat([decoder, skip], dim=1)
        interaction = self.pwconv(self.act(self.dwconv(joint)))
        context = self.context_extractor(joint)
        gates = self.gate_generator(torch.cat([joint, context], dim=1)).sigmoid()

        # Each location can draw from the interaction, decoder and skip independently.
        candidates = torch.stack([interaction, decoder, skip], dim=1)
        fused = (gates.unsqueeze(2) * candidates).sum(dim=1)
        residual = self.residual_gate(self.residual_conv(decoder))
        return self.norm(self.act(fused + residual))


def _init_token_weights(module):
    if isinstance(module, nn.Linear):
        nn.init.trunc_normal_(module.weight, std=0.02)
        nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Conv2d):
        nn.init.kaiming_normal_(module.weight, mode="fan_out")
        with torch.no_grad():
            module.weight.mul_(module.groups ** 0.5)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class _TokenMixer(nn.Module):
    """Alternate channel projections with depthwise spatial mixing."""

    def __init__(self, channels, no_kan):
        super().__init__()
        self.projections = nn.ModuleList(
            nn.Linear(channels, channels) if no_kan else KANLinear(channels, channels, grid_size=10)
            for _ in range(3)
        )
        self.spatial_mixers = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
                nn.BatchNorm2d(channels),
                nn.ReLU(),
            )
            for _ in range(3)
        )

    def forward(self, tokens, size):
        batch, length, channels = tokens.shape
        for project, spatial in zip(self.projections, self.spatial_mixers):
            tokens = project(tokens.reshape(batch * length, channels))
            features = tokens.reshape(batch, *size, channels).permute(0, 3, 1, 2)
            tokens = spatial(features).flatten(2).transpose(1, 2)
        return tokens


class _TokenStage(nn.Module):
    def __init__(self, in_channels, channels, no_kan, drop_path, downsample=False):
        super().__init__()
        self.patch = (
            nn.Conv2d(in_channels, channels, 3, stride=2, padding=1) if downsample else nn.Identity()
        )
        self.patch_norm = nn.LayerNorm(channels) if downsample else nn.Identity()
        self.pre_norm = nn.LayerNorm(channels)
        self.mixer = _TokenMixer(channels, no_kan)
        self.out_norm = nn.LayerNorm(channels)
        self.drop_path = drop_path
        self.apply(_init_token_weights)

    def forward(self, features):
        features = self.patch(features)
        size = features.shape[-2:]
        tokens = self.patch_norm(features.flatten(2).transpose(1, 2))
        update = self.mixer(self.pre_norm(tokens), size)
        if self.training and self.drop_path:
            keep = 1.0 - self.drop_path
            gate = update.new_empty((update.shape[0], 1, 1)).bernoulli_(keep)
            update = update * gate / keep
        tokens = self.out_norm(tokens + update)
        return tokens.transpose(1, 2).reshape(features.shape).contiguous()


def _conv_pair(in_channels, hidden_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, hidden_channels, 3, padding=1),
        nn.BatchNorm2d(hidden_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(hidden_channels, out_channels, 3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class _DecoderStage(nn.Module):
    """Recover one spatial scale from the decoder state and its encoder skip."""

    def __init__(self, in_channels, channels, guidance_channels, refinement):
        super().__init__()
        self.project = _conv_pair(in_channels, in_channels, channels)
        self.attention = DSA(channels)
        self.fusion = DCAF(channels)
        self.refine = refinement
        self.readout = nn.Conv2d(channels, guidance_channels, 1)

    def forward(self, features, skip):
        features = _resize(self.project(features), skip.shape[-2:])
        features = self.refine(self.fusion(features, self.attention(skip)))
        return features, self.readout(features)


class _MaskRefinement(nn.Module):
    """Use the previous-scale logits to condition the shared mask predictor."""

    def __init__(self, channels, num_classes):
        super().__init__()
        self.feature_projection = nn.Conv2d(channels, channels, 1)
        self.mask_projection = nn.Conv2d(num_classes, channels, 1)
        self.gate = nn.Sequential(
            nn.Conv2d(channels + num_classes, channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, 1, 1),
            nn.Sigmoid(),
        )
        self.predict = nn.Sequential(
            nn.Conv2d(channels, channels // 2, 3, padding=1, bias=False),
            nn.GroupNorm(8, channels // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 2, num_classes, 1),
        )

    def forward(self, features, previous=None):
        if previous is not None:
            previous = _resize(previous, features.shape[-2:])
            gate = self.gate(torch.cat([features, previous], dim=1))
            features = (1 - gate) * self.feature_projection(features) + gate * self.mask_projection(previous)
        return self.predict(features)


class HARPNet(nn.Module):
    """Encode image features and refine a mask from coarse to fine.

    Training returns full-resolution logits followed by four auxiliary
    predictions, from finest to coarsest. Evaluation returns only final logits.
    """

    def __init__(
        self,
        num_classes=1,
        input_channels=3,
        deep_supervision=False,
        embed_dims=(128, 160, 256),
        no_kan=False,
        drop_path_rate=0.5,
    ):
        super().__init__()
        if len(embed_dims) != 3 or min(embed_dims) < 1 or embed_dims[0] < 8:
            raise ValueError("embed_dims must contain three positive widths with a first width of at least 8")
        if not 0 <= drop_path_rate < 1:
            raise ValueError("drop_path_rate must be in [0, 1)")
        self.deep_supervision = deep_supervision

        fine, middle, coarse = embed_dims
        shallow = fine // 8
        mid_shallow = fine // 4
        guidance_channels = 64
        # Match the original schedule at the two token scales.
        token_drop = drop_path_rate / 2
        self.encoder = nn.ModuleList(
            _conv_pair(source, width, width)
            for source, width in zip(
                (input_channels, shallow, mid_shallow), (shallow, mid_shallow, fine)
            )
        )
        self.token_encoder = nn.ModuleList([
            _TokenStage(fine, middle, no_kan, 0, downsample=True),
            _TokenStage(middle, coarse, no_kan, token_drop, downsample=True),
        ])
        self.decoder = nn.ModuleList(
            _DecoderStage(source, width, guidance_channels, refinement)
            for source, width, refinement in zip(
                (coarse, middle, fine, mid_shallow),
                (middle, fine, mid_shallow, shallow),
                (
                    _TokenStage(middle, middle, no_kan, 0),
                    _TokenStage(fine, fine, no_kan, token_drop),
                    nn.Identity(),
                    nn.Identity(),
                ),
            )
        )
        self.output_projection = _conv_pair(shallow, shallow, shallow)
        self.output_readout = nn.Conv2d(shallow, guidance_channels, 1)
        self.mask_refinement = _MaskRefinement(guidance_channels, num_classes)

    def forward(self, image):
        features = image
        skips = []
        for stage in self.encoder:
            features = F.max_pool2d(stage(features), 2)
            skips.append(features)
        features = self.token_encoder[0](features)
        skips.append(features)
        features = self.token_encoder[1](features)

        previous = None
        predictions = []
        for stage, skip in zip(self.decoder, reversed(skips)):
            features, readout = stage(features, skip)
            previous = self.mask_refinement(readout, previous)
            predictions.append(previous)
        full_resolution = _resize(self.output_projection(features), image.shape[-2:])
        final = self.mask_refinement(self.output_readout(full_resolution), previous)
        if self.training:
            return (final, *reversed(predictions))
        return final

    def load_state_dict(self, state_dict, strict=True, assign=False):
        if "encoder1.conv.0.weight" in state_dict:
            state_dict = _convert_legacy_checkpoint(state_dict)
        if assign:
            return super().load_state_dict(state_dict, strict=strict, assign=True)
        return super().load_state_dict(state_dict, strict=strict)


def _convert_legacy_checkpoint(state_dict):
    """Translate the flat HARP-Net weights published under the UKAN name."""
    prefixes = {
        "decoder5.conv": "output_projection",
        "adapter5": "output_readout",
        "autoregressive_head.gated_fusion.conv_decoder": "mask_refinement.feature_projection",
        "autoregressive_head.gated_fusion.conv_guidance": "mask_refinement.mask_projection",
        "autoregressive_head.gated_fusion.gate_conv": "mask_refinement.gate",
        "autoregressive_head.prediction_head.block": "mask_refinement.predict",
    }
    for index in range(3):
        prefixes[f"encoder{index + 1}.conv"] = f"encoder.{index}"
    for index in range(4):
        stage = f"decoder.{index}"
        prefixes[f"decoder{index + 1}.conv"] = f"{stage}.project"
        prefixes[f"adapter{index + 1}"] = f"{stage}.readout"
        prefixes[f"drpca_t{4 - index}"] = f"{stage}.attention"
        prefixes[f"ffm{4 - index}"] = f"{stage}.fusion"
    for index in range(2):
        encoder = f"token_encoder.{index}"
        decoder = f"decoder.{index}.refine"
        prefixes[f"patch_embed{index + 3}.proj"] = f"{encoder}.patch"
        prefixes[f"patch_embed{index + 3}.norm"] = f"{encoder}.patch_norm"
        prefixes[f"norm{index + 3}"] = f"{encoder}.out_norm"
        prefixes[f"dnorm{index + 3}"] = f"{decoder}.out_norm"
        for old, new in ((f"block{index + 1}.0", encoder), (f"dblock{index + 1}.0", decoder)):
            prefixes[f"{old}.norm2"] = f"{new}.pre_norm"
            for layer in range(3):
                prefixes[f"{old}.layer.fc{layer + 1}"] = f"{new}.mixer.projections.{layer}"
                spatial = f"{old}.layer.dwconv_{layer + 1}"
                prefixes[f"{spatial}.dwconv"] = f"{new}.mixer.spatial_mixers.{layer}.0"
                prefixes[f"{spatial}.bn"] = f"{new}.mixer.spatial_mixers.{layer}.1"

    converted = OrderedDict()
    for key, value in state_dict.items():
        # The old final convolution was bypassed by the shared mask predictor.
        if key in ("final.weight", "final.bias"):
            continue
        parts = key.split(".")
        for end in range(len(parts) - 1, 0, -1):
            prefix = ".".join(parts[:end])
            if prefix in prefixes:
                key = ".".join([prefixes[prefix], *parts[end:]])
                break
        converted[key] = value
    return converted


def build_model(config):
    """Construct a model from a training config or a historical UKAN config."""
    architecture = config.get("arch", "HARPNet")
    if architecture not in ("HARPNet", "HARP-Net", "UKAN"):
        raise ValueError(f"Unknown HARP-Net architecture: {architecture}")
    return HARPNet(
        num_classes=config["num_classes"],
        input_channels=config["input_channels"],
        deep_supervision=config.get("deep_supervision", False),
        embed_dims=config.get("input_list", (128, 160, 256)),
        no_kan=config.get("no_kan", False) if architecture != "UKAN" else False,
    )


def load_trained_model(config, weights_path, device):
    model = build_model(config)
    weights = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(weights, strict=True)
    return model.to(device).eval()
