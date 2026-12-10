"""CAMBER network for paired EEG-MEG classification."""

from pathlib import Path

import torch
from torch import nn

EPS = 1e-8
KAPPA_G = 2.25
KAPPA_LAMBDA = 2.25
DELTA = 0.12
EPSILON_LAMBDA = 0.02


def _window_log_variance(projected):
    """(N, bands, filters, samples) -> (N, windows, bands, filters)."""
    windows = projected.reshape(*projected.shape[:-1], 8, 125)
    return windows.var(dim=-1, unbiased=False).clamp_min(1e-6).log().permute(0, 3, 1, 2)


class BandSpecificFeatures(nn.Module):
    """A role's own mu/beta spatial filters followed by window log-variance."""

    def __init__(self, outputs):
        super().__init__()
        self.mu = nn.Linear(64, outputs, bias=False)
        self.beta = nn.Linear(64, outputs, bias=False)

    def forward(self, bands):
        mu, beta = bands.unbind(dim=1)
        projected = torch.stack((
            self.mu(mu.transpose(-1, -2)).transpose(-1, -2),
            self.beta(beta.transpose(-1, -2)).transpose(-1, -2),
        ), dim=1)
        return _window_log_variance(projected)


class SharedBandFeatures(nn.Module):
    """A role's spatial filters shared across mu and beta, then log-variance."""

    def __init__(self, outputs):
        super().__init__()
        self.spatial = nn.Linear(64, outputs, bias=False)

    def forward(self, bands):
        projected = self.spatial(bands.transpose(-1, -2)).transpose(-1, -2)
        return _window_log_variance(projected)


class PairedSpatialFeatures(nn.Module):
    """Independent EEG and MEG feature extractors dedicated to one role."""

    def __init__(self, outputs, shared_bands=False):
        super().__init__()
        extractor = SharedBandFeatures if shared_bands else BandSpecificFeatures
        self.eeg = extractor(outputs)
        self.meg = extractor(outputs)

    def forward(self, eeg_bands, meg_bands):
        return self.eeg(eeg_bands), self.meg(meg_bands)


class _Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(16, 12), nn.Tanh(), nn.Identity(), nn.Linear(12, 3))

    def forward(self, value):
        return self.net(value)


class _Anchor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(12, 16), nn.Tanh(), nn.Linear(16, 3))

    def forward(self, value):
        return self.net(value)


def _encoder(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, outputs), nn.Tanh())


class ExpertTemporalGate(nn.Module):
    """Map six control features to expert and temporal attention."""

    def __init__(self):
        super().__init__()
        self.membership_logits = nn.Linear(6, 9)
        self.support_projection = nn.Linear(9, 6, bias=False)
        self.residual = nn.Linear(6, 6)
        self.register_buffer("support_scale", torch.ones(6))
        self.register_buffer("residual_scale", torch.ones(6))

    def forward(self, control):
        grouped = self.membership_logits(control).unflatten(-1, (3, 3))
        membership = torch.softmax(grouped, dim=-1).flatten(-2)
        support = self.support_projection(membership).clamp_min(EPS)
        logits = (self.support_scale * support.log()
                  + self.residual_scale * torch.tanh(self.residual(control)))
        expert_logits, temporal_logits = logits.split((2, 4), dim=-1)
        return (torch.softmax(expert_logits, dim=-1),
                torch.softmax(temporal_logits.transpose(1, 2), dim=-1).transpose(1, 2))


class CAMBER(nn.Module):
    """Map paired float32 (N, 64, 1000) epochs to (N, 3) probabilities."""

    def __init__(self):
        super().__init__()
        self.register_buffer("band_fft_masks", torch.empty(2, 501))
        self.direct_features = PairedSpatialFeatures(2)
        self.interaction_features = PairedSpatialFeatures(2)
        self.eeg_to_meg_features = PairedSpatialFeatures(1)
        self.meg_to_eeg_features = PairedSpatialFeatures(1)
        self.anchor_features = PairedSpatialFeatures(3, shared_bands=True)
        self.controller_features = PairedSpatialFeatures(3, shared_bands=True)
        self.expert_temporal_gate = ExpertTemporalGate()
        self.branch_marker_features = PairedSpatialFeatures(4, shared_bands=True)
        self.route_marker_features = PairedSpatialFeatures(2, shared_bands=True)
        self.eeg_direct_encoder = _encoder(4, 16)
        self.meg_direct_encoder = _encoder(4, 16)
        self.eeg_pair_encoder = _encoder(4, 8)
        self.meg_pair_encoder = _encoder(4, 8)
        self.product_expert = _encoder(8, 8)
        self.difference_expert = _encoder(8, 8)
        self.pair_projection = _encoder(16, 16)
        self.path_eeg_to_meg = _encoder(8, 16)
        self.path_meg_to_eeg = _encoder(8, 16)
        self.fusion_projection = _encoder(32, 16)
        self.branch_marker_residual = nn.Linear(4, 4)
        self.eeg_head = _Head()
        self.meg_head = _Head()
        self.pair_head = _Head()
        self.fusion_head = _Head()
        self.anchor = _Anchor()
        self.anchor_mix_residual = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1))
        self.register_buffer("eeg_scale", torch.ones(64))
        self.register_buffer("meg_scale", torch.ones(64))
        self.register_buffer("anchor_route_center", torch.tensor(0.0))
        self.register_buffer("anchor_route_scale", torch.tensor(1.0))
        self._loaded = False

    def _bands(self, signal):
        spectrum = torch.fft.rfft(signal, dim=-1)
        return torch.fft.irfft(
            spectrum.unsqueeze(1) * self.band_fft_masks.view(1, 2, 1, -1),
            n=1000, dim=-1,
        )

    @staticmethod
    def _pair(source, target):
        return torch.cat((source, target, source * target, (source - target).abs()), dim=-1)

    @torch.inference_mode()
    def forward(self, eeg, meg):
        if not self._loaded:
            raise RuntimeError("Load a checkpoint with load_model() before classification.")
        for name, signal in (("eeg", eeg), ("meg", meg)):
            if signal.ndim != 3 or tuple(signal.shape[1:]) != (64, 1000):
                raise ValueError(f"{name} must have shape (N, 64, 1000).")
            if signal.dtype != torch.float32 or signal.device != self.eeg_scale.device:
                raise ValueError(f"{name} must be float32 on {self.eeg_scale.device}.")
            if not torch.isfinite(signal).all():
                raise ValueError(f"{name} contains NaN or infinite values.")
        if eeg.shape[0] != meg.shape[0]:
            raise ValueError("EEG and MEG must have the same number of paired trials.")
        if eeg.shape[0] == 0:
            return eeg.new_empty((0, 3))

        e = self._bands(eeg / self.eeg_scale[None, :, None])
        m = self._bands(meg / self.meg_scale[None, :, None])
        ec, mc = self.controller_features(e, m)
        ec, mc = ec.mean(2), mc.mean(2)
        expert_weights, temporal_weights = self.expert_temporal_gate(torch.cat((ec, mc), dim=-1))
        ep, mp = self.interaction_features(e, m)
        a = self.eeg_pair_encoder(ep.flatten(-2))
        b = self.meg_pair_encoder(mp.flatten(-2))
        paired = self.pair_projection(torch.cat((
            self.product_expert(a * b) * expert_weights[..., :1],
            self.difference_expert((a - b).abs()) * expert_weights[..., 1:],
        ), -1))
        ee, me = self.eeg_to_meg_features(e, m)
        em, mm = self.meg_to_eeg_features(e, m)
        e2m = self.path_eeg_to_meg(self._pair(ee.flatten(-2), me.flatten(-2)))
        m2e = self.path_meg_to_eeg(self._pair(mm.flatten(-2), em.flatten(-2)))
        ed, md = self.direct_features(e, m)
        tokens = (
            self.eeg_direct_encoder(ed.flatten(-2)),
            self.meg_direct_encoder(md.flatten(-2)),
            paired, self.fusion_projection(torch.cat((e2m, m2e), -1)),
        )
        temporal_weights = temporal_weights * 8.
        summaries = [(token * temporal_weights[..., r, None]).sum(1) / 8.
                     for r, token in enumerate(tokens)]
        heads = (self.eeg_head, self.meg_head, self.pair_head, self.fusion_head)
        logits = torch.stack([head(summary) for head, summary in zip(heads, summaries)], 1)
        eb, mb = self.branch_marker_features(e, m)
        marker = (.5 * (eb.mean(2) + mb.mean(2))).mean(1)
        zmarker = (marker - marker.mean(-1, keepdim=True)) / marker.var(-1, unbiased=False, keepdim=True).add(EPS).sqrt()
        branch_weights = torch.softmax(
            KAPPA_G * zmarker + DELTA * torch.tanh(self.branch_marker_residual(marker)), -1,
        )
        structured = torch.softmax((branch_weights.unsqueeze(-1) * logits).sum(1), -1)
        ea, ma = self.anchor_features(e, m)
        anchor_features = torch.cat((ea.flatten(-2).mean(1), ma.flatten(-2).mean(1)), -1)
        anchor = torch.softmax(self.anchor(anchor_features), -1)
        er, mr = self.route_marker_features(e, m)
        route = .5 * (er.mean(2) + mr.mean(2))
        cue = route[..., 1].mean(1) - route[..., 0].mean(1)
        cue = (cue - self.anchor_route_center) / self.anchor_route_scale.clamp_min(.04)
        initial = (EPSILON_LAMBDA + (1 - 2 * EPSILON_LAMBDA) * torch.sigmoid(KAPPA_LAMBDA * cue)).unsqueeze(-1)
        mixing = (initial + DELTA * torch.tanh(self.anchor_mix_residual(route.mean(1)))).clamp(
            EPSILON_LAMBDA, 1 - EPSILON_LAMBDA,
        )
        probability = mixing * structured + (1 - mixing) * anchor
        return probability.clamp_min(EPS).log().exp()


def load_model(checkpoint: str | Path, device="cpu") -> CAMBER:
    """Load a model for inference."""
    bundle = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if bundle.get("format") != "camber_inference_v4":
        raise ValueError("Expected a unified-gating CAMBER-Inference v4 checkpoint; update code and weights together.")
    model = CAMBER()
    model.load_state_dict(bundle["state_dict"], strict=True)
    for key, value in model.state_dict().items():
        if not torch.isfinite(value).all():
            raise ValueError(f"Invalid checkpoint tensor: {key}")
    if (model.eeg_scale <= 0).any() or (model.meg_scale <= 0).any():
        raise ValueError("Channel scales must be positive.")
    model.channel_names = bundle["channel_names"]
    model._loaded = True
    return model.to(device).requires_grad_(False).eval()
