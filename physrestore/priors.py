"""Extract RGB, log-light row and column profiles, chroma energy and noise/clipping."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _gaussian_1d_smooth(profile_b1l: torch.Tensor, sigma: float) -> torch.Tensor:
    length = profile_b1l.shape[-1]
    rad = min(max(2, int(round(2.5 * sigma))), max(1, (length - 1) // 2))
    if rad < 1:
        return profile_b1l
    coords = torch.arange(-rad, rad + 1, device=profile_b1l.device, dtype=profile_b1l.dtype)
    kernel = torch.exp(-0.5 * (coords / max(sigma, 1e-3)) ** 2)
    kernel = (kernel / kernel.sum()).view(1, 1, -1)
    padded = F.pad(profile_b1l, (rad, rad), mode="reflect")
    return F.conv1d(padded, kernel)


def _box_blur_2d(x_bchw: torch.Tensor, radius: int) -> torch.Tensor:
    """Fast O(N) separable 1D horizontal + vertical box blur (or 4x multigrid for wide radii >= 12)."""
    if radius <= 0:
        return x_bchw
    h, w = x_bchw.shape[-2:]
    r = min(radius, max(1, min(h, w) // 2 - 1))
    if r < 1:
        return x_bchw
    if r >= 3 and min(h, w) >= 32:
        # Reduce cost at coarse scales.
        h4, w4 = max(8, h // 4), max(8, w // 4)
        sub = F.interpolate(x_bchw, size=(h4, w4), mode="area")
        r4 = max(1, r // 4)
        k4 = 2 * r4 + 1
        sub = F.avg_pool2d(F.pad(sub, (r4, r4, 0, 0), mode="reflect"), kernel_size=(1, k4), stride=1)
        sub = F.avg_pool2d(F.pad(sub, (0, 0, r4, r4), mode="reflect"), kernel_size=(k4, 1), stride=1)
        return F.interpolate(sub, size=(h, w), mode="bilinear", align_corners=False)
    k = 2 * r + 1
    out = F.avg_pool2d(F.pad(x_bchw, (r, r, 0, 0), mode="reflect"), kernel_size=(1, k), stride=1)
    out = F.avg_pool2d(F.pad(out, (0, 0, r, r), mode="reflect"), kernel_size=(k, 1), stride=1)
    return out


def prior_channels(rgb_bchw: torch.Tensor) -> torch.Tensor:
    """Vectorized PyTorch (CPU or CUDA) 7-channel multi-scale physical DSP prior extractor."""
    squeeze = False
    if rgb_bchw.ndim == 3:
        x = rgb_bchw.unsqueeze(0)
        squeeze = True
    elif rgb_bchw.ndim == 4:
        x = rgb_bchw
    else:
        raise ValueError(f"Expected 3D or 4D RGB tensor, got {rgb_bchw.shape}")

    x = torch.clamp(x.float(), 0.0, 1.0)
    b, _, h, w = x.shape

    # Saturation / black-crush mask
    c_min = x.min(dim=1, keepdim=True).values
    c_max = x.max(dim=1, keepdim=True).values
    clip_mask = torch.maximum(
        torch.clamp((0.03 - c_min) / 0.03, 0.0, 1.0),
        torch.clamp((c_max - 0.97) / 0.03, 0.0, 1.0),
    )

    # Channels 3 & 4: Wide-band Linear-Light Log-Flicker Profiles (preserves 1.5..40 cycle bands)
    rgb_lin = torch.pow(torch.clamp(x, min=1e-4), 2.2)
    y_lin = (rgb_lin * x.new_tensor([0.2126, 0.7152, 0.0722]).view(1, 3, 1, 1)).sum(dim=1, keepdim=True)
    log_y = torch.log(y_lin + 1e-3)
    unsat_w = 1.0 - 0.85 * clip_mask

    row_prof = (log_y * unsat_w).sum(dim=3) / unsat_w.sum(dim=3).clamp_min(1e-3)
    row_hp = row_prof - _gaussian_1d_smooth(row_prof, max(8.0, h / 4.2))
    row_map = torch.tanh(row_hp / 0.28).unsqueeze(3).expand(b, 1, h, w)

    col_prof = (log_y * unsat_w).sum(dim=2) / unsat_w.sum(dim=2).clamp_min(1e-3)
    col_hp = col_prof - _gaussian_1d_smooth(col_prof, max(8.0, w / 4.2))
    col_map = torch.tanh(col_hp / 0.28).unsqueeze(2).expand(b, 1, h, w)

    # Channel 5: 3-Octave Opponent-Chrominance Moire Energy Map (fine + medium + wide rainbow rings)
    opp = torch.cat(
        [
            x[:, 0:1] - x[:, 1:2],
            x[:, 2:3] - 0.5 * (x[:, 0:1] + x[:, 1:2]),
        ],
        dim=1,
    )  # (B, 2, H, W)
    s1 = _box_blur_2d(opp, 2)
    s2 = _box_blur_2d(opp, 8)
    s3 = _box_blur_2d(opp, 28)

    bp_fine = (opp - s1).abs().sum(dim=1, keepdim=True)
    bp_med = (s1 - s2).abs().sum(dim=1, keepdim=True)
    bp_wide = (s2 - s3).abs().sum(dim=1, keepdim=True)

    chroma_moire_raw = _box_blur_2d(0.8 * bp_fine + 1.3 * bp_med + 1.6 * bp_wide, 4)
    chroma_moire_map = torch.clamp(chroma_moire_raw / 0.14, 0.0, 1.0)

    # Channel 6: Local Haar HH1 Noise Std (0..0.5) + Saturation Clipping Flag (0.5..1.0)
    gray = (x * x.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)).sum(dim=1, keepdim=True)
    k_hh = x.new_tensor([[0.5, -0.5], [-0.5, 0.5]]).view(1, 1, 2, 2)
    hh_abs = F.conv2d(F.pad(gray, (0, 1, 0, 1), mode="reflect"), k_hh).abs() / 0.6745
    local_noise = torch.clamp(_box_blur_2d(hh_abs, 4) / 0.16, 0.0, 1.0)
    noise_clip_map = torch.maximum(0.5 * local_noise, 0.5 + 0.5 * clip_mask) * (clip_mask > 0.05).float() + (
        0.5 * local_noise
    ) * (clip_mask <= 0.05).float()

    out = torch.cat([x, row_map, col_map, chroma_moire_map, noise_clip_map], dim=1)
    return out.squeeze(0) if squeeze else out
