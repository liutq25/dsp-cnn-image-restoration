"""Synthesize spatially varying flicker and crossed colour waves."""
import math
import torch

def synthesize_flicker_gpu(
    clean_bchw: torch.Tensor, gen: torch.Generator
) -> torch.Tensor:
    """Multiplicative linear-light rolling-shutter PWM/AC flicker + exposure dimming + WB tint."""
    b, _, h, w = clean_bchw.shape
    dev = clean_bchw.device
    lin = torch.pow(torch.clamp(clean_bchw, min=1e-4), 2.2)

    yn = torch.linspace(-0.5, 0.5, h, device=dev).view(1, 1, h, 1).expand(b, 1, h, w)
    xn = torch.linspace(-0.5, 0.5, w, device=dev).view(1, 1, 1, w).expand(b, 1, h, w)

    # 82% horizontal row scanlines, 18% portrait column scanlines + slight camera tilt
    is_col = (torch.rand((b, 1, 1, 1), generator=gen, device=dev) < 0.18).float()
    tilt = (torch.rand((b, 1, 1, 1), generator=gen, device=dev) - 0.5) * 0.04
    coord = (1.0 - is_col) * (yn + tilt * xn) + is_col * (xn + tilt * yn)

    # Carrier frequency in [1.8, 24.0] cycles across frame + slight readout rate drift
    f0 = 1.8 + 22.2 * torch.pow(torch.rand((b, 1, 1, 1), generator=gen, device=dev), 1.3)
    chirp = (torch.rand((b, 1, 1, 1), generator=gen, device=dev) - 0.5) * 0.8
    phi0 = torch.rand((b, 1, 1, 1), generator=gen, device=dev) * (2.0 * math.pi)
    phase = 2.0 * math.pi * (f0 * coord + chirp * coord * coord) + phi0

    # Multi-harmonic PWM / rectified AC waveform (creates sharp unipolar dark bands as in Bricker & RIFLE)
    h1 = torch.cos(phase)
    h2 = 0.42 * torch.cos(2.0 * phase + torch.rand((b, 1, 1, 1), generator=gen, device=dev) * math.pi)
    h3 = 0.18 * torch.cos(3.0 * phase)
    h4 = 0.08 * torch.cos(4.0 * phase)
    raw_wave = (h1 + h2 + h3 + h4) / 1.55  # approximately in [-1, 1]

    # Unipolar dark-band modulation: M(y) = exp_drop * (1 - depth * sigmoid_band)
    # Models short shutter speed < 1/(2*f_AC) where bright rows reach ~1.0x and dark bands drop to 0.18x..0.75x
    depth = 0.18 + 0.64 * torch.rand((b, 1, 1, 1), generator=gen, device=dev)
    sharpness = 1.4 + 3.2 * torch.rand((b, 1, 1, 1), generator=gen, device=dev)
    duty_bias = (torch.rand((b, 1, 1, 1), generator=gen, device=dev) - 0.35) * 0.8
    band_dip = torch.sigmoid(sharpness * (raw_wave + duty_bias))  # [0, 1]

    # Spatial illumination envelope across frame + overall exposure darkening/brightening
    env_cy = (torch.rand((b, 1, 1, 1), generator=gen, device=dev) - 0.5) * 0.6
    env = 0.75 + 0.25 * torch.exp(-((coord - env_cy) ** 2) / 0.25)
    global_exp = 0.62 + 0.50 * torch.rand((b, 1, 1, 1), generator=gen, device=dev)

    # Slight RGB spectral phase/gain mismatch under fluorescent/LED phosphors
    wb_gain = 0.90 + 0.20 * torch.rand((b, 3, 1, 1), generator=gen, device=dev)
    ch_depth = depth * (0.92 + 0.16 * torch.rand((b, 3, 1, 1), generator=gen, device=dev))
    mult = global_exp * wb_gain * (1.0 - ch_depth * env * band_dip)

    out_lin = torch.clamp(lin * mult, 0.0, 1.08)
    return torch.pow(torch.clamp(out_lin, 0.0, 1.0), 1.0 / 2.2)


def synthesize_moire_gpu(
    clean_bchw: torch.Tensor, gen: torch.Generator
) -> torch.Tensor:
    """Multi-component perspective/curved RGB screen moire + wide red-green color blotches."""
    b, _, h, w = clean_bchw.shape
    dev = clean_bchw.device

    yn = torch.linspace(-0.5, 0.5, h, device=dev).view(1, 1, h, 1).expand(b, 1, h, w)
    xn = torch.linspace(-0.5, 0.5, w, device=dev).view(1, 1, 1, w).expand(b, 1, h, w)

    total_moire = torch.zeros_like(clean_bchw)

    # Primary (m=0) + Crossed Secondary (m=1) curved moire lattices
    for m in range(2):
        f_min, f_max = (7.0, 36.0) if m == 0 else (12.0, 48.0)
        amp_scale = 1.0 if m == 0 else 0.58
        ang = torch.rand((b, 1, 1, 1), generator=gen, device=dev) * (2.0 * math.pi)
        freq = f_min + (f_max - f_min) * torch.rand((b, 1, 1, 1), generator=gen, device=dev)
        ky = freq * torch.sin(ang)
        kx = freq * torch.cos(ang)

        qyy = (torch.rand((b, 1, 1, 1), generator=gen, device=dev) - 0.5) * 6.0
        qxx = (torch.rand((b, 1, 1, 1), generator=gen, device=dev) - 0.5) * 6.0
        qxy = (torch.rand((b, 1, 1, 1), generator=gen, device=dev) - 0.5) * 5.0
        cy3 = (torch.rand((b, 1, 1, 1), generator=gen, device=dev) - 0.5) * 14.0
        cx3 = (torch.rand((b, 1, 1, 1), generator=gen, device=dev) - 0.5) * 14.0
        sin_warp = (torch.rand((b, 1, 1, 1), generator=gen, device=dev) - 0.5) * 0.65 * torch.sin(
            2.0 * math.pi * 1.2 * yn
        ) * torch.cos(2.0 * math.pi * 1.2 * xn)

        phi = 2.0 * math.pi * (
            ky * yn + kx * xn + qyy * yn * yn + qxx * xn * xn + qxy * yn * xn + cy3 * (yn ** 3) + cx3 * (xn ** 3) + sin_warp
        )
        # Inter-channel RGB subpixel phase offsets (120-deg LCD stripe or 180-deg Bayer opponent beat)
        base_p = torch.rand((b, 1, 1, 1), generator=gen, device=dev) * (2.0 * math.pi)
        offsets = torch.stack(
            [
                torch.zeros((b, 1, 1), device=dev),
                (1.6 + 1.6 * torch.rand((b, 1, 1), generator=gen, device=dev)),
                (3.2 + 1.8 * torch.rand((b, 1, 1), generator=gen, device=dev)),
            ],
            dim=1,
        )  # (B, 3, 1, 1)
        amp = amp_scale * (0.04 + 0.14 * torch.rand((b, 3, 1, 1), generator=gen, device=dev))

        # Spatial modulation envelope
        cy = (torch.rand((b, 1, 1, 1), generator=gen, device=dev) - 0.5) * 0.5
        cx = (torch.rand((b, 1, 1, 1), generator=gen, device=dev) - 0.5) * 0.5
        env = 0.45 + 0.65 * torch.exp(-((yn - cy) ** 2 + (xn - cx) ** 2) / 0.22)

        wave = amp * env * torch.cos(phi + base_p + offsets)
        # Modulate wave visibility slightly by scene mid-tones (realistic screen pixel transmission)
        vis = 0.35 + 0.65 * torch.sqrt(clean_bchw * (1.0 - 0.5 * clean_bchw) + 0.02)
        total_moire = total_moire + wave * vis

    # Wide low-frequency red-green / magenta-cyan curved color blotches (characteristic of UHDM / laptop photos)
    bfy = (torch.rand((b, 1, 1, 1), generator=gen, device=dev) - 0.5) * 7.0
    bfx = (torch.rand((b, 1, 1, 1), generator=gen, device=dev) - 0.5) * 7.0
    b_rad = 2.0 + 4.5 * torch.rand((b, 1, 1, 1), generator=gen, device=dev)
    b_phi = 2.0 * math.pi * (bfy * yn + bfx * xn + b_rad * (yn * yn + xn * xn)) + torch.rand(
        (b, 1, 1, 1), generator=gen, device=dev
    ) * 6.28
    b_amp = 0.03 + 0.08 * torch.rand((b, 1, 1, 1), generator=gen, device=dev)
    blotch = torch.cat(
        [
            b_amp * torch.cos(b_phi),
            -0.85 * b_amp * torch.cos(b_phi + 0.35),
            0.55 * b_amp * torch.sin(b_phi),
        ],
        dim=1,
    )
    # Zero-mean blotch per channel so overall clean tone stays balanced on average
    blotch = blotch - blotch.mean(dim=(2, 3), keepdim=True)
    return torch.clamp(clean_bchw + total_moire + blotch, 0.0, 1.0)
