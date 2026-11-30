"""Spike encoders for EEG windows, on the GPU.

delta : every channel emits an UP event when the signal has risen by theta above a reference level that then follows it,
        and a DOWN event when it has fallen by theta (level-crossing sampling, as neuromorphic recording front ends do).
band  : each channel is split into frequency bands, each band is rectified and smoothed, and the envelopes are
        delta-modulated: the timing that separates rhythmic from periodic patterns becomes a place code.
Events are binned into T frames and clipped to one per bin, the input convention of the benchmark study for event data."""
import numpy as np, torch
from ..modules import DEV


def robust_std(x):
    x = np.asarray(x, np.float32).ravel(); x = x[:: max(1, len(x) // 2_000_000)]; med = np.median(x); return float(1.4826 * np.median(np.abs(x - med)) + 1e-9)


@torch.no_grad()
def delta_modulate(x, theta, T):
    """x: (N, C, L) -> events (N, T, 2C) in {0, 1}, the squared error of the staircase reconstruction and the event count."""
    N, C, L = x.shape; step = max(1, L // T); ref = x[:, :, 0].clone(); ev = torch.zeros(N, T, 2 * C, device=x.device)
    se = torch.zeros((), device=x.device, dtype=torch.float64); cnt = torch.zeros((), device=x.device, dtype=torch.float64)
    for t in range(L):
        d = x[:, :, t] - ref; up = torch.floor(d / theta).clamp_(min=0); dn = torch.floor(-d / theta).clamp_(min=0); ref = ref + (up - dn) * theta
        b = min(t // step, T - 1); ev[:, b, :C] = torch.maximum(ev[:, b, :C], (up > 0).float()); ev[:, b, C:] = torch.maximum(ev[:, b, C:], (dn > 0).float())
        se += ((x[:, :, t] - ref) ** 2).sum().double(); cnt += (up + dn).sum().double()
    return ev, float(se), float(cnt)


@torch.no_grad()
def band_envelopes(x, fs, bands, smooth_s):
    """x: (N, C, L) -> (N, C * B, L): rectified, smoothed band-passed signals (FFT masks; moving average of smooth_s seconds)."""
    N, C, L = x.shape; X = torch.fft.rfft(x, dim=-1); f = torch.fft.rfftfreq(L, 1.0 / fs).to(x.device); k = max(1, int(smooth_s * fs)) | 1; out = []
    for lo, hi in bands:
        y = torch.fft.irfft(X * ((f >= lo) & (f < hi)), n=L, dim=-1).abs()
        out.append(torch.nn.functional.avg_pool1d(y.reshape(N * C, 1, L), k, stride=1, padding=k // 2).reshape(N, C, L))
    return torch.stack(out, 2).reshape(N, C * len(bands), L)


@torch.no_grad()
def encode(X, cfg, scale, band_scale=None, batch=1024, device=None, keep_on_device=True):
    """Windows (N, C, L), any float dtype, numpy -> events (N, T, E, 1, 1) float32 and fidelity statistics.
    `scale`: robust s.d. of the signal on the development cohort; `band_scale`: the same per band envelope (band encoder)."""
    device = device or DEV; out, se, cnt, ss = [], 0.0, 0.0, 0.0; T, theta = int(cfg["enc_T"]), float(cfg["enc_theta"])
    for i in range(0, len(X), batch):
        x = torch.as_tensor(np.asarray(X[i:i + batch], np.float32), device=device) / scale
        if cfg["encoder"] == "band":
            x = band_envelopes(x, cfg["fs"], cfg["enc_bands"], cfg["enc_smooth_s"]); B = len(cfg["enc_bands"])
            bs = torch.as_tensor(np.asarray(band_scale, np.float32), device=device) if band_scale is not None else x.reshape(len(x), -1, B, x.shape[-1]).std(dim=(0, 1, 3))
            x = (x.reshape(len(x), -1, B, x.shape[-1]) / bs[None, None, :, None]).reshape(len(x), -1, x.shape[-1])
        ev, e, c = delta_modulate(x, theta, T); se += e; cnt += c; ss += float((x ** 2).sum()); out.append(ev if keep_on_device else ev.cpu())
    ev = torch.cat(out); secs = cfg["window_s"]
    stats = dict(encoder=cfg["encoder"], theta=theta, T=T, nrmse=float((se / max(ss, 1e-12)) ** 0.5), events_per_channel_s=float(cnt / (len(X) * (ev.shape[2] / 2) * secs)), fill=float(ev.mean()))
    return ev.reshape(len(X), T, ev.shape[2], 1, 1), stats


def band_scales(X, cfg, scale, n=256, device=None):
    """Per-band s.d. of the envelopes on (a sample of) the development cohort."""
    device = device or DEV; x = torch.as_tensor(np.asarray(X[:n], np.float32), device=device) / scale; B = len(cfg["enc_bands"])
    e = band_envelopes(x, cfg["fs"], cfg["enc_bands"], cfg["enc_smooth_s"]); return e.reshape(len(x), -1, B, e.shape[-1]).std(dim=(0, 1, 3)).cpu().numpy()
