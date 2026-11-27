"""Reference values for tests/vocoder_test.odin (development only).

A hand-written PyTorch copy of skald's vocoder (skald/vocoder) at a tiny size,
written from Vocos (gemelo-ai/vocos: models.py, modules.py, heads.py,
discriminators.py, loss.py, experiment.py) with wotan's parameter layouts:
linear weights [in, out] with biases [1, out], conv1d weights
[out, in / groups, kernel] with biases [1, out], layer-norm gamma/beta [1, d],
weight-normalised conv2d as v [out, in, kh, kw], g [out, 1], bias [1, out].

Where skald builds an op from smaller ones, this copy uses torch's own:
torch.istft for the generator's inverse STFT, torch.stft for the mel loss and
the resolution discriminators, librosa's Slaney filterbank, x.abs().max() for
the peak normalisation, F.pad(reflect) for the period padding.

Closed-form weights (parameter k, element i: 0.2 sin(0.7 i + 1.3 k + 0.1),
generator then discriminators; the weight-norm gains 1.5 + 0.5 sin(...)), a closed-form batch of two segments, and the
loss terms, every gradient (sum and sum of squares) of the first step and the
losses of STEPS full GAN steps (AdamW 1e-3, betas 0.8 / 0.9, weight decay 0.01).

Run with plain `python` (torch 2.1.0, librosa) and paste the output into
tests/common/vocoder_parity.odin:

    python tools/ref/vocoder_ref.py
"""

import math

import librosa
import numpy as np
import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)

# tiny configuration (skald: VOCODER_TINY and DISC_TINY in tests/common/vocoder_parity.odin)
SR, M, NFFT, HOP = 24000, 6, 32, 8
DIM, INTER, LAYERS, LAYER_SCALE, FLOOR = 8, 16, 2, 0.5, 1e-5
PERIODS = [2, 3]
MPD_CH = [4, 6, 6, 8, 8]
RESOLUTIONS = [64, 32]
BANDS = [(0.0, 0.1), (0.1, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0)]
MRD_CH = 4
W_MEL, W_MRD = 45.0, 0.1
B, T = 2, 13
L = (T - 1) * HOP
STEPS = 10
LR = 1e-3
BINS = NFFT // 2 + 1


def gen_shapes():
    s = [(DIM, M, 7), (1, DIM), (1, DIM), (1, DIM)]
    for _ in range(LAYERS):
        s += [(DIM, 1, 7), (1, DIM), (1, DIM), (1, DIM), (DIM, INTER), (1, INTER), (INTER, DIM), (1, DIM), (1, DIM)]
    s += [(1, DIM), (1, DIM), (DIM, NFFT + 2), (1, NFFT + 2)]
    return s


def wn(cin, cout, kh, kw):
    return [(cout, cin, kh, kw), (cout, 1), (1, cout)]


def disc_shapes():
    s = []
    for _ in PERIODS:
        cin = 1
        for c in MPD_CH:
            s += wn(cin, c, 5, 1)
            cin = c
        s += wn(cin, 1, 3, 1)
    for _ in RESOLUTIONS:
        for _ in BANDS:
            s += wn(2, MRD_CH, 3, 9)
            for _ in range(3):
                s += wn(MRD_CH, MRD_CH, 3, 9)
            s += wn(MRD_CH, MRD_CH, 3, 3)
        s += wn(MRD_CH, 1, 3, 3)
    return s


def make(shapes, k0, gains=False):
    ps = []
    for j, shape in enumerate(shapes):
        k = k0 + j
        n = int(np.prod(shape))
        i = torch.arange(n, dtype=torch.float64)
        v = 0.2 * torch.sin(0.7 * i + 1.3 * k + 0.1)
        if gains and j % 3 == 1:  # weight-norm gains (each conv: v, g, bias)
            v = 1.5 + 0.5 * torch.sin(0.7 * i + 1.3 * k + 0.1)
        ps.append(v.reshape(shape).clone().requires_grad_(True))
    return ps


def layer_norm(x, g, b):
    return F.layer_norm(x, (x.shape[-1],), g.reshape(-1), b.reshape(-1), 1e-6)


def conv1d(x, w, b, groups=1):
    # x [B, T, C] -> [B, T, C_out], "same" padding
    y = F.conv1d(x.transpose(1, 2), w, b.reshape(-1), padding=w.shape[2] // 2, groups=groups)
    return y.transpose(1, 2)


def generator(p, mel):
    it = iter(p)
    nx = lambda: next(it)
    x = conv1d(mel, nx(), nx())
    x = layer_norm(x, nx(), nx())
    for _ in range(LAYERS):
        dw_w, dw_b, ln_g, ln_b, up_w, up_b, dn_w, dn_b, gamma = [nx() for _ in range(9)]
        h = conv1d(x, dw_w, dw_b, groups=DIM)
        h = layer_norm(h, ln_g, ln_b)
        h = F.gelu(h @ up_w + up_b) @ dn_w + dn_b
        x = x + gamma * h
    x = layer_norm(x, nx(), nx())
    h = x @ nx() + nx()  # [B, T, NFFT + 2]
    mag = torch.clip(torch.exp(h[..., :BINS]), max=1e2)
    ph = h[..., BINS:]
    spec = (mag * (torch.cos(ph) + 1j * torch.sin(ph))).transpose(1, 2)  # [B, bins, T]
    win = torch.hann_window(NFFT)
    return torch.istft(spec, NFFT, HOP, NFFT, win, center=True)  # [B, (T - 1) hop]


FB = torch.tensor(librosa.filters.mel(sr=SR, n_fft=NFFT, n_mels=M, htk=False, norm="slaney", dtype=np.float64))


def log_mel(y):
    s = torch.stft(y, NFFT, HOP, NFFT, torch.hann_window(NFFT), center=True, pad_mode="reflect", return_complex=True)
    mel = FB @ s.abs()  # [B, M, T]
    return torch.log(torch.clamp(mel, min=FLOOR)).transpose(1, 2)


def wn_conv(x, v, g, b, stride, pad):
    w = g.reshape(-1, 1, 1, 1) * v / v.reshape(v.shape[0], -1).norm(dim=1).reshape(-1, 1, 1, 1)
    return F.conv2d(x, w, b.reshape(-1), stride=stride, padding=pad)


def mpd_forward(p, period, y):
    # DiscriminatorP: fmap after each conv but the first, and the score map
    it = iter(p)
    x = y.unsqueeze(1)
    t = x.shape[-1]
    if t % period:
        x = F.pad(x, (0, period - t % period), "reflect")
    x = x.view(x.shape[0], 1, -1, period)
    fmap = []
    for i in range(len(MPD_CH)):
        x = F.leaky_relu(wn_conv(x, next(it), next(it), next(it), (3 if i < len(MPD_CH) - 1 else 1, 1), (2, 0)), 0.1)
        if i > 0:
            fmap.append(x)
    x = wn_conv(x, next(it), next(it), next(it), (1, 1), (1, 0))
    fmap.append(x)
    return x, fmap


def mrd_forward(p, n_fft, y):
    # DiscriminatorR: DC removal, 0.8 peak normalisation, complex STFT, bands
    it = iter(p)
    x = y - y.mean(dim=-1, keepdims=True)
    x = 0.8 * x / (x.abs().max(dim=-1, keepdim=True)[0] + 1e-9)
    s = torch.stft(x, n_fft, n_fft // 4, n_fft, torch.hann_window(n_fft), center=True, pad_mode="reflect", return_complex=True)
    s = torch.view_as_real(s).permute(0, 3, 2, 1)  # b f t c -> b c t f
    bins = n_fft // 2 + 1
    bands = [(int(lo * bins), int(hi * bins)) for lo, hi in BANDS]
    fmap, outs = [], []
    for lo, hi in bands:
        xb = s[..., lo:hi]
        for i in range(5):
            stride = (1, 1) if i in (0, 4) else (1, 2)
            pad = (1, 1) if i == 4 else (1, 4)
            xb = F.leaky_relu(wn_conv(xb, next(it), next(it), next(it), stride, pad), 0.1)
            if i > 0:
                fmap.append(xb)
        outs.append(xb)
    x = torch.cat(outs, dim=-1)
    x = wn_conv(x, next(it), next(it), next(it), (1, 1), (1, 1))
    fmap.append(x)
    return x, fmap


def split_disc(dp):
    per = 3 * (len(MPD_CH) + 1)
    res = 3 * (5 * len(BANDS) + 1)
    mpd = [dp[i * per:(i + 1) * per] for i in range(len(PERIODS))]
    off = per * len(PERIODS)
    mrd = [dp[off + i * res: off + (i + 1) * res] for i in range(len(RESOLUTIONS))]
    return mpd, mrd


def disc_loss(dp, real, fake):
    mpd, mrd = split_disc(dp)
    lm = sum(torch.mean(torch.clamp(1 - mpd_forward(q, per, real)[0], min=0)) + torch.mean(torch.clamp(1 + mpd_forward(q, per, fake)[0], min=0)) for q, per in zip(mpd, PERIODS)) / len(PERIODS)
    lr = sum(torch.mean(torch.clamp(1 - mrd_forward(q, n, real)[0], min=0)) + torch.mean(torch.clamp(1 + mrd_forward(q, n, fake)[0], min=0)) for q, n in zip(mrd, RESOLUTIONS)) / len(RESOLUTIONS)
    return lm + W_MRD * lr, lm, lr


def gen_loss(dp, real, fake, mel_target):
    mpd, mrd = split_disc(dp)
    mel = torch.mean(torch.abs(log_mel(fake) - mel_target))
    gm, fm_m, gr, fm_r = 0, 0, 0, 0
    for q, per in zip(mpd, PERIODS):
        _, rf = mpd_forward(q, per, real)
        s, gf = mpd_forward(q, per, fake)
        gm = gm + torch.mean(torch.clamp(1 - s, min=0))
        fm_m = fm_m + sum(torch.mean(torch.abs(r.detach() - g)) for r, g in zip(rf, gf))
    for q, n in zip(mrd, RESOLUTIONS):
        _, rf = mrd_forward(q, n, real)
        s, gf = mrd_forward(q, n, fake)
        gr = gr + torch.mean(torch.clamp(1 - s, min=0))
        fm_r = fm_r + sum(torch.mean(torch.abs(r.detach() - g)) for r, g in zip(rf, gf))
    gm, fm_m = gm / len(PERIODS), fm_m / len(PERIODS)
    gr, fm_r = gr / len(RESOLUTIONS), fm_r / len(RESOLUTIONS)
    total = gm + fm_m + W_MRD * (gr + fm_r) + W_MEL * mel
    return total, mel, gm, gr, fm_m, fm_r


def batch():
    mel = torch.zeros(B, T, M)
    real = torch.zeros(B, L)
    for b in range(B):
        for t in range(T):
            for m in range(M):
                mel[b, t, m] = math.sin(0.3 * t + 0.7 * m + b) - 2 + 0.1 * m
        for n in range(L):
            real[b, n] = 0.3 * math.sin(0.37 * n + b) + 0.1 * math.cos(1.1 * n + 0.5 * b)
    return mel, real


def stats(ps):
    out = []
    for p in ps:
        g = p.grad
        out += [g.sum().item(), (g * g).sum().item()]
    return out


def fmt(name, vals):
    return f"{name} := [?]f64{{{', '.join(repr(float(v)) for v in vals)}}}"


def main():
    gp = make(gen_shapes(), 0)
    dp = make(disc_shapes(), len(gen_shapes()), gains=True)
    mel, real = batch()
    opt_g = torch.optim.AdamW(gp, lr=LR, betas=(0.8, 0.9), eps=1e-8, weight_decay=0.01)
    opt_d = torch.optim.AdamW(dp, lr=LR, betas=(0.8, 0.9), eps=1e-8, weight_decay=0.01)

    with torch.no_grad():
        y0 = generator(gp, mel)
    first = {}
    train = []
    for step in range(STEPS):
        opt_d.zero_grad(set_to_none=True)
        with torch.no_grad():
            fake = generator(gp, mel)
        ld, lm, lr = disc_loss(dp, real, fake)
        ld.backward()
        if step == 0:
            first["disc"] = [ld.item(), lm.item(), lr.item()]
            first["disc_grads"] = stats(dp)
        opt_d.step()

        opt_g.zero_grad(set_to_none=True)
        fake = generator(gp, mel)
        lg = gen_loss(dp, real, fake, mel)
        lg[0].backward()
        if step == 0:
            first["gen"] = [x.item() for x in lg]
            first["gen_grads"] = stats(gp)
        opt_g.step()
        opt_d.zero_grad(set_to_none=True)
        train += [ld.item(), lg[0].item()]

    print(f"// {len(gp)} generator and {len(dp)} discriminator parameters")
    print(fmt("REF_VOCODER_AUDIO", [y0.sum().item(), (y0 * y0).sum().item(), y0[0, 0].item(), y0[1, L - 1].item()]))
    print(fmt("REF_VOCODER_DISC", first["disc"]))
    print(fmt("REF_VOCODER_GEN", first["gen"]))
    print(fmt("REF_VOCODER_DISC_GRADS", first["disc_grads"]))
    print(fmt("REF_VOCODER_GEN_GRADS", first["gen_grads"]))
    print(fmt("REF_VOCODER_TRAIN", train))


if __name__ == "__main__":
    main()
