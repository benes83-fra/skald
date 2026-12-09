"""Reference values for tests/acoustic_test.odin (development only).

A hand-written PyTorch copy of skald's acoustic model (skald/acoustic) with
wotan's parameter layouts: linear weights [in, out] and biases [1, out],
conv1d weights [out, in, kernel] with biases [1, out], embeddings [vocab, d],
layer-norm gamma/beta [1, d]. Post-LayerNorm FFT blocks with key-padding
masks, variance predictors, FastPitch-style pitch/energy embeddings, length
regulator, postnet without batch norm, and the RAD-TTS aligner (prior,
forward-sum CTC loss, monotonic alignment search, binarisation loss).

A tiny configuration without dropout gets closed-form weights in the order of
acoustic_parameters. The script prints, for a padded batch of two utterances:
the alignment prior against scipy's beta-binomial, the MAS durations, every
loss term, the gradient of every parameter (sum and sum of squares), and the
total losses of 40 Adam steps on that batch. It also checks MAS against a
brute-force search on random inputs.

With --speakers the model is the multi-speaker one: a speaker embedding of
SPK_DIM values per utterance, projected and added to the encoder output, and
conditional layer norms in the decoder (scale and shift from linear layers
of the embedding). The script then prints the REF_ACOUSTIC_SPK_* values (the
prior and MAS checks are left out).

With --adapt the multi-speaker model is adapted (skald/acoustic/adapt.odin):
both utterances take one trainable voice of SPK_DIM values (ones [B, 1] times
the voice), and in each adaptation mode only that mode's parameters train
(the rest have requires_grad off). The script prints, per mode, the gradients
of the trained parameters and the total losses of 40 Adam steps over them
(REF_ADAPT_*).

Run with plain `python` (torch 2.1.0, scipy) and paste the output into
tests/common/acoustic_parity.odin:

    python tools/ref/acoustic_ref.py
    python tools/ref/acoustic_ref.py --speakers
    python tools/ref/acoustic_ref.py --adapt
"""

import itertools
import math
import sys

import numpy as np
import scipy.stats
import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)

# tiny configuration (skald: ACOUSTIC_TINY in tests/common/acoustic_parity.odin)
D, H, FF, FFK, ENC, DEC = 8, 2, 16, 3, 1, 1
PF, PK = 8, 3
PN_LAYERS, PN_CH, PN_K = 2, 8, 3
M, A = 6, 4
TEMP = 0.1
VOCAB = 77
F0_MEAN, F0_STD, E_MEAN, E_STD = 180.0, 40.0, 2.0, 1.5
PITCH_OUTLIER_STD = 4.0  # voiced frames above F0_MEAN + 4 F0_STD are left out of the pitch targets
W = dict(mel=1.0, postnet=1.0, duration=1.0, pitch=1.0, energy=1.0, forward_sum=1.0, bin=0.5)
STEPS = 40
ADAPT = "--adapt" in sys.argv
SPEAKERS = "--speakers" in sys.argv or ADAPT
SPK_DIM = 3
VOICE = None  # the trainable voice of an adapted model, [1, SPK_DIM]

# the batch: symbol ids and frame counts per utterance
SYMS = [[8, 20, 1, 31, 45], [12, 1, 60]]
FRAMES = [12, 7]


def param_shapes():
    lin = lambda i, o: [(i, o), (1, o)]
    norm = lambda n: [(1, n), (1, n)]
    conv = lambda i, o, k: [(o, i, k), (1, o)]
    block = lin(D, D) * 4 + norm(D) + conv(D, FF, FFK) + conv(FF, D, 1) + norm(D)
    pred = conv(D, PF, PK) + norm(PF) + conv(PF, PF, PK) + norm(PF) + lin(PF, 1)
    shapes = [(VOCAB, D)]
    shapes += block * ENC
    shapes += pred  # duration
    shapes += pred + conv(1, D, 3)  # pitch + embedding
    shapes += pred + conv(1, D, 3)  # energy + embedding
    shapes += block * DEC
    shapes += lin(D, M)
    for i in range(PN_LAYERS):
        cin = M if i == 0 else PN_CH
        cout = M if i == PN_LAYERS - 1 else PN_CH
        shapes += conv(cin, cout, PN_K)
    shapes += conv(D, 2 * D, 3) + conv(2 * D, A, 1)
    shapes += conv(M, 2 * M, 3) + conv(2 * M, M, 1) + conv(M, A, 1)
    if SPEAKERS:
        shapes += lin(SPK_DIM, D)  # projection added to the encoder output
        shapes += lin(SPK_DIM, D) * 4 * DEC  # scale1, shift1, scale2, shift2 per decoder block
    return shapes


def make_params():
    ps = []
    for k, shape in enumerate(param_shapes()):
        n = int(np.prod(shape))
        i = torch.arange(n, dtype=torch.float64)
        v = 0.2 * torch.sin(0.7 * i + 1.3 * k + 0.1)
        ps.append(v.reshape(shape).clone().requires_grad_(True))
    return ps


def positional(S, d):
    pe = torch.zeros(S, d)
    for pos in range(S):
        for i in range(d):
            div = math.exp(-(2 * (i // 2)) * math.log(10000.0) / d)
            pe[pos, i] = math.sin(pos * div) if i % 2 == 0 else math.cos(pos * div)
    return pe


def layer_norm(x, g, b):
    mu = x.mean(-1, keepdim=True)
    var = ((x - mu) ** 2).mean(-1, keepdim=True)
    return (x - mu) / torch.sqrt(var + 1e-5) * g + b


def conv(x, w, b):  # x [B, T, Cin] channels-last, "same" padding
    k = w.shape[2]
    y = F.conv1d(x.transpose(1, 2), w, b.reshape(-1), padding=k // 2)
    return y.transpose(1, 2)


def attention(x, Wq, bq, Wk, bk, Wv, bv, Wo, bo, key_pad):
    B, S, _ = x.shape
    hd = D // H
    q = (x @ Wq + bq).reshape(B, S, H, hd).transpose(1, 2)
    k = (x @ Wk + bk).reshape(B, S, H, hd).transpose(1, 2)
    v = (x @ Wv + bv).reshape(B, S, H, hd).transpose(1, 2)
    s = q @ k.transpose(-1, -2) / math.sqrt(hd)
    s = s.masked_fill((key_pad == 0)[:, None, None, :], float("-inf"))
    a = torch.softmax(s, -1) @ v
    return a.transpose(1, 2).reshape(B, S, D) @ Wo + bo


def block(x, P, key_pad, cond=None):
    Wq, bq, Wk, bk, Wv, bv, Wo, bo, g1, b1, c1w, c1b, c2w, c2b, g2, b2 = P
    h = layer_norm(x + attention(x, Wq, bq, Wk, bk, Wv, bv, Wo, bo, key_pad), g1, b1)
    if cond is not None:  # conditional layer norm: [B, 1, D] scale and shift
        h = h * cond[0] + cond[1]
    f = conv(torch.relu(conv(h, c1w, c1b)), c2w, c2b)
    out = layer_norm(h + f, g2, b2)
    if cond is not None:
        out = out * cond[2] + cond[3]
    return out


def speaker_embeddings():  # [B, SPK_DIM], one per utterance of the batch
    return torch.tensor([[0.5 * math.cos(0.9 * j + 1.7 * b) for j in range(SPK_DIM)] for b in range(len(SYMS))])


def predictor(x, P):
    c1w, c1b, g1, b1, c2w, c2b, g2, b2, ow, ob = P
    h = layer_norm(torch.relu(conv(x, c1w, c1b)), g1, b1)
    h = layer_norm(torch.relu(conv(h, c2w, c2b)), g2, b2)
    return h @ ow + ob


def log_prior(T, S, w=1.0):
    n = S - 1
    lbeta = lambda a, b: math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    out = np.zeros((T, S))
    for t in range(T):
        a, b = w * (t + 1), w * (T - t)
        for k in range(S):
            lp = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) + lbeta(k + a, n - k + b) - lbeta(a, b)
            out[t, k] = math.log(math.exp(lp) + 1e-8)
    return out


def mas(log_attn):  # mas_width1 of RAD-TTS on log scores [T, S] -> durations
    T, S = log_attn.shape
    log_p = np.full((T, S), -np.inf)
    log_p[0, 0] = log_attn[0, 0]
    prev = np.zeros((T, S), dtype=np.int64)
    for i in range(1, T):
        for j in range(S):
            best, frm = log_p[i - 1, j], j
            if j >= 1 and log_p[i - 1, j - 1] >= best:
                best, frm = log_p[i - 1, j - 1], j - 1
            log_p[i, j] = log_attn[i, j] + best
            prev[i, j] = frm
    dur = np.zeros(S, dtype=np.int64)
    j = S - 1
    for i in range(T - 1, -1, -1):
        dur[j] += 1
        if i > 0:
            j = prev[i, j]
    return dur


def mas_brute(log_attn):
    T, S = log_attn.shape
    best, best_dur = -np.inf, None
    # durations >= 1 summing to T, all compositions
    for cuts in itertools.combinations(range(1, T), S - 1):
        bounds = (0,) + cuts + (T,)
        dur = [bounds[i + 1] - bounds[i] for i in range(S)]
        score, t = 0.0, 0
        for s, n in enumerate(dur):
            score += log_attn[t:t + n, s].sum()
            t += n
        if score > best:
            best, best_dur = score, dur
    return np.array(best_dur)


def batch():
    B, S, T = len(SYMS), max(map(len, SYMS)), max(FRAMES)
    ids = torch.zeros(B, S, dtype=torch.long)
    src_mask = torch.zeros(B, S)
    mel_mask = torch.zeros(B, T)
    mel = torch.zeros(B, T, M)
    f0 = torch.zeros(B, T)
    energy = torch.zeros(B, T)
    for b, (syms, n) in enumerate(zip(SYMS, FRAMES)):
        ids[b, :len(syms)] = torch.tensor(syms)
        src_mask[b, :len(syms)] = 1
        mel_mask[b, :n] = 1
        for t in range(n):
            for m in range(M):
                mel[b, t, m] = math.sin(0.3 * t + 0.7 * m + b) - 2 + 0.1 * m
            f0[b, t] = 0.0 if (t + b) % 4 == 3 else 150 + 10 * t + 20 * b
            if b == 0 and t == 2:
                f0[b, t] = 600.0  # a spurious pYIN frame, above the pitch outlier limit
            energy[b, t] = 1 + 0.5 * math.cos(0.4 * t + b)
    # the feature store holds float32 (skald/data)
    f32 = lambda x: x.float().double()
    return ids, src_mask, mel_mask, f32(mel), f32(f0), f32(energy)


def masked_mean(x, mask):  # x [B, T, C], mask [B, T]
    return (x * mask[..., None]).sum() / (mask.sum() * x.shape[-1])


def forward(P, data):
    ids, src_mask, mel_mask, mel, f0, energy = data
    B, S = ids.shape
    T = mel.shape[1]
    it = iter(P)
    take = lambda n: [next(it) for _ in range(n)]
    emb_w = next(it)
    enc = [take(16) for _ in range(ENC)]
    dur_p = take(10)
    pitch_p = take(10)
    pitch_e = take(2)
    energy_p = take(10)
    energy_e = take(2)
    dec = [take(16) for _ in range(DEC)]
    mel_w, mel_b = take(2)
    post = [take(2) for _ in range(PN_LAYERS)]
    k1w, k1b, k2w, k2b = take(4)
    q1w, q1b, q2w, q2b, q3w, q3b = take(6)
    if SPEAKERS:
        spk = speaker_embeddings() if VOICE is None else torch.ones(B, 1) @ VOICE
        proj_w, proj_b = take(2)
        conds = []
        for _ in range(DEC):
            ws = take(8)
            conds.append([(spk @ ws[2 * i] + ws[2 * i + 1])[:, None, :] for i in range(4)])
    else:
        conds = [None] * DEC

    emb = emb_w[ids]
    keys = conv(torch.relu(conv(emb, k1w, k1b)), k2w, k2b)
    q = torch.relu(conv(mel, q1w, q1b))
    q = torch.relu(conv(q, q2w, q2b))
    queries = conv(q, q3w, q3b)

    durs = torch.zeros(B, S, dtype=torch.long)
    fs_total, bin_sum, hard_total = 0.0, 0.0, 0
    for b in range(B):
        sb, tb = int(src_mask[b].sum()), int(mel_mask[b].sum())
        kb, qb = keys[b, :sb], queries[b, :tb]
        dist = ((qb[:, None, :] - kb[None, :, :]) ** 2).sum(-1)
        attn = torch.log_softmax(-TEMP * dist, -1) + torch.tensor(log_prior(tb, sb))
        padded = F.pad(attn, (1, 0), value=-1.0)
        lp = torch.log_softmax(padded, -1)
        fs = F.ctc_loss(lp[:, None, :], torch.arange(1, sb + 1)[None], [tb], [sb], blank=0, reduction="mean")
        fs_total = fs_total + fs
        soft = torch.log_softmax(attn, -1)
        d = mas(soft.detach().numpy())
        durs[b, :sb] = torch.tensor(d)
        hard = torch.zeros(tb, sb)
        t0 = 0
        for s in range(sb):
            hard[t0:t0 + d[s], s] = 1
            t0 += d[s]
        bin_sum = bin_sum + (soft * hard).sum()
        hard_total += tb
    fs_loss = fs_total / B
    bin_loss = -bin_sum / hard_total

    log_dur = torch.zeros(B, S, 1)
    pitch_t = torch.zeros(B, S, 1)
    energy_t = torch.zeros(B, S, 1)
    for b in range(B):
        t0 = 0
        for s in range(int(src_mask[b].sum())):
            n = int(durs[b, s])
            fr = f0[b, t0:t0 + n]
            voiced = fr[(fr > 0) & (fr <= F0_MEAN + PITCH_OUTLIER_STD * F0_STD)]
            log_dur[b, s, 0] = math.log(1 + n)
            pitch_t[b, s, 0] = (voiced.mean() - F0_MEAN) / F0_STD if len(voiced) else 0.0
            energy_t[b, s, 0] = (energy[b, t0:t0 + n].mean() - E_MEAN) / E_STD if n else 0.0
            t0 += n

    x = emb + positional(S, D)
    for P_ in enc:
        x = block(x, P_, src_mask)
    if SPEAKERS:
        x = x + (spk @ proj_w + proj_b)[:, None, :]
    dur_pred = predictor(x, dur_p)
    pitch_pred = predictor(x, pitch_p)
    x = x + conv(pitch_t, *pitch_e)
    energy_pred = predictor(x, energy_p)
    x = x + conv(energy_t, *energy_e)

    y = torch.zeros(B, T, D)
    for b in range(B):
        rep = torch.repeat_interleave(x[b], durs[b], dim=0)
        y[b, :rep.shape[0]] = rep[:T]
    y = y + positional(T, D)
    for P_, c in zip(dec, conds):
        y = block(y, P_, mel_mask, c)
    mel_pred = y @ mel_w + mel_b
    h = mel_pred
    for i, (w, bb) in enumerate(post):
        h = conv(h, w, bb)
        if i < PN_LAYERS - 1:
            h = torch.tanh(h)
    post_pred = mel_pred + h

    L = {}
    L["mel"] = masked_mean((mel_pred - mel).abs(), mel_mask)
    L["postnet"] = masked_mean((post_pred - mel).abs(), mel_mask)
    L["duration"] = masked_mean((dur_pred - log_dur) ** 2, src_mask)
    L["pitch"] = masked_mean((pitch_pred - pitch_t) ** 2, src_mask)
    L["energy"] = masked_mean((energy_pred - energy_t) ** 2, src_mask)
    L["forward_sum"] = fs_loss
    L["bin"] = bin_loss
    total = sum(W[k] * v for k, v in L.items())
    return total, L, durs


def fmt(vals):
    return "{" + ", ".join(repr(float(v)) for v in vals) + "}"


def main():
    if ADAPT:
        main_adapt()
        return
    if SPEAKERS:
        main_speakers()
        return
    # prior against scipy's beta-binomial
    worst = 0.0
    for T, S in [(12, 5), (7, 3), (40, 9), (5, 5)]:
        ours = log_prior(T, S)
        for t in range(T):
            pmf = scipy.stats.betabinom.pmf(np.arange(S), S - 1, t + 1, T - t)
            worst = max(worst, np.abs(ours[t] - np.log(pmf + 1e-8)).max())
    print(f"// prior vs scipy.stats.betabinom: max log difference {worst:.2e}")
    print(f"REF_PRIOR_12_5 := [?]f64{fmt(log_prior(12, 5).reshape(-1))}")

    # MAS against brute force on random inputs
    rng = np.random.default_rng(3)
    cases = []
    for T, S in [(6, 3), (8, 4), (9, 5), (7, 7), (10, 2)]:
        la = np.log(rng.dirichlet(np.ones(S), size=T))
        d1, d2 = mas(la), mas_brute(la)
        assert (d1 == d2).all(), (d1, d2)
        cases.append((T, S, la, d1))
    print("// MAS equals a brute-force search over all monotonic paths on these cases")
    print(f"REF_MAS_SCORES := [?]f64{fmt(np.concatenate([c[2].reshape(-1) for c in cases]))}")
    print(f"REF_MAS_DURATIONS := [?]int{{{', '.join(str(int(v)) for c in cases for v in c[3])}}}")

    data = batch()
    P = make_params()
    total, L, durs = forward(P, data)
    total.backward()
    print(f"// {len(P)} parameters")
    print(f"REF_ACOUSTIC_DURATIONS := [?]int{{{', '.join(str(int(v)) for v in durs.reshape(-1))}}}")
    print(f"REF_ACOUSTIC_LOSSES := [?]f64{fmt([L[k].item() for k in ['mel', 'postnet', 'duration', 'pitch', 'energy', 'forward_sum', 'bin']] + [total.item()])}")
    grads = []
    for p in P:
        grads += [p.grad.sum().item(), (p.grad ** 2).sum().item()]
    print(f"REF_ACOUSTIC_GRADS := [?]f64{fmt(grads)}")

    P = make_params()
    opt = torch.optim.Adam(P, lr=0.01)
    losses = []
    for _ in range(STEPS):
        opt.zero_grad()
        total, _, _ = forward(P, data)
        total.backward()
        losses.append(total.item())
        opt.step()
    print(f"REF_ACOUSTIC_TRAIN := [?]f64{fmt(losses)}")


def main_speakers():
    data = batch()
    P = make_params()
    total, L, durs = forward(P, data)
    total.backward()
    print(f"// multi-speaker: {len(P)} parameters, speaker embeddings {fmt(speaker_embeddings().reshape(-1))}")
    print(f"REF_ACOUSTIC_SPK_DURATIONS := [?]int{{{', '.join(str(int(v)) for v in durs.reshape(-1))}}}")
    print(f"REF_ACOUSTIC_SPK_LOSSES := [?]f64{fmt([L[k].item() for k in ['mel', 'postnet', 'duration', 'pitch', 'energy', 'forward_sum', 'bin']] + [total.item()])}")
    grads = []
    for p in P:
        grads += [p.grad.sum().item(), (p.grad ** 2).sum().item()]
    print(f"REF_ACOUSTIC_SPK_GRADS := [?]f64{fmt(grads)}")
    P = make_params()
    opt = torch.optim.Adam(P, lr=0.01)
    losses = []
    for _ in range(STEPS):
        opt.zero_grad()
        total, _, _ = forward(P, data)
        total.backward()
        losses.append(total.item())
        opt.step()
    print(f"REF_ACOUSTIC_SPK_TRAIN := [?]f64{fmt(losses)}")


def adapt_groups():
    """Index ranges of the parameter list (param_shapes order) per part."""
    n_block, n_pred = 16, 10
    at = 1 + n_block * ENC + 3 * n_pred + 2 * 2
    dec = list(range(at, at + n_block * DEC))
    at += n_block * DEC
    out = list(range(at, at + 2 + 2 * PN_LAYERS))  # mel output layer and postnet
    at += 2 + 2 * PN_LAYERS + 10  # past the aligner
    spk = list(range(at, at + 2 + 8 * DEC))  # projection and conditional layer norms
    assert at + 2 + 8 * DEC == len(param_shapes())
    return {"embedding": [], "cln": spk, "decoder": dec + out + spk}


def main_adapt():
    global VOICE
    data = batch()
    for mode, idx in adapt_groups().items():
        P = make_params()
        VOICE = torch.tensor([[0.5 * math.cos(0.9 * j + 0.4) for j in range(SPK_DIM)]], requires_grad=True)
        for k, p in enumerate(P):
            p.requires_grad_(k in idx)
        trained = [P[k] for k in idx] + [VOICE]
        total, _, _ = forward(P, data)
        total.backward()
        grads = []
        for p in trained:
            grads += [p.grad.sum().item(), (p.grad ** 2).sum().item()]
        name = mode.upper()
        print(f"// --adapt {mode}: {len(trained)} trained parameters (the voice last), total loss {total.item()!r}")
        print(f"REF_ADAPT_{name}_GRADS := [?]f64{fmt(grads)}")
        P = make_params()
        VOICE = torch.tensor([[0.5 * math.cos(0.9 * j + 0.4) for j in range(SPK_DIM)]], requires_grad=True)
        for k, p in enumerate(P):
            p.requires_grad_(k in idx)
        trained = [P[k] for k in idx] + [VOICE]
        opt = torch.optim.Adam(trained, lr=0.01)
        losses = []
        for _ in range(STEPS):
            opt.zero_grad()
            total, _, _ = forward(P, data)
            total.backward()
            losses.append(total.item())
            opt.step()
        print(f"REF_ADAPT_{name}_TRAIN := [?]f64{fmt(losses)}")


if __name__ == "__main__":
    main()
