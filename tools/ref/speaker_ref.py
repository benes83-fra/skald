"""Reference values for tests/speaker_test.odin (development only).

1. A PyTorch copy of skald's speaker encoder (skald/speaker) at a tiny size,
   written from Real-Time-Voice-Cloning (CorentinJ, encoder/model.py): a
   3-layer torch.nn.LSTM, the last hidden state through nn.Linear, ReLU and
   division by the norm + 1e-5; the GE2E softmax loss with inclusive and
   exclusive centroids, similarity scale 10 and offset -5; Adam; after the
   backward pass the similarity parameters' gradients times 0.01, then
   clip_grad_norm_(3). wotan's layouts: LSTM w_ih [in, 4H], w_hh [H, 4H] and
   one bias [1, 4H], linear weight [in, out] and bias [1, out]. wotan's LSTM
   has one bias where torch has b_ih and b_hh, so the copy holds b_hh at 0
   (frozen) and b_ih is the bias.

   Closed-form weights from an integer hash (parameter k, element i of
   wotan's layout: a (2 u - 1), u = ((i 2654435761 + k 40503 + 12345) mod
   2^32) / 2^32; a = 1 for the LSTM, 2 for the linear weight, 0.1 for its
   bias; the similarity scale and offset 10 and -5)
   and a closed-form batch. Printed: the embeddings before training, the
   first loss, every gradient (sum, sum of squares) of the first step, and
   the loss and gradient norm of STEPS steps.

2. The equal error rate of closed-form scores (with ties) from
   sklearn.metrics.roc_curve, interpolated where 1 - TPR crosses FPR.

3. The encoder's features of a closed-form 16 kHz signal through librosa:
   effects.trim (top_db 40, frame 512, hop 160), the RMS scaled to -30 dBFS,
   feature.melspectrogram (n_fft 512, win 400, hop 160, centred, reflect
   padding, magnitude, 40 Slaney bands, a float64 filterbank), natural log
   floored at 1e-5.

Run with plain `python` (torch 2.1.0, librosa, sklearn) and paste the output
into tests/common/speaker_parity.odin:

    python tools/ref/speaker_ref.py
"""

import math

import librosa
import numpy as np
import torch
from sklearn.metrics import roc_curve

torch.set_default_dtype(torch.float64)

# tiny configuration (skald: SPEAKER_TINY in tests/common/speaker_parity.odin)
MELS, H, LAYERS, E, T = 5, 6, 3, 4, 7
N, M = 3, 4
B = N * M
STEPS = 5
LR = 1e-3


def closed(shape, k, amp=1.0):
    n = int(np.prod(shape))
    return torch.tensor([amp * (2 * ((i * 2654435761 + k * 40503 + 12345) % 2**32) / 2**32 - 1) for i in range(n)]).reshape(shape)


lstm = torch.nn.LSTM(MELS, H, num_layers=LAYERS, batch_first=True)
linear = torch.nn.Linear(H, E)
sim_w = torch.nn.Parameter(torch.tensor([10.0]))
sim_b = torch.nn.Parameter(torch.tensor([-5.0]))
k = 0
with torch.no_grad():
    for layer in range(LAYERS):
        cin = MELS if layer == 0 else H
        getattr(lstm, f"weight_ih_l{layer}").copy_(closed((cin, 4 * H), k).T)
        getattr(lstm, f"weight_hh_l{layer}").copy_(closed((H, 4 * H), k + 1).T)
        getattr(lstm, f"bias_ih_l{layer}").copy_(closed((1, 4 * H), k + 2)[0])
        getattr(lstm, f"bias_hh_l{layer}").zero_()
        getattr(lstm, f"bias_hh_l{layer}").requires_grad_(False)
        k += 3
    linear.weight.copy_(closed((H, E), k, 2.0).T)
    linear.bias.copy_(closed((1, E), k + 1, 0.1)[0])

x = torch.tensor(
    [
        [[math.sin(0.3 * t + 0.7 * m + 1.1 * (b // M) + 0.37 * (b % M)) + 0.5 * math.cos(0.9 * t * (b // M + 1) + m) for m in range(MELS)] for t in range(T)]
        for b in range(B)
    ]
)


def embed(x):
    _, (h, _) = lstm(x)
    raw = torch.relu(linear(h[-1]))
    return raw / (torch.norm(raw, dim=1, keepdim=True) + 1e-5)


def ge2e(emb):
    e = emb.reshape(N, M, E)
    incl = torch.mean(e, dim=1, keepdim=True)
    incl = incl / (torch.norm(incl, dim=2, keepdim=True) + 1e-5)
    excl = (torch.sum(e, dim=1, keepdim=True) - e) / (M - 1)
    excl = excl / (torch.norm(excl, dim=2, keepdim=True) + 1e-5)
    sim = torch.zeros(N, M, N)
    mask = 1 - torch.eye(N)
    for j in range(N):
        idx = torch.where(mask[j])[0]
        sim[idx, :, j] = (e[idx] * incl[j]).sum(dim=2)
        sim[j, :, j] = (e[j] * excl[j]).sum(dim=1)
    sim = sim * sim_w + sim_b
    target = torch.arange(N).repeat_interleave(M)
    return torch.nn.functional.cross_entropy(sim.reshape(B, N), target)


def wotan_order_grads():
    """(sum, sum of squares) of each gradient in encoder_parameters order."""
    out = []
    for layer in range(LAYERS):
        gih = getattr(lstm, f"weight_ih_l{layer}").grad
        ghh = getattr(lstm, f"weight_hh_l{layer}").grad
        gb = getattr(lstm, f"bias_ih_l{layer}").grad
        for g in (gih, ghh, gb):
            out += [g.sum().item(), (g * g).sum().item()]
    for g in (linear.weight.grad, linear.bias.grad, sim_w.grad, sim_b.grad):
        out += [g.sum().item(), (g * g).sum().item()]
    return out


params = [p for p in lstm.parameters() if p.requires_grad] + list(linear.parameters()) + [sim_w, sim_b]
opt = torch.optim.Adam(params, lr=LR)
with torch.no_grad():
    e0 = embed(x)
emb_stats = [e0.sum().item(), (e0 * e0).sum().item(), e0[0, 0].item(), e0[-1, -1].item()]
train = []
first_loss, grads = None, None
for step in range(STEPS):
    opt.zero_grad()
    loss = ge2e(embed(x))
    loss.backward()
    sim_w.grad *= 0.01
    sim_b.grad *= 0.01
    if step == 0:
        first_loss = loss.item()
        grads = wotan_order_grads()
    norm = torch.nn.utils.clip_grad_norm_(params, 3, norm_type=2)
    opt.step()
    train += [loss.item(), norm.item()]


def odin(name, xs):
    print(f"{name} := [?]f64{{{', '.join(repr(float(v)) for v in xs)}}}")


print("// python tools/ref/speaker_ref.py (torch 2.1.0, librosa, sklearn; float64)")
odin("REF_SPEAKER_EMBED", emb_stats)
odin("REF_SPEAKER_LOSS", [first_loss])
odin("REF_SPEAKER_GRADS", grads)
odin("REF_SPEAKER_TRAIN", train)

# 2. equal error rate
same = [0.9 - 0.05 * (i % 7) + 0.01 * math.sin(i) for i in range(40)]
other = [0.3 + 0.4 * math.sin(1.7 * i) for i in range(60)]
other[5] = same[3]  # a tie across the classes
y = np.r_[np.ones(len(same)), np.zeros(len(other))]
s = np.r_[same, other]
fpr, tpr, thr = roc_curve(y, s, drop_intermediate=False)
fnr = 1 - tpr
i = int(np.argmax(fnr <= fpr))
d0, d1 = fnr[i - 1] - fpr[i - 1], fnr[i] - fpr[i]
a = d0 / (d0 - d1)
rate = fpr[i - 1] + a * (fpr[i] - fpr[i - 1])
threshold = thr[i] if np.isinf(thr[i - 1]) else thr[i - 1] + a * (thr[i] - thr[i - 1])
odin("REF_SPEAKER_EER", [rate, threshold])

# 3. features
SR = 16000
n = np.arange(SR)
sig = np.zeros(SR + 4000)
sig[2000 : 2000 + SR] = 0.3 * np.sin(2 * np.pi * 220 * n / SR) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * n / SR)) + 0.05 * np.sin(
    2 * np.pi * 1700 * n / SR
)
sig[:2000] = 1e-4 * np.sin(0.01 * np.arange(2000))
y_t, (lo, hi) = librosa.effects.trim(sig, top_db=40, frame_length=512, hop_length=160)
y_t = y_t * (10 ** (-30 / 20) / np.sqrt(np.mean(y_t**2)))
mel = librosa.feature.melspectrogram(
    y=y_t, sr=SR, n_fft=512, hop_length=160, win_length=400, center=True, pad_mode="reflect", power=1, n_mels=40, norm="slaney", htk=False, dtype=np.float64
)
logmel = np.log(np.maximum(mel, 1e-5)).T
print(f"REF_SPEAKER_TRIM :: [2]int{{{lo}, {hi}}}")
odin("REF_SPEAKER_MEL_STATS", [logmel.shape[0], logmel.sum(), (logmel * logmel).sum(), logmel[0, 0], logmel[-1, -1], logmel[10, 7]])
