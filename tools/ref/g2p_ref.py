"""Reference values for tests/g2p_test.odin (development only).

A hand-written PyTorch copy of skald's G2P transformer (skald/text/g2p.odin)
with wotan's parameter layouts: linear weights [in, out] and biases
[1, out], embeddings [vocab, d], layer-norm gamma/beta [1, d]; post-LayerNorm
blocks, exact GELU, sinusoidal positions, key-padding masks in the encoder and
the cross-attention, causal decoder self-attention. A tiny configuration
(d_model 8, 2 heads, d_ff 16, 2 + 2 layers, no dropout) gets closed-form
weights in the order of g2p_parameters; the test prints the loss of a padded
batch, the gradient of every parameter (sum and sum of squares), the losses
of 150 Adam steps on that batch, and the greedy predictions afterwards.

Run with plain `python` (torch 2.1.0) and paste the output into tests/g2p_test.odin:

    python tools/ref/g2p_ref.py
"""

import math

import torch

torch.set_default_dtype(torch.float64)

D, H, FF, ENC, DEC = 8, 2, 16, 2, 2
GRAPHEMES = "'-.abcdefghijklmnopqrstuvwxyz"
SRC_VOCAB = 2 + len(GRAPHEMES)
ARPA = [v + s for v in "AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split() for s in "012"] + "B CH D DH F G HH JH K L M N NG P R S SH T TH V W Y Z ZH".split()
TGT_VOCAB = 3 + len(ARPA)
MAX_LEN = 40
BOS, EOS = 1, 2
STEPS = 150

WORDS = ["cat", "hello", "a"]
PRONS = [["K", "AE1", "T"], ["HH", "AH0", "L", "OW1"], ["AH0"]]


def param_shapes():
    shapes = [(SRC_VOCAB, D), (TGT_VOCAB, D)]
    lin = lambda i, o: [(i, o), (1, o)]
    norm = [(1, D), (1, D)]
    for _ in range(ENC):
        shapes += lin(D, D) * 4 + lin(D, FF) + lin(FF, D) + norm * 2
    for _ in range(DEC):
        shapes += lin(D, D) * 8 + lin(D, FF) + lin(FF, D) + norm * 3
    shapes += lin(D, TGT_VOCAB)
    return shapes


def make_params():
    ps = []
    for k, shape in enumerate(param_shapes()):
        n = shape[0] * shape[1]
        i = torch.arange(n, dtype=torch.float64)
        v = 0.2 * torch.sin(0.7 * i + 1.3 * k + 0.1)
        ps.append(v.reshape(shape).clone().requires_grad_(True))
    return ps


def positional(S):
    pe = torch.zeros(S, D)
    for pos in range(S):
        for i in range(D):
            div = math.exp(-(2 * (i // 2)) * math.log(10000.0) / D)
            pe[pos, i] = math.sin(pos * div) if i % 2 == 0 else math.cos(pos * div)
    return pe


def layer_norm(x, g, b):
    mu = x.mean(-1, keepdim=True)
    var = ((x - mu) ** 2).mean(-1, keepdim=True)
    return (x - mu) / torch.sqrt(var + 1e-5) * g + b


def attention(xq, xkv, W, key_pad, causal):
    Wq, bq, Wk, bk, Wv, bv, Wo, bo = W
    B, Sq, _ = xq.shape
    Sk = xkv.shape[1]
    hd = D // H
    q = (xq @ Wq + bq).reshape(B, Sq, H, hd).transpose(1, 2)
    k = (xkv @ Wk + bk).reshape(B, Sk, H, hd).transpose(1, 2)
    v = (xkv @ Wv + bv).reshape(B, Sk, H, hd).transpose(1, 2)
    s = q @ k.transpose(-1, -2) / math.sqrt(hd)
    hidden = torch.zeros(B, 1, Sq, Sk, dtype=torch.bool)
    if key_pad is not None:
        hidden |= (key_pad == 0)[:, None, None, :]
    if causal:
        hidden |= torch.triu(torch.ones(Sq, Sk, dtype=torch.bool), 1)[None, None]
    s = s.masked_fill(hidden, -1e9)
    a = torch.softmax(s, -1) @ v
    return a.transpose(1, 2).reshape(B, Sq, D) @ Wo + bo


def ffn(x, W):
    W1, b1, W2, b2 = W
    return torch.nn.functional.gelu(x @ W1 + b1) @ W2 + b2


def forward(ps, src, src_mask, tgt_in):
    it = iter(ps)
    nxt = lambda n: [next(it) for _ in range(n)]
    E_src, E_tgt = nxt(2)
    pe = positional(MAX_LEN + 2)
    x = E_src[src] * math.sqrt(D) + pe[: src.shape[1]]
    for _ in range(ENC):
        attn, ff, n1, n2 = nxt(8), nxt(4), nxt(2), nxt(2)
        x = layer_norm(x + attention(x, x, attn, src_mask, False), *n1)
        x = layer_norm(x + ffn(x, ff), *n2)
    mem = x
    y = E_tgt[tgt_in] * math.sqrt(D) + pe[: tgt_in.shape[1]]
    for _ in range(DEC):
        sa, ca, ff, n1, n2, n3 = nxt(8), nxt(8), nxt(4), nxt(2), nxt(2), nxt(2)
        y = layer_norm(y + attention(y, y, sa, None, True), *n1)
        y = layer_norm(y + attention(y, mem, ca, src_mask, False), *n2)
        y = layer_norm(y + ffn(y, ff), *n3)
    Wout, bout = nxt(2)
    return y @ Wout + bout


def src_batch(words):
    S = max(len(w) for w in words)
    src = torch.zeros(len(words), S, dtype=torch.long)
    mask = torch.zeros(len(words), S)
    for b, w in enumerate(words):
        for j, c in enumerate(w):
            src[b, j] = 2 + GRAPHEMES.index(c)
            mask[b, j] = 1
    return src, mask


def main():
    ps = make_params()
    src, src_mask = src_batch(WORDS)
    T = max(len(p) for p in PRONS) + 1
    tgt_in = torch.zeros(len(WORDS), T, dtype=torch.long)
    pos, targets = [], []
    for b, p in enumerate(PRONS):
        ids = [3 + ARPA.index(x) for x in p]
        tgt_in[b, 0] = BOS
        tgt_in[b, 1 : len(ids) + 1] = torch.tensor(ids)
        for j in range(len(ids) + 1):
            pos.append((b, j))
            targets.append(ids[j] if j < len(ids) else EOS)
    logits = forward(ps, src, src_mask, tgt_in)
    sel = torch.stack([logits[b, j] for b, j in pos])
    loss = torch.nn.functional.cross_entropy(sel, torch.tensor(targets))
    loss.backward()
    print(f"REF_G2P_LOSS :: {loss.item()!r}")
    vals = []
    for p in ps:
        vals += [p.grad.sum().item(), (p.grad**2).sum().item()]
    print(f"// per parameter in g2p_parameters order: sum of the gradient, sum of its squares ({len(ps)} parameters)")
    print(f"REF_G2P_GRADS := [?]f64{{{', '.join(repr(v) for v in vals)}}}")

    # STEPS Adam steps (lr 0.01, no clipping) on the batch, then greedy decoding
    opt = torch.optim.Adam(ps, lr=0.01)
    losses = []
    for _ in range(STEPS):
        opt.zero_grad()
        lg = forward(ps, src, src_mask, tgt_in)
        l = torch.nn.functional.cross_entropy(torch.stack([lg[b, j] for b, j in pos]), torch.tensor(targets))
        l.backward()
        losses.append(l.item())
        opt.step()
    print(f"// losses of the {STEPS} Adam steps (lr 0.01)")
    print(f"REF_G2P_TRAIN_LOSSES := [?]f64{{{', '.join(repr(v) for v in losses)}}}")
    with torch.no_grad():
        preds = []
        for w in ["cat", "hello", "a", "zebra"]:
            s, m = src_batch([w])
            seq = []
            for _ in range(MAX_LEN):
                t_in = torch.tensor([[BOS] + [3 + x for x in seq]])
                lg = forward(ps, s, m, t_in)[0, -1]
                best = EOS
                for k in range(3, TGT_VOCAB):
                    if lg[k] > lg[best]:
                        best = k
                if best == EOS:
                    break
                seq.append(best - 3)
            preds.append(seq)
    print(f"// greedy predictions (ARPAbet ids) after the {STEPS} steps: cat, hello, a, zebra")
    for w, p in zip(["CAT", "HELLO", "A", "ZEBRA"], preds):
        print(f"REF_G2P_PRED_{w} := [?]u8{{{', '.join(str(x) for x in p)}}}")


if __name__ == "__main__":
    main()
