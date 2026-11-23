"""Reference values for tests/training_test.odin (development only).

A 3 -> 4 -> 2 MLP with tanh, MSE loss and Adam (lr 0.05), three steps in
float64 with torch. Weights, biases, inputs and targets are closed-form, so the
Odin test builds the same model without sharing a random generator. wotan
stores a linear layer's weights as [in, out]; torch's nn.Linear as [out, in].

Run with plain `python` (torch 2.1.0) and paste the output into the test:

    python tools/ref/mlp_step.py
"""

import math

import torch

torch.set_default_dtype(torch.float64)

IN, HID, OUT, N, STEPS, LR = 3, 4, 2, 5, 3, 0.05

w1 = torch.tensor([[0.3 * math.sin(1 + i + 2 * j) for j in range(HID)] for i in range(IN)])
b1 = torch.tensor([0.05 * j for j in range(HID)])
w2 = torch.tensor([[0.4 * math.cos(i - j) for j in range(OUT)] for i in range(HID)])
b2 = torch.tensor([0.1, -0.1])
x = torch.tensor([[0.8 * math.sin(3 * n + k) for k in range(IN)] for n in range(N)])
y = torch.tensor([[0.5 * math.cos(n + 2 * m) for m in range(OUT)] for n in range(N)])

l1, l2 = torch.nn.Linear(IN, HID), torch.nn.Linear(HID, OUT)
with torch.no_grad():
    l1.weight.copy_(w1.T)
    l1.bias.copy_(b1)
    l2.weight.copy_(w2.T)
    l2.bias.copy_(b2)
params = [l1.weight, l1.bias, l2.weight, l2.bias]
opt = torch.optim.Adam(params, lr=LR)

losses = []
for _ in range(STEPS):
    opt.zero_grad()
    loss = torch.nn.functional.mse_loss(l2(torch.tanh(l1(x))), y)
    loss.backward()
    losses.append(loss.item())
    opt.step()


def odin(name, values):
    body = ", ".join(repr(float(v)) for v in values)
    print(f"{name} := [?]f64{{{body}}}")


odin("REF_LOSSES", losses)
# final parameters in wotan's layout: W1 [in, out], b1, W2 [in, out], b2
odin("REF_W1", l1.weight.detach().T.flatten().tolist())
odin("REF_B1", l1.bias.detach().tolist())
odin("REF_W2", l2.weight.detach().T.flatten().tolist())
odin("REF_B2", l2.bias.detach().tolist())
