# wotan ticket: the GPU embedding backward pass is not bit-reproducible

Reported from skald (S6, acoustic model training), 2026-11-24. wotan commit d676085.

## Summary

On the GPU, the same forward and backward pass through `nn.embedding_layer_forward` gives slightly different weight gradients from run to run. This happens when an id occurs at several positions whose incoming gradients differ. With identical gradients per id it does not show, which is why plain tests pass.

The likely cause is the kernel itself. `gpu/kernels.odin` lists `Scatter_Add_Rows` as "embedding backward (atomic adds)", and atomic floating-point additions complete in an order the GPU chooses, so the rounding of each sum varies.

## Why it matters for skald

skald's S6 acceptance requires a training run restarted from a checkpoint to repeat the uninterrupted loss curve exactly. On the CPU it does: the acoustic model's resume test ends bit-identical. On the GPU, two fresh, identical runs of the acoustic model on LJSpeech already drift apart in the first 100 steps:

| step | run A loss | run B loss |
|---|---|---|
| 100 | 20.774646 | 20.774211 |
| 200 | 13.236659 | 13.252131 |
| 300 | 10.441564 | 10.456806 |
| 400 | 9.195501 | 9.220484 |

The G2P transformer (S3) is affected the same way: in its 150-step parity run on the GPU, 54 of 150 losses differ between two identical runs.

The skald acoustic model needs this fixed (or worked around) before its multi-day training run.

## Reproduction (wotan only)

Save this as `emb_repro/main.odin` and run it from the wotan repository root:

```
odin run emb_repro -o:speed -collection:wotan=wotan
```

```odin
// The GPU embedding backward pass is not bit-reproducible: the same forward
// and backward twice give different weight gradients when an id occurs at
// several positions with different incoming gradients.
package emb_repro

import gpu "wotan:gpu"
import l "wotan:linalg"
import nn "wotan:nn"
import t "wotan:tensor"
import "core:fmt"
import "core:math"

main :: proc() {
	if !gpu.init() {fmt.println("no GPU"); return}
	B, S, V, D := 8, 80, 77, 256
	emb := nn.embedding_layer_new(V, D)
	ids := t.tensor_new(l.matrix_new(f64, B, S), false)
	ids.shape = {B, S, 1, 1}
	for &v, i in ids.data.data {v = f64((i * 7) % V)} // every id about 8 times
	w := t.tensor_new(l.matrix_new(f64, 1, B * S * D), false)
	w.shape = {B, S, D, 1}
	for &v, i in w.data.data {v = math.cos(0.01 * f64(i))} // a different gradient at every position
	gpu.to_device([]^t.Tensor{emb.weight, ids, w})
	grads: [2][]f64
	for run in 0 ..< 2 {
		scope: t.Graph_Scope
		t.graph_begin(&scope)
		t.tensor_zero_grad(emb.weight)
		loss := t.tensor_mean(t.tensor_mul(nn.embedding_layer_forward(&emb, ids), w))
		t.tensor_backward(loss)
		g := t.tensor_grad_values(emb.weight)
		grads[run] = make([]f64, len(g))
		copy(grads[run], g)
		t.graph_end(&scope)
		t.graph_scope_destroy(&scope)
	}
	differ, worst := 0, 0.0
	for v, i in grads[0] {
		if v != grads[1][i] {
			differ += 1
			worst = max(worst, abs(v - grads[1][i]) / max(abs(v), 1e-30))
		}
	}
	fmt.printfln("%d of %d weight-gradient values differ between two identical runs (largest relative difference %.1e)", differ, len(grads[0]), worst)
}
```

Output on the RTX 3060 Laptop GPU (two runs of the program):

```
2689 of 19712 weight-gradient values differ between two identical runs (largest relative difference 6.1e-03)
2682 of 19712 weight-gradient values differ between two identical runs (largest relative difference 2.1e-02)
```

The large relative differences are on values near zero.

## Every op skald's acoustic model uses, checked the same way

Each op was run forward and backward twice on the GPU at the model's sizes (batch 8, 600 frames, width 256), and the loss and every gradient were compared bitwise:

- **Identical on both runs:**
  - linear;
  - conv1d (kernel 9, 256 → 1024, and kernel 1);
  - layer norm;
  - self-attention with key padding, causal attention with key padding, and cross-attention with key padding;
  - embedding when every occurrence of an id gets the same gradient;
  - masked mean, mean, log-softmax, cross-entropy, CTC;
  - tanh, ReLU, scale, add;
  - dropout with counter masks (with the generator reseeded);
  - `tensor_index_select_time`;
  - `tensor_length_regulate` of a parameter.
- **Different between runs:** embedding with varied gradients, alone (14 % of gradient values), after scaling and positional encoding, or followed by `tensor_length_regulate`.

So the embedding backward is the only order-dependent op found.

## What skald would need

The embedding backward on the GPU to give the same result every run. For example:
- gather per vocabulary row (each output row sums its positions in a fixed order), as `tensor_index_select_time`'s backward does with an inverse index map built on the CPU;
- or a sort-then-segment-sum.

A test like the reproduction above, with differing gradients per occurrence, would guard it.
