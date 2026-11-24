# wotan ticket: GPU LSTM training step loses the device when it runs longer than about 2 s

Reported from skald (S5 throughput gate), 2026-11-24. wotan commit 63f627d.

**Resolved** in wotan d676085, which skald now uses. GPU LSTM, GRU and RNN passes run in blocks of time steps, each submitted on its own; the values do not depend on the blocks. `gpu.set_recurrent_steps(n)` fixes the steps per launch, for comparisons.

Checked in skald with wotan d676085:
- The two failing shapes below now run: batch 320, hidden 512 at 2.0 s per step, and batch 160, hidden 768 at 2.3 s.
- In `throughput/`, the speaker encoder runs at 32 × 10 (base) and 16 × 10 (large).
- skald's CPU and GPU test suites pass.

Not addressed: the memory the LSTM saves for backward (see "Related" below). It is its own ticket if S8 needs the larger encoders at 64 × 10.

## Summary

A training step through stacked `nn.LSTMLayer`s on the GPU aborts the process with "Parent device is lost" once the step takes longer than about 2 seconds of GPU work. The same shapes with fewer layers or a smaller batch run fine and give finite losses. Memory is not the cause: the failing runs use 2–3 GB of the 6 GB.

It looks like Windows' GPU timeout (TDR, which by default resets a GPU that runs one submission for more than 2 s). The likely cause is the recurrent forward or backward pass running as one long GPU submission. This is a hypothesis; it has not been confirmed in the wotan code.

## Environment

- Windows 11, RTX 3060 Laptop GPU (6 GB), Vulkan backend.
- wgpu-native v29.0.1.1, Odin dev-2026-11.
- wotan 63f627d.

## Reproduction (wotan only)

Save this as `lstm_repro/main.odin` and build it from the wotan repository root:

```
odin build lstm_repro -o:speed -collection:wotan=wotan -out:lstm_repro.exe
lstm_repro.exe <batch> <seq> <input> <hidden> <fwd|bwd> [layers]
```

```odin
// Minimal reproduction: stacked GPU LSTM layers, forward (+ backward), timed.
package lstm_repro

import gpu "wotan:gpu"
import l "wotan:linalg"
import nn "wotan:nn"
import t "wotan:tensor"
import "core:fmt"
import "core:os"
import "core:strconv"
import "core:time"

konst :: proc(n: int, shape: [4]int, rows, cols: int, v: f64) -> ^t.Tensor {
	m := l.matrix_new(f64, rows, cols)
	for &x in m.data {x = v}
	x := t.tensor_new(m, false)
	x.shape = shape
	return x
}

main :: proc() {
	a := os.args
	B, _ := strconv.parse_int(a[1]); S, _ := strconv.parse_int(a[2])
	I, _ := strconv.parse_int(a[3]); H, _ := strconv.parse_int(a[4])
	bwd := a[5] == "bwd"
	L := 1
	if len(a) > 6 {L, _ = strconv.parse_int(a[6])}
	if !gpu.init() {fmt.println("no GPU"); os.exit(1)}
	layers := make([]nn.LSTMLayer, L)
	for &ly, i in layers {ly = nn.lstm_layer_new(I if i == 0 else H, H)}
	x := konst(B * S * I, {B, S, I, 1}, 1, B * S * I, 0.1)
	h0 := konst(B * H, {B, H, 1, 1}, B, H, 0)
	c0 := konst(B * H, {B, H, 1, 1}, B, H, 0)
	gpu.to_device([]^t.Tensor{x, h0, c0})
	for &ly in layers {gpu.to_device([]^t.Tensor{ly.w_ih, ly.w_hh, ly.bias})}
	scope: t.Graph_Scope
	for step in 0 ..< 3 {
		start := time.tick_now()
		t.graph_begin(&scope)
		out := x
		for &ly in layers {out = nn.lstm_layer_forward(&ly, out, h0, c0)}
		loss := t.tensor_mean(out)
		if bwd {t.tensor_backward(loss)}
		v := t.tensor_item(loss)
		t.graph_end(&scope)
		gpu.synchronize()
		gs := gpu.stats()
		fmt.printfln("B %d S %d I %d H %d layers %d %s step %d: %.0f ms, loss %.6f, pool %.2f GB, peak %.2f GB", B, S, I, H, L, a[5], step, time.duration_milliseconds(time.tick_since(start)), v, f64(gs.pool_bytes) / 1e9, f64(gs.peak_live_bytes) / 1e9)
	}
	gpu.shutdown()
}
```

## Results

Sequence length 160 throughout (1.6 s of 10-ms frames, the GE2E speaker encoder's input):

| batch | input | hidden | layers | pass | result |
|---|---|---|---|---|---|
| 160 | 512 | 512 | 1 | forward | 88 ms, ok |
| 160 | 512 | 512 | 1 | backward | 335 ms, ok |
| 320 | 512 | 512 | 1 | backward | 674 ms, ok |
| 640 | 256 | 256 | 1 | backward | 351 ms, ok |
| 320 | 512 | 512 | 2 | backward | 1,386 ms, ok |
| 160 | 768 | 768 | 2 | backward | 1,531 ms, ok |
| 160 | 768 | 768 | 3 | forward | 553 ms, ok |
| 160 | 40 | 512 | 3 | backward | 1,054 ms, ok |
| 80 | 40 | 768 | 3 | backward | 2,066 ms, ok |
| **320** | 40 | 512 | 3 | backward | **device lost** (exit 127), pool about 2.9 GB |
| **160** | 40 | 768 | 3 | backward | **device lost** (exit 127), pool about 2.4 GB |

The failure looks like this:

```
thread '<unnamed>' panicked at src\lib.rs:605:5:
Error in wgpuDevicePoll: Validation Error
Caused by:
  Parent device is lost
```

The process exits with code 127 and no Odin panic message.

The failing configurations would take roughly 2.1 s and 3 s per step if they scaled like the passing ones. The 2.07-s case still passes, which fits a limit near 2 s per submission or per poll.

## Related: memory of the saved LSTM states

At GE2E's published batch (64 speakers × 10 utterances = 640 sequences of 160 frames), the 3-layer encoder fails before it can run, for two different reasons:

- **Hidden 512:** the pool runs out of memory for a 940 MB buffer (5.6 GB in use).
- **Hidden 768:** "a tensor of 551,485,440 elements exceeds the device's buffer limit (2047 MB)".

Hidden 256 fits at that batch (3.8 GB pool, 1.09 s per step). The saved states are about 7 × seq × batch × hidden values per layer, which is what grows here.

## What skald would need

- **Required:** GPU LSTM training steps that stay under the Windows GPU timeout at any size that fits in memory. For example, split the time loop into several submissions (one per block of time steps) or poll between blocks.
- **Nice to have:** a smaller footprint for the saved states (or chunked storage under the 2 GB buffer limit), so the larger speaker encoders (hidden 512/768 at 64 × 10) fit.

skald's S8 plan uses hidden 256 at 64 × 10, which works today, so this does not block skald. Measurements and context: skald `docs/decisions/s5_throughput.md`; the full model sketch is `throughput/spk.odin`.
