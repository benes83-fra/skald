# S5 decision record: model sizes, batches and datasets

Status: proposed on 2026-11-24, to be confirmed by the project owner.

This record fixes the model sizes, batch sizes and dataset subsets for the training work packages S6–S9. The figures are measured training steps on the developer's laptop, scaled by published training lengths.

## Hardware and method

- **Machine:** RTX 3060 Laptop GPU with 6 GB (Vulkan), Ryzen 7 6800H (8 cores, 16 threads), 31 GB RAM, Windows 11.
- **Program:** `throughput/` (`odin run throughput -o:speed -- <model> <size> <cpu|gpu> [steps] [batch]`). It times full training steps (forward, backward, Adam) of sketches with the planned layer shapes, built from wotan layers:
  - **FastSpeech 2** (S6/S9) trains on real length-bucketed LJSpeech batches from the S4 feature store, so lengths and padding are real. Durations are an equal split of the frames over the symbols, since the aligner comes with S6.
  - **Vocos GAN step** (S7): a discriminator update, then a generator update with the MPD and MRD discriminators, on 16384-sample segments as in the Vocos paper.
  - **Speaker encoder** (S8): 3 LSTM layers over 160 frames of 40-band log-mel, with a GE2E-style softmax loss over speaker centroids.
- **Statistics:** each GPU figure is the mean of the steps after the first, over 12 steps for FastSpeech 2 (varying batches) and 4–5 steps otherwise. The GPU computes in f32 and the CPU in f64.
- **Batch sizes:** each model was tried at the published batch first, halved until it fit in 6 GB.

## Measurements (GPU)

| Model | Size | Parameters | Batch that fits | Step | Throughput | Pool |
|---|---|---|---|---|---|---|
| FastSpeech 2 | small: d 192, 4+4 blocks, ff 768, postnet 256 | 15.0 M | 16 (32 does not) | 0.68 s | 15,400 frames/s | 4.8 GB |
| FastSpeech 2 | base: d 256, 4+6 blocks, ff 1024, postnet 512 (ming024, AdaSpeech's backbone) | 34.7 M | 8 (16 does not) | 0.51 s | 8,900 frames/s | 4.7 GB |
| FastSpeech 2 | large: d 384, 4 heads, 6+6 blocks, ff 1536 | 85.3 M | 4 (8 does not) | 0.43 s | 5,200 frames/s | 4.9 GB |
| Vocos GAN step | small: dim 384, hidden 1152, 8 blocks | 49.5 M | 8 (16 does not) | 1.04 s | 7.7 segments/s | 4.2 GB |
| Vocos GAN step | base: dim 512, hidden 1536, 8 blocks (published) | 55.2 M | 8 (16 does not) | 1.11 s | 7.2 segments/s | 4.3 GB |
| Vocos GAN step | large: dim 768, hidden 2304, 12 blocks | 85.6 M | 8 (16 does not) | 1.18 s | 6.8 segments/s | 5.1 GB |
| Speaker encoder | small: LSTM 256 (Real-Time-Voice-Cloning) | 1.4 M | 64 × 10 (published) | 1.09 s | 590 utterances/s | 3.8 GB |
| Speaker encoder | base: LSTM 512 | 5.5 M | 16 × 10 | 1.08 s | 150 utterances/s | 2.0 GB |
| Speaker encoder | large: LSTM 768 (GE2E's size, without its projection) | 12.1 M | 8 × 10 | 2.01 s | 40 utterances/s | 1.7 GB |

- **FastSpeech 2 measurements:** frames are real mel frames at 24 kHz with hop 256 (93.75 per second). LJSpeech averages 610 frames per utterance, and its 7.99 M frames take 8.7 / 15.0 / 25.7 minutes per epoch at the three sizes.
- **Vocos measurements:** the parameter counts include the discriminators (44.4 M), which dominate the step. A smaller generator saves only 7 % of the step time.
- **Speaker encoder failures:** some runs failed with a device lost, as Windows reset the GPU after one GPU job ran too long:
  - base at 64 × 10 needed a 940 MB buffer;
  - base at 32 × 10 and large at 16 × 10 lost the device.
  
  The LSTM's GPU kernels run a whole 160-step sequence per job. This is a wotan limitation and should be raised in the wotan repo (shorter jobs per time step block). It does not affect the chosen size.
- **No CPU fallback:** no step fell back to the CPU.

## CPU

| Model | Size | Batch | Step | Compared with the GPU |
|---|---|---|---|---|
| FastSpeech 2 | small / base / large | 8 | 2.8 / 6.1 / 12.2 s | 10–13 times slower |
| Vocos GAN step | small / base / large | 8 | 22.6 / 24.1 / 23.9 s | 20–22 times slower |
| Speaker encoder | small / base / large | 16 × 10 | 3.0 / 10.1 / 16.2 s | 9–14 times slower (same batch) |

The CPU runs need 3.4–11.2 GB of RAM. Training on the CPU would take months: the CPU serves tests, adaptation experiments and inference, not the long runs.

## Published training lengths and estimates

Estimates assume the model must see as much data as the published run, so they scale with frames or segments, not steps. They are upper estimates of the time to the published quality. Usable output usually comes earlier, but this record does not count on that.

| Work package | Published run | Same amount of data on this laptop |
|---|---|---|
| S6 single speaker | FastSpeech 2: 160k steps of 48 utterances on LJSpeech (4.7 G frames) ([paper](https://arxiv.org/abs/2006.04558)) | small 3.5 days, **base 6.1 days**, large 10.5 days |
| S7 vocoder | Vocos: 1M generator and 1M discriminator updates of 16 × 16384 samples ([paper](https://arxiv.org/abs/2306.00814)); reproductions report 300k steps | base at batch 8: 3.9 days for 300k steps, 6.4 for 500k, 12.9 for 1M (25.8 days for the published sample count) |
| S8 speaker encoder | GE2E / Real-Time-Voice-Cloning: 64 speakers × 10 utterances; no published step count | small at 64 × 10: 30 hours per 100k steps |
| S9 multi-speaker | AdaSpeech: 100k steps on 4 GPUs of about 12,500 frames each (17,400 hours of audio presented), then 2,000 adaptation steps ([paper](https://arxiv.org/abs/2103.00993)) | small 4.4 days, **base 7.6 days**, large 13.1 days |

## Decisions (proposed)

1. **Acoustic model (S6, S9): base size** (d 256, 4 encoder and 6 decoder blocks, 34.7 M parameters).
   - It is the layout of the reference implementations and of AdaSpeech, so results can be compared.
   - Large needs batch 4 and nearly twice the time. Small stays the fallback if S6 runs long.
   - Batches are bounded by padded frames instead of a fixed count: `Batch_Config.max_frames` of about 5,000 with `max_size` 16, so short utterances get larger batches. This is a starting value: the runs here used fixed counts (batch 8 fits, 16 does not), and S6's first run confirms the budget.
   - Training stops on the validation loss, not at a fixed step count.
2. **Vocoder (S7): Vocos at the published size, batch 8, 16384-sample segments.**
   - Budget: 300k–500k GAN steps (4–6.5 days), with copy-synthesis MCD checked every 50k steps.
   - The full published length (13–26 days) is out of reach on this laptop. If quality stalls inside the budget, the HiFi-GAN V2 fallback in S7 applies.
3. **Speaker encoder (S8): the Real-Time-Voice-Cloning size** (3 LSTM layers of 256, 256-dimensional embedding), at the published batch of 64 speakers × 10 utterances. Budget: 100k–300k steps (1.3–3.8 days), stopping when the held-out EER levels off.
4. **Multi-speaker data (S8, S9): LibriTTS-R train-clean-100 plus train-clean-360** (about 245 hours and 1,151 speakers).
   - Zero-shot cloning depends on speaker variety. With the same training budget, the larger set is seen about 70 times instead of 320.
   - Cost: 37 GB of downloads, about 3 hours of preparation, and about 32 GB of features. The disk has room.
   - train-other-500 is left out.
   - S8 adds Common Voice as planned.
5. **All long runs on the GPU,** resumable from checkpoints (the S3 pattern). Together they come to about 20–24 days of GPU time on this laptop. That is within reach, so zero-shot (S8, S9) stays in the plan.
   - The SPEC fallback applies if the runs fall behind: single speaker plus adaptation only (S6, S7, S10).
6. **wotan follow-ups** (for the wotan repo, not blocking):
   - GPU LSTM jobs short enough to avoid the Windows GPU timeout at large batches;
   - a smaller GPU footprint for the LSTM's saved states, which would allow the larger speaker encoders.
