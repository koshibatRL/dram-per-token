# dram-per-token

Explanations of LLM inference speed, checked by counting the bytes that DRAM delivers.

"It reads fewer weights." "It is limited by memory bandwidth." Statements like these usually rest on run time. Time mixes how much is read, how fast it arrives, and how long the arithmetic takes. Apple silicon has counters for the bytes each part of the chip reads from DRAM, so the first of these can be measured by itself. This repository takes published explanations one at a time and checks them against those counters.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/one-pass-dark.svg">
    <img src="assets/one-pass-light.svg" width="760" alt="Line chart. As one pass covers 1 to 7 tokens, the bytes read from DRAM stay at 1.00 times those of a single token. The time grows to 2.91 times on MLX 0.31.1 and to 1.14 times on MLX 0.32.5.">
  </picture>
</p>

Speculative decoding lets a large model check several drafted tokens in one pass. On MLX 0.31.1, checking five tokens takes 2.09 times as long as one. The extra time does not go into reading DRAM: the weights are read once, whether the pass covers one token or seven. MLX 0.32.5 has a new kernel for this case, reads the same bytes, and takes 1.12 times as long.

## Results

| Explanation | Its evidence | What the counters say |
|:--|:--|:--|
| Skipped weight rows are never read from DRAM<br>[mlx-teal-quant-sparse](https://github.com/renwei0/mlx-teal-quant-sparse) | run time is linear in the calculated bytes | **Holds.** From 0% to 70% skipped, the reads are 1.008 to 1.043 times the calculation on mains power. The excess comes from reading part of the scales twice, which the run times do not show. |
| On unified memory, checking several drafts at once saves less than theory predicts, because both models are limited by bandwidth<br>[arXiv 2604.16368](https://arxiv.org/abs/2604.16368) | throughput, acceptance rates, and a GPU occupancy of about 28% in Instruments, with or without drafts | **True for the large model alone, not for checking drafts** (with smaller models). One token at a time, the large model reads at 0.91 times the speed of a plain read loop, so bandwidth cannot be ruled out. On MLX 0.31.1, checking five tokens reads 1.000 times the bytes of one, takes 2.09 times as long, and uses 37% of that bandwidth. The small model uses 41%. |

Next: compressed KV caches and mixture-of-experts models.

### Speculative decoding from end to end

`mlx-lm` runs unchanged and answers eight prompts with 64 tokens each. Bytes and speed are relative to generating one token at a time. Brackets are 95% intervals over the prompts. The two versions accept the same share of drafts, to within one point.

| Drafts per check | Accepted | Bytes per token,<br>0.31.1 / 0.32.5 | Speed, MLX 0.31.1 | Speed, MLX 0.32.5 |
|--:|--:|:-:|:--|:--|
| 1 | 67% | 0.65 / 0.68 | 1.10 (1.02 to 1.22) | 1.13 (1.08 to 1.32) |
| 2 | 57% | 0.55 / 0.55 | 1.08 (1.02 to 1.32) | 1.34 (1.20 to 1.66) |
| 4 | 40% | 0.51 / 0.53 | 0.87 (0.70 to 1.19) | 1.30 (1.10 to 1.80) |
| 6 | 31% | 0.51 / 0.53 | 0.73 (0.51 to 1.08) | 1.24 (0.94 to 1.97) |

With four drafts, both versions read about half the bytes per token. Bytes saved only turn into speed if the arithmetic keeps up.

The bytes are certain; the speeds are not. Eight prompts, each run once, are few: in a signed-rank test corrected for the eight comparisons, no speedup reaches the 5% level. Read the speeds as a direction.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/timeline-dark.svg">
    <img src="assets/timeline-light.svg" width="760" alt="Three timelines of the bandwidth at which the GPU reads DRAM. One token at a time: 148 GB/s. With 4 drafts on MLX 0.31.1, drafting runs at 73 GB/s for 15 ms and checking at 74 GB/s for 45 ms. On MLX 0.32.5, drafting is the same and checking runs at 130 GB/s for 25 ms.">
  </picture>
</p>

`results/timeline.json` holds the whole recording. Open it in [Perfetto](https://ui.perfetto.dev) to zoom in. For the recording only, each check waits until its drafts are finished, so that the two can be told apart.

The models of the second paper do not fit in 16 GB. Its mechanism was tested with Qwen2.5-3B in 8 bits and Qwen2.5-0.5B in 4 bits, which have a similar size ratio. This is not a reproduction of its throughput. The paper does not name its MLX version; 0.31.1 was the newest when its code was published.

Three things do not fit yet. The paper needs 81 to 90% of four drafts accepted to break even; here it is 49%. Its 28% occupancy points away from arithmetic as the limit, and has not been measured here. And it lists its M2 Pro with 19 GPU cores in one place and 16 in another; this one has 16.

## How a check works

1. Write down the claim, its evidence, and the bytes it predicts.
2. Fix the pass and fail limits, and what each competing explanation would look like, before the first run.
3. Run the original code unchanged, at a pinned version, without network access.
4. Count the reads. The rounds also contain a load whose bytes are known. If that load is off by more than 5%, the whole measurement is void.
5. If the count disagrees with the prediction, remove one suspected cause and count again.

Settings run in a new random order each round. What the display reads while nothing runs is measured three times per round and subtracted. Rounds disturbed by other programs are dropped by a fixed rule and repeated. Verdicts use medians and 95% bootstrap intervals. Earlier runs are kept in `results/` with the others, including the first run of the skipping check, which missed the limit (1.061 where 1.05 was allowed) before background reads were subtracted.

## Can the counters be trusted?

They are read through IOReport, a private macOS interface, without root. Loads with a known number of bytes give:

| Load | Counted / known |
|:--|:--|
| CPU, 1 GB read | 1.004 |
| CPU, 1 GB written | 0.998 |
| GPU, own Metal kernels | 0.994 to 1.009 |
| GPU, `mx.quantized_matmul` | 1.000 |

## Running it

You need an M1 to M4 Mac on mains power, the Xcode command line tools and [uv](https://docs.astral.sh/uv/). Only the M2 Pro has been tested.

```bash
make accuracy      # compare the counters with known loads
make skip-check    # the first result
make speculative   # the second one, single passes; fetches 3.6 GB of models
make decoding      # the second one, from end to end
make timeline      # record results/timeline.json
```

Qwen2.5-3B is licensed for research and evaluation only. Read its [license](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE) before fetching it. No model weights and no third-party code are stored in this repository.

Close other programs first. A check ends without a verdict if the machine is too busy.

## Limits

- Everything was measured on one machine: a 14-inch MacBook Pro with an M2 Pro (16 GPU cores, 16 GB) and macOS 27.2.
- The counters are undocumented and an update to macOS can remove them.
- "One token" above is a pass that waits for its result, 22.8 ms. Real generation overlaps its steps and needs 19.2 to 19.3 ms. Against that, checking five tokens takes 2.48 times as long on 0.31.1 and 1.33 times on 0.32.5.
- For the first check and the first half of the second, the limits and the results entered Git in the same commit, so Git does not prove which came first. From then on, limits are committed before measuring.
- The two setups also differ in their `mlx-lm` version (0.31.1 and 0.32.2).
- The time of one and the same pass varied by up to 18% with the state the machine was in, for reasons that are not settled yet. The median bytes did not vary; single runs were off by up to 11% when other programs were reading. Compare times only within a table.
- Reads that a cache on the chip absorbs do not appear. That is intended, but it means the counters say nothing about traffic inside the GPU.

## Related work

- [TokenJoule](https://arxiv.org/abs/2611.31509) compares predicted memory traffic with counters on the NVIDIA A100 and H100, to model energy.
- [Profiling LLM inference on Apple silicon](https://arxiv.org/abs/2508.08531) uses GPU counters, mainly for how busy the arithmetic units and buffers are.
- [ane-perf](https://github.com/MidasMulli/ane-perf) reads the same interface for the Neural Engine.
- [mactop](https://github.com/metaspartan/mactop) shows DRAM bandwidth live. Use it if you want a monitor.

## Notes

The working notes are in Japanese: the [design](docs/specs/2026-12-26-dram-per-token-design.md) with all limits fixed in advance, and the [research log](docs/research/2026-12-26-survey.md) with every result, including the ideas that led nowhere.

MIT license.

<!-- 最終更新: 2026-12-27 -->
