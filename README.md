# dram-per-token

## Decoding on a MacBook, 1.6 times as fast as llama.cpp

These patches make llama.cpp write its answers faster, for two mixture-of-experts models and when it always picks the most likely token. LFM2.5-8B-A1B now takes 5.8 ms per token, not 9.3 ms, and the computer needs about 30% less energy for it. Reading the prompt (prefill) was not measured.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark) and (min-width: 1012px)" srcset="assets/token-dark.svg">
    <source media="(prefers-color-scheme: dark)" srcset="assets/token-dark-narrow.svg">
    <source media="(max-width: 1011px)" srcset="assets/token-light-narrow.svg">
    <img src="assets/token-light.svg" alt="Time per token while decoding, on an M2 Pro. LFM2.5-8B-A1B: llama.cpp takes 9.3 ms, of which memory needs about 5.5; with the patches 5.8 ms, of which memory needs about 4.7. MiniCPM5-15B-A2.5B: 15.1 ms, of which 8.2; with the patches 9.2 ms, of which 7.5. Both are 1.6 times as fast.">
  </picture>
</p>

Gray is about the least time that memory (DRAM) needs: the bytes that a token reads, at the 193 GB/s that this MacBook reached in a test. The GPU also computes during that time. Blue is everything beyond it.

## What the patches change

- **The GPU waits less often.** Between the large matrix products, llama.cpp runs hundreds of tiny operations, and most of them have to wait for the one before: 387 times per token in LFM2.5. The patches merge them into the products, and about 150 waits remain. [How the steps were merged](docs/report.md#a-step-in-fewer-stages)
- **A token reads less.** Picking the next token takes a matrix of 215 MB. Now a small table proposes the tokens, and one read of the matrix checks eight of them. Wrong ones are replaced. [How eight tokens are checked](docs/report.md#eight-tokens-in-a-row)
- **The experts are computed faster,** mostly in MiniCPM5. [The new kernels](docs/report.md#4-faster-kernels-for-a-few-tokens)
- **A CPU core stays awake** while the GPU works. That alone makes both models 1.06 times as fast. [What an awake core brings](docs/report.md#a-cpu-core-that-stays-awake)

## Before you use it

- **One Mac, two models.** I measured on a MacBook Pro with an M2 Pro and 16 GB, with LFM2.5-8B-A1B and MiniCPM5-15B-A2.5B in 4 bits: 16 texts of 512 tokens, one at a time. Both bars of a model come from the same test program, with llama.cpp b13728 without and with the patches. In `llama-server`, for one user at a time, the gain is [almost as large](docs/report.md#the-same-in-llama-server): 1.55 and 1.62 times.
- **The factor 1.6 needs the most likely token every time** (temperature 0; by default, `llama-server` draws at random). These patches check eight tokens at once only then. With tokens drawn at random, in a small trial, the other patches still gave about 1.3 (LFM2.5) and 1.5 times (MiniCPM5).
- **The answers can differ from those of llama.cpp,** because the two round differently. In 16 texts, that moved the probabilities less than reading a text all at once instead of token by token does. [How they were compared](docs/report.md#a-step-in-fewer-stages)

## Try it

You need an Apple silicon Mac with 16 GB on mains power, the Xcode command line tools and [uv](https://docs.astral.sh/uv/). Only an M2 Pro has been tested. This downloads 15.5 GB of models, builds llama.cpp six times, and then measures for about 30 minutes, with and without the patches:

```bash
make stages
```

To patch your own llama.cpp, check out b13728 and follow [the list of patches](docs/report.md#the-patches). LFM2.5 has a license of its own.

## Also here

- [How the memory is organized](https://koshibatrl.github.io/#memory), a two-minute video of its channels, banks and rows
- [A profiler](docs/report.md#profile-your-own-code) that tells whether your own MLX code waits for memory
- [The report](docs/report.md), with all results, methods and limits
- [Experiments](docs/specs/2026-12-26-dram-per-token-design.md) and [research log](docs/research/2026-12-26-survey.md), in Japanese

MIT license. The patches contain lines of llama.cpp (MIT license, The ggml authors).

<!-- 最終更新: 2026-12-28 -->
