# dram-per-token

## Decoding on a MacBook, 1.6 times as fast as llama.cpp

These patches make llama.cpp write its answers faster, for two mixture-of-experts models: LFM2.5-8B-A1B writes 172 tokens per second instead of 108, and MiniCPM5-15B-A2.5B 109 instead of 66. That is at temperature 0, where the model always picks the most likely token. With sampling, the gain is almost as large. Each token takes about 30% less energy. Reading the prompt (prefill) takes [about as long as before](docs/report.md#reading-the-prompt).

<p>
  <picture>
    <source media="(prefers-color-scheme: dark) and (min-width: 1160px)" srcset="assets/how-dark.svg">
    <source media="(prefers-color-scheme: dark)" srcset="assets/how-dark-narrow.svg">
    <source media="(max-width: 1159px)" srcset="assets/how-light-narrow.svg">
    <img src="assets/how-light.svg" alt="What the patches change in LFM2.5-8B-A1B. First, the GPU waits less: small operations join the large matrix products, so there are 149 instead of 387 waits per token. Second, a token reads less, 0.91 instead of 1.07 GB: a small table stands in for the output matrix, a fifth of what a token reads, and after eight tokens, one read of the real matrix checks them all. The rest of the model is read for every token as before. The time per token falls from 9.3 ms in llama.cpp to 8.2 ms with faster kernels and a CPU core that stays awake, to 6.9 ms with merged operations, and to 5.8 ms with eight tokens in a row: 172 instead of 108 tokens per second, 1.6 times as fast.">
  </picture>
</p>

The panels are schematic; the times per token are measured. In the bars, gray is about the least time that memory (DRAM) needs, at the 193 GB/s that a large matrix product reached on this MacBook. Blue is everything beyond it. Each bar adds a change to the ones before; in another order, the shares would differ a little. The second bar comes from an earlier run, in which llama.cpp was as fast (9.24 ms).

## What the patches change

- **The GPU waits less often.** Between the large matrix products, llama.cpp runs hundreds of tiny operations, and most of them have to wait for the one before: 387 times per token in LFM2.5. The patches merge them into the products, and about 150 waits remain. [How the steps were merged](docs/report.md#a-step-in-fewer-stages)
- **A token reads less.** To pick the next token, llama.cpp reads the output matrix: 215 MB, a fifth of what a token reads. Now a small table stands in for it, and one read of the real matrix checks eight tokens. Wrong ones are replaced. The rest of the model still runs for every token. [How eight tokens are checked](docs/report.md#eight-tokens-in-a-row)
- **Faster kernels for the experts,** the parts of the model that each token chooses. They help mostly in MiniCPM5. [The new kernels](docs/report.md#4-faster-kernels-for-a-few-tokens)
- **A CPU core stays awake.** llama.cpp lets the CPU sleep while the GPU works, and on this Mac, that slows the GPU down. Keeping one core awake makes both models 1.06 times as fast, for about 3 W. [What an awake core brings](docs/report.md#a-cpu-core-that-stays-awake)

## Before you use it

- **One Mac, two models.** The 1.6 times need a small table, which so far exists for these two models. Without the table, [test models with the sizes of four well-known ones](docs/report.md#the-same-stages-found-in-any-model) ran 1.18 to 1.32 times as fast. Others may gain less. I measured on a MacBook Pro with an M2 Pro and 16 GB, with LFM2.5-8B-A1B and MiniCPM5-15B-A2.5B in 4 bits: 16 texts of 512 tokens, one at a time. The times come from one test program, with llama.cpp b13728 without and with the patches. In `llama-server`, for one user at a time, the gain is [almost as large](docs/report.md#the-same-in-llama-server): 1.55 and 1.62 times.
- **It also works with sampling** (temperature above 0). With the settings that the makers of the models recommend, `llama-server` is [1.53 and 1.58 times](docs/report.md#with-sampling) as fast. With some settings, such as a grammar or a top-k above 100, it writes one token at a time, and the gain should be about 1.3 and 1.5 times.
- **The answers differ from those of llama.cpp,** because the two round differently: of 32 answers with 512 tokens, one was the same. The probabilities move very little, less than they do when the same text is read all at once instead of token by token. [How they were compared](docs/report.md#a-step-in-fewer-stages)

## Try it

You need an Apple silicon Mac with 16 GB, the Xcode command line tools and [uv](https://docs.astral.sh/uv/). Only an M2 Pro has been tested.

```bash
git clone https://github.com/koshibatRL/dram-per-token
cd dram-per-token
make serve
```

The first time, this builds llama.cpp without and with the patches, downloads LFM2.5-8B-A1B (5.2 GB, with a license of its own), and lets the model answer 32 texts to make a small table. All but the download took about 4 minutes here. Then `llama-server` starts, and runs until you press Ctrl+C. Give `http://127.0.0.1:8080/v1` to a program that works with an OpenAI-compatible API; this build has no chat page for the browser. It answers one request at a time, with the sampling settings that the makers of the model recommend, so expect about 1.5 times the speed of llama.cpp. `make serve MODEL=MiniCPM5-15B-A2.5B` starts the other model (9.1 GB).

`make stages` repeats the measurement in the figure: 15.5 GB of models, five builds of llama.cpp, and then about 30 minutes on mains power.

To patch your own llama.cpp, check out b13728 and apply [the patches and their switches](docs/report.md#the-patches).

## How the memory is organized

<p>
  <a href="https://koshibatrl.github.io/memory/"><img src="assets/memory.webp" width="560" alt="Watch the video: from a MacBook into its memory and back, two minutes, silent"></a>
</p>

A two-minute video, from the MacBook into the channels, banks and rows of its memory, and back to the time per token. I found the banks and rows by timing pairs of reads.

## Also here

- [A profiler](docs/report.md#profile-your-own-code) that tells whether your own MLX code waits for memory
- [The report](docs/report.md), with all results, methods and limits
- [Experiments](docs/specs/2026-12-26-dram-per-token-design.md) and [research log](docs/research/2026-12-26-survey.md), in Japanese

MIT license. The patches contain lines of llama.cpp (MIT license, The ggml authors).

<!-- 最終更新: 2026-12-29 -->
