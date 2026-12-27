# dram-per-token

LLMs are said to be limited by memory. This project counts the bytes that DRAM really delivers while a MacBook runs one, and uses what it finds to make [llama.cpp](https://github.com/ggml-org/llama.cpp) faster.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/kernels-dark.gif">
    <img src="assets/kernels-light.gif" width="760" alt="Animation in three parts. First, a step of LFM2.5 with four tokens: DRAM could deliver its bytes in 9.6 ms, and llama.cpp takes 23.2 ms. Second, an illustration of a product with four tokens: llama.cpp calculates tiles of eight columns and throws half of them away, the new kernel calculates four. Third, the GPU time of the step after each patch, down to 16.5 ms.">
  </picture>
</p>

## Main results

**New: 1.6 times as fast as llama.cpp, with 29 to 32% less energy per token.**

| Without drafts | llama.cpp b13728 | With all our patches | Speed | Energy per token, whole computer |
|:--|--:|--:|--:|--:|
| LFM2.5-8B-A1B | 9.26 ms per token | 5.82 ms | 1.59 times | 0.68 times |
| MiniCPM5-15B-A2.5B | 15.06 ms per token | 9.18 ms | 1.64 times | 0.71 times |

The two newest patches:

- **Fewer stages.** Between the large products, the GPU does many tiny operations, and after most of them, it waits for its last thread: 387 (LFM2.5) and 547 (MiniCPM5) times per token. The new patch puts them into the products next to them, and 149 and 196 waits remain. That makes both models 1.25 and 1.21 times as fast as our other patches do. [More](docs/report.md#a-step-in-fewer-stages)
- **Eight tokens in a row.** The GPU picks the tokens itself, with a small table in place of the large output matrix, and reads the matrix only once to check all eight. [More](docs/report.md#eight-tokens-in-a-row)

31 of 32 answers differ from those of llama.cpp. The patches round differently, and they repair one line of llama.cpp that loses precision ([known](https://github.com/ggml-org/llama.cpp/pull/34347), not our find). With this line repaired there, too, 13 of 16 answers of LFM2.5 are the same, but none of MiniCPM5. By our criterion, the rest is rounding, too: the probabilities of the next token move no more than with other kernels for the same weights. Eight in a row runs only in our test program so far, and needs you to always take the most likely token. The rest works in llama-server, too, for these two models. It brings 1.35 and 1.48 times in our test program, and about as much in the server (a trial).

**A CPU core that stays awake** while the GPU works is one of the patches. By itself, it makes both models 1.06 times as fast without drafts, for about 3 W. [More](docs/report.md#a-cpu-core-that-stays-awake)

**Faster GPU kernels for llama.cpp.** They use the same weights in the same format. In speculative decoding, a small draft model guesses the next tokens, and the large model verifies them together. With three such drafts from the same draft model, our first patch makes answers 1.11 (LFM2.5) and 1.19 (MiniCPM5) times as fast as llama.cpp b13728. All three patches bring MiniCPM5 to 1.33; for LFM2.5 that is not settled. [More](docs/report.md#4-faster-kernels-for-a-few-tokens)

| Verifying three drafts, GPU time | llama.cpp b13728 | With all three patches | If only DRAM set the pace |
|:--|--:|--:|--:|
| LFM2.5-8B-A1B | 23.2 ms | 16.5 ms | 9.6 ms |
| MiniCPM5-15B-A2.5B | 38.8 ms | 26.0 ms | 13.8 ms |

**When drafts are verified, the kernels were the bottleneck, not DRAM.** Tokens that are verified together choose different experts, so they read more. But in LFM2.5, reading twice as much took only about 1% longer. That is why new kernels help. [More](docs/report.md#3-mixture-of-experts-models)

**Drafts save bytes, but not always time.** With two drafts, Qwen2.5-3B runs at 1.32 times its speed without them in 8 bits, and at 0.85 times in 4 bits. The two models above get slower, too. With our first four patches and draft models in 4 bits, three drafts give 0.89 (LFM2.5) and 0.97 (MiniCPM5) times the speed without drafts, over the first 1,024 tokens of the answers to 224 prompts. They pay off at the start of an answer, and for some tasks, such as rewriting a text. [More](docs/report.md#under-way-closer-to-the-limit-of-dram)

**The banks and rows of DRAM can be mapped without root.** With the map, we found that a cleverer read order would save little: by our estimate, at most 2.4% of the computer's power. [Video, 2 minutes](https://koshibatrl.github.io/#memory), [more](docs/report.md#6-what-a-better-order-could-still-save)

## Try it

You need an Apple silicon Mac with 16 GB on mains power, the Xcode command line tools and [uv](https://docs.astral.sh/uv/).

```bash
make profile-example  # does an example wait for DRAM?
make kernels-new      # speed with the first patch
make awake            # speed with a CPU core awake
make chain            # speed with eight tokens in a row
make stages           # speed with all patches
```

The first installs MLX, and you can also [profile your own code](docs/report.md#profile-your-own-code). The second builds llama.cpp and downloads 15.5 GB of models; LFM2.5 has a license of its own. The others build llama.cpp in several versions, and then measure for 20 to 40 minutes.

The patches for llama.cpp b13728, in this order: [kernels](src/llama_kernels_b13728.patch), [shared weights](src/llama_shared_b13728.patch), [2 to 4 tokens](src/llama_few_b13728.patch), [draft model](src/llama_draft_b13728.patch). The one that keeps the CPU [awake](src/llama_awake_b13728.patch) works with or without them; switch it on with `GGML_METAL_WAIT_AWAKE=1`. The one for [eight tokens in a row](src/llama_chain_b13728.patch) comes after them; it adds functions to the library, and the server does not use them yet. The one for [fewer stages](src/llama_stages_b13728.patch) comes last; switch it on with `LLAMA_STAGES=1`. Our numbers need both settings.

## Read more

- [Report](docs/report.md): all results, how they were measured, and their limits
- [Experiments](docs/specs/2026-12-26-dram-per-token-design.md) and [research log](docs/research/2026-12-26-survey.md), in Japanese

Everything was measured on one MacBook Pro with an M2 Pro and 16 GB, mostly with answers of 64 to 512 tokens. Other chips and longer answers may behave differently.

MIT license. The patches contain lines of llama.cpp (MIT license, The ggml authors).

<!-- 最終更新: 2026-12-28 -->
