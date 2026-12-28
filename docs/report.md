# Report

All results of [dram-per-token](../README.md), with the methods and the limits.

- [Findings at a glance](#findings)
- [When DRAM sets the speed](#1-and-2-when-dram-sets-the-speed)
- [Mixture-of-experts models](#3-mixture-of-experts-models)
- [Faster kernels for a few tokens](#4-faster-kernels-for-a-few-tokens), [closer to the limit of DRAM](#under-way-closer-to-the-limit-of-dram), [a CPU core that stays awake](#a-cpu-core-that-stays-awake) and [why it helps](#why-the-gpu-is-slower-while-the-cpu-sleeps), [eight tokens in a row](#eight-tokens-in-a-row), [a step in fewer stages](#a-step-in-fewer-stages), [the same stages, found in any model](#the-same-stages-found-in-any-model), [the same in llama-server](#the-same-in-llama-server), and [reading the prompt](#reading-the-prompt)
- [Which bank and which row](#5-which-bank-and-which-row)
- [What a better order could still save](#6-what-a-better-order-could-still-save)
- [Profile your own code](#profile-your-own-code)
- [How it is measured](#how-it-is-measured), [running it](#running-it), and [limits](#limits)
- [Related work](#related-work)

All model speeds here are for decoding, when the model writes its answer, one or a few tokens at a time. Only [one table](#reading-the-prompt) is about reading the prompt (prefill). Memory bandwidth is usually said to set the speed of that phase, because every token reads the weights again but computes little with them. The bytes per token, divided by the bandwidth, then give the least time ([RooflineBench](https://arxiv.org/abs/2602.11506v2) does this for several devices, an M1 Pro among them). This project counts the bytes that DRAM delivers, takes bandwidth away to see what slows down, and times pairs of reads to find out which addresses share a bank or a row. A small profiler does the first two for your own MLX code, and a [patch for llama.cpp](#4-faster-kernels-for-a-few-tokens) reduces one of the bottlenecks that the measurements found.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/race-dark.gif">
    <img src="../assets/race-light.gif" width="760" alt="Animation of one answer of 64 tokens, generated in four ways, with the bandwidth at which the GPU reads DRAM. 8 bits, one token at a time: 214 GB in 1.24 s. 8 bits with 2 drafts per verification: 119 GB in 0.93 s. 4 bits, one token at a time: 113 GB in 0.71 s. 4 bits with 2 drafts: 69 GB in 0.82 s.">
  </picture>
</p>

Drafts cut the bytes in both cases, but only the 8-bit model gets faster. The reasons are below.

## Findings

All of this was measured on one 14-inch MacBook Pro: M2 Pro, 16 GPU cores, 16 GB of LPDDR5, macOS 27.2.

| | | |
|:--|:--|:--|
| 1 | One token at a time, the bytes read from DRAM explain why Qwen2.5-3B is faster at 4 bits than at 8 | 1.89 times fewer bytes, 1.73 times faster |
| 2 | Its drafts pay off at 8 bits and not at 4 | Two drafts per verification: 1.32 times the speed at 8 bits, 0.85 times at 4 |
| 3 | In two mixture-of-experts models, three drafts per verification cut the bytes per token, and llama.cpp still gets slower. With its kernels, the target model does not wait for the additional bytes | 16 to 22% fewer bytes, 0.85 to 0.90 times the speed |
| 4 | New GPU kernels make llama.cpp faster on both, with the same weights in the same format | With three drafts 1.12 and 1.23 times the speed of llama.cpp v1.2.0, and 1.11 and 1.19 times that of a build of December 27, 2026. Without drafts 1.10 to 1.12 times in MiniCPM5, and hardly any change in LFM2.5. Even with a fourth patch and draft models in 4 bits, three drafts give 0.89 and 0.97 times the speed without drafts, over up to 1,024 tokens. A CPU core that stays awake makes them another 1.04 to 1.06 times as fast, for about 3 W. Eight tokens in a row, which read the whole output matrix once, bring another 1.12 times without drafts, for 9 to 13% less energy per token. A step in fewer stages brings another 1.25 and 1.21 times. All patches together make them 1.59 and 1.64 times as fast as that build, without drafts |
| 5 | Banks and rows can be mapped without root | A page of 16 KB opens rows in 64 of 256 banks. The three pages next to it use the same rows |
| 6 | A better read order would save little | An order built from that map needs no less DRAM power than a matrix-vector loop with the read pattern of llama.cpp. Seven real loads need at most 1.9% of the computer's power more than that loop |

### 1 and 2. When DRAM sets the speed

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/crossover-dark.svg">
    <img src="../assets/crossover-light.svg" width="760" alt="GPU time of one pass of Qwen2.5-3B against the bytes it reads from DRAM, at 3, 4, 6 and 8 bits per weight. For one token at 4 to 8 bits, the time lies close to the line that DRAM alone would need. For five tokens at once it stays between 17 and 20 ms at every number of bits, far above the line at 3 and 4 bits and closer to it at 8 bits.">
  </picture>
</p>

In speculative decoding, a small draft model proposes a few tokens, and the target model verifies them in one pass, which reads the weights only once. Five tokens at once take 17 to 20 ms of GPU time at 3, 4, 6 and 8 bits. At 8 bits, a single token takes 17 ms anyway, so the verification costs little extra. At 4 bits, a single token takes 9 ms, and the verification needs almost twice that. The draft model's own work also weighs more against the faster 4-bit model.

Fewer bits stop helping at 4: with 3 bits, a single token reads 22% less and saves only 3 to 4% of the GPU time.

The first 64 tokens of the answers to 32 prompts, Qwen2.5-3B with drafts from Qwen2.5-0.5B, on MLX 0.32.5:

| Drafts per verification | Accepted | GB per token, 8 / 4 bits | ms per token, 8 / 4 bits | Speed, 8 bits | Speed, 4 bits |
|--:|--:|--:|--:|:--|:--|
| 0 | | 3.29 / 1.74 | 19.3 / 11.1 | 1 | 1 |
| 1 | 67% | 2.17 / 1.23 | 16.5 / 13.6 | 1.17 (1.14–1.23) | 0.82 (0.80–0.85) |
| 2 | 57 / 58% | 1.83 / 1.10 | 14.6 / 13.2 | 1.32 (1.25–1.45) | 0.85 (0.81–0.90) |
| 4 | 42% | 1.71 / 1.06 | 14.6 / 13.0 | 1.32 (1.23–1.52) | 0.85 (0.74–0.95) |

Speeds are relative to no drafts, with 95% intervals over the prompts. With two drafts, 31 of 32 prompts got faster at 8 bits, and 6 of 32 at 4 bits. The 4-bit model without drafts stays the fastest of all. The loss at 4 bits holds for this draft model; one that is accepted more often could turn it around.

(The figure shows the GPU time of single passes, with four busy CPU cores. In trial runs with an idle CPU, their GPU time was 13 to 28% longer; what we found about [a CPU core that stays awake](#a-cpu-core-that-stays-awake) may explain part of it. The table shows the whole time per token, with an idle CPU.)

With two drafts, the whole computer needed 0.78 times the energy per token at 8 bits (0.73–0.83) and 0.95 times at 4 bits (0.93–0.99), with the display off. This rests on two sets of 16 prompts with three runs each, so the small gain at 4 bits may not hold for other prompts.

### 3. Mixture-of-experts models

One token at a time, both models read their chosen experts and the rest of the weights, and nothing more: 1.00 times the calculated bytes. Tokens that are verified together share only some of their experts, so verifying four tokens reads about 2.4 times the experts of one. With three drafts, the draft model adds 0.6 to 1.2 GB per verification, about as much as the additional experts. A single draft does not save bytes per token (0.99 and 1.06 times).

These are the official drafts of each model, run with llama.cpp v1.2.0 at 4 bits (Q4_K_M):

| | Drafts per verification, at most | Accepted | Experts read per verification (estimated) | GB per token | Speed |
|:--|--:|--:|--:|--:|:--|
| LFM2.5-8B-A1B | 0 | | 1.0 | 1.07 | 1 |
| | 1 | 82% | 1.6 | 1.06 | 0.82 (0.77–0.86) |
| | 3 | 66% | 2.4 | 0.83 | 0.90 (0.83–0.95) |
| | 7 | 44% | 3.3 | 0.81 | 0.77 (0.66–0.92) |
| MiniCPM5-15B-A2.5B | 0 | | 1.0 | 1.58 | 1 |
| | 1 | 80% | 1.6 | 1.68 | 0.81 (0.79–0.84) |
| | 3 | 63% | 2.3 | 1.33 | 0.85 (0.75–0.93) |
| | 7 | 42% | 3.3 | 1.23 | 0.74 (0.58–0.85) |

Speeds are relative to no drafts, with 95% intervals over eight kinds of prompts. The experts are what remains of the counted bytes after subtracting the other weights and the draft model.

Reading more experts is not the main reason for the loss. We recorded when an unmodified llama.cpp server starts each computation, and when the GPU works on it. These are new answers; in this run, three drafts reached 0.84 (0.79–0.92) and 0.86 (0.76–0.96) times the speed without drafts.

| With three drafts per verification | LFM2.5 | MiniCPM5 |
|:--|--:|--:|
| Time per verification, without → with drafts | 9.5 → 32.9 ms | 15.8 → 53.0 ms |
| Share of the additional time: the target model | 63% | 73% |
| the draft model | 30% | 25% |
| no work on the GPU | 6% | 2% |

- **The target model does not wait for the additional bytes.** Four tokens that choose different experts read twice as much as four that choose the same ones, and take about 1% longer (at most 3%). In LFM2.5, the share of DRAM ([explained below](#profile-your-own-code)) also falls, from 0.60 without drafts to 0.29 with three. MiniCPM5 leaves too little memory for that test.
- **The products with the experts are about half of the additional time**, by our estimate from running them alone. For fewer than 32 tokens, llama.cpp multiplies every token with each of its experts separately. Four tokens take 3.7 times as long as one.
- **Even a draft model that takes no time would barely beat no drafts.** LFM2.5 would reach 1.08 times the speed without drafts (1.01–1.17), and for MiniCPM5 even a gain is uncertain (1.05, 0.92–1.16). A draft model that is accepted more often is another matter: with these kernels, three drafts break even at about 3.5 and 3.4 tokens per verification, and we measured 3.0 and 2.9.

### 4. Faster kernels for a few tokens

Converted to Q4_K throughout, the products of four tokens with their experts read DRAM at 146 and 104 GB/s. In Q4_0, a simpler format of the same size, they read at 187 and 165 GB/s, and a large matrix product in 8 bits reaches 193. So the kernels for Q4_K set the pace, not DRAM, and they can be changed without touching the weights. [This patch](../src/llama_kernels.patch) for llama.cpp v1.2.0 replaces the Metal kernels that multiply a Q4_K or Q6_K matrix with one token at a time:

- A thread handles 32 neighbouring weights and loads the 16 bytes of a Q4_K group at once, not one or two bytes at a time.
- Two weights become two `half` values in three bit operations: their bits go straight into the mantissa of 1 + q/16, and the surplus is subtracted at the end. This saves the conversions from integers. The trick is [not new](research/2026-12-26-survey.md); llama.cpp has it in other kernels.
- With the experts, a thread handles four rows, not two, and loads its inputs half as often.
- In matrices 512 weights wide, all threads have work. With Q4_K, half of them used to idle.

Answers of 64 tokens to 32 prompts. Each prompt was answered once per setting, in blocks of eight, in random order with the original kernels. The 95% intervals cover the choice of prompts, not the differences between runs of the server, which span up to 2% (6% with seven drafts):

| | Drafts per verification, at most | llama.cpp v1.2.0, ms per token | With the patch | Speed |
|:--|--:|--:|--:|:--|
| LFM2.5-8B-A1B | 0 | 9.49 | 9.44 | 1.005 (1.002–1.009) |
| | 1 | 11.52 | 10.58 | 1.088 (1.085–1.090) |
| | 3 | 11.24 | 9.96 | 1.116 (1.113–1.118) |
| | 7 | 13.84 | 11.12 | 1.184 (1.163–1.220) |
| MiniCPM5-15B-A2.5B | 0 | 15.70 | 14.07 | 1.120 (1.115–1.122) |
| | 1 | 18.87 | 16.04 | 1.182 (1.177–1.186) |
| | 3 | 18.38 | 15.04 | 1.230 (1.225–1.233) |
| | 7 | 22.18 | 16.21 | 1.356 (1.338–1.383) |

- **With seven drafts, not all of the gain is ours.** With the original kernels, macOS ran the server mostly on slow CPU cores there; with the patch, it did so less. The GPU time saved explains about 1.17 and 1.33 times the speed. With fewer drafts, the cores were the same.
- **Drafts lose less. Whether three of them still lose over the first 64 tokens is undecided** (for longer answers, see the end of this section). With the patch, they reach 0.95 (0.87–1.02) and 0.93 (0.84–1.04) times the speed without drafts. With the original kernels in the same session, it was 0.85 (0.79–0.93) and 0.86 (0.76–0.94). Three drafts now break even at 3.1 tokens per verification, and we measured 3.0 and 2.9.
- **The products are the same up to rounding.** We compared every element of products in 237 shapes and both formats with exact ones. None was off by more than 0.000004 of the typical size; with the original kernels it was 0.000002. Four faults that we put in on purpose all showed up. Rounding still changes some answers: 0 to 2 of 32 in LFM2.5 and 5 to 10 of 32 in MiniCPM5.
- **Drafts should not change an answer, but in llama.cpp they do**, and not because of our patch: 7 and 19 of 32 answers with the original kernels. For three or more tokens and all matrices but the experts, llama.cpp unpacks Q4_K in other code, where a division in 16 bits loses precision. We measured errors of 3% of the typical size. The problem is [known](https://github.com/ggml-org/llama.cpp/pull/34347), and a correction is open. In a trial with that one line corrected and our kernels, three drafts changed 0 and 1 of 32 answers (7 and 15 before). The measurements here do not include it.
- **A step reads the same bytes** within 0.3%, with one exception: eight tokens in MiniCPM5 read 2.5% more. There the GPU asks for 16% more bytes, and the cache of the chip serves most of them. Perhaps experts that several tokens share are reused less often from the GPU's own cache; we did not test that.
- **The products with the experts now wait for DRAM.** If nearly everything comes from the cache of the chip, they take 17 to 22% less time. With the original kernels it was 1 to 3%.
- **The order of the experts still changes little.** We put the chosen experts next to each other, or the three matrices of each expert together. For four tokens, the time changes by less than 1%. For one token, three of the four comparisons stay within the 3% that we had fixed as no difference (one of them is 2% faster), and one is undecided. None of these orders uses the map of banks from finding 5.

**The patch also helps in a newer llama.cpp.** After v1.2.0, llama.cpp itself let a thread handle [four rows](https://github.com/ggml-org/llama.cpp/pull/34822) of an expert, in Q4_K and Q6_K only for matrices up to 1024 weights wide. That is one of the three matrices of an expert in MiniCPM5, and none in LFM2.5. We fitted the [patch](../src/llama_kernels_b13728.patch) to b13728, a build of December 27, 2026, and measured the speed again, with all three versions in random order:

| | Drafts per verification, at most | Speed, b13728 / v1.2.0 | Speed, with the patch / without, both b13728 |
|---|---:|---|---|
| LFM2.5-8B-A1B | 0 | 1.007 (1.002–1.010) | 1.001 (0.995–1.006) |
| | 1 | 1.006 (1.004–1.008) | 1.083 (1.081–1.088) |
| | 3 | 1.005 (1.002–1.009) | 1.106 (1.104–1.111) |
| | 7 | 1.010 (1.000–1.034) | 1.176 (1.138–1.208) |
| MiniCPM5-15B-A2.5B | 0 | 1.016 (1.013–1.018) | 1.095 (1.092–1.099) |
| | 1 | 1.018 (1.017–1.021) | 1.164 (1.160–1.168) |
| | 3 | 1.037 (1.036–1.040) | 1.190 (1.187–1.195) |
| | 7 | 1.050 (1.041–1.060) | 1.276 (1.256–1.294) |

The brackets are 95% intervals and again cover only the choice of prompts. Between runs of the server, the ratios span up to 3%, and up to 8% with seven drafts. There, the server again ran more on fast CPU cores with the patch, but the GPU time saved explains 1.17 and 1.27, nearly all of the gain.

Three drafts with the patch reach 0.94 (0.87–1.02) and 0.94 (0.84–1.05) times the speed without drafts, so whether they pay off over the first 64 tokens is still undecided. One and seven drafts are still slower than none. The loss of precision described above is also in b13728.

We chose the kernels on the same two models and some of the same prompts, on one machine. Other models and chips may gain less, or lose: on an M3 Ultra, the authors of the change in llama.cpp saw wide Q4_K matrices get up to 11% slower with four rows, which our patch uses at every width. Our Q4_K kernel also gave wrong products when we moved the weights by 2 bytes; GGUF files align them to 32 bytes unless told otherwise. `make kernels` and `make kernels-new` build the versions and repeat the two comparisons.

#### Under way: closer to the limit of DRAM

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/kernels-dark.gif">
    <img src="../assets/kernels-light.gif" width="760" alt="Animation in three parts. First, a step of LFM2.5 with four tokens: DRAM could deliver its bytes in 9.6 ms, and llama.cpp takes 23.2 ms. Second, an illustration of a product with four tokens: llama.cpp calculates tiles of eight columns and throws half of them away, the new kernel calculates four. Third, the GPU time of the step after each patch; the numbers are in the table below.">
  </picture>
</p>

A verification of three drafts is one step with four tokens. With the patch from above, its GPU time is still about twice what DRAM needs for the bytes. Two further patches go on top of the one for b13728 and bring it to 1.7 and 1.9 times:

| GPU time of a step with four tokens | LFM2.5 | MiniCPM5 |
|:--|--:|--:|
| llama.cpp b13728 | 23.2 ms | 38.8 ms |
| with [the patch from above](../src/llama_kernels_b13728.patch) | 19.6 ms | 30.6 ms |
| and [weights shared by two tokens](../src/llama_shared_b13728.patch) | 18.4 ms | 28.8 ms |
| and [kernels for 2 to 4 tokens, with cheaper unpacking](../src/llama_few_b13728.patch) | 16.5 ms | 26.0 ms |
| if DRAM alone set the pace (bytes of llama.cpp / 193 GB/s) | 9.6 ms | 13.8 ms |

These are medians of 16 texts. The second row comes from the earlier run behind finding 4, in which llama.cpp took 23.2 and 38.7 ms.

- **Two tokens that chose the same expert share its weights.** They are loaded and unpacked once for both. This helps from three tokens on. Whole answers with three drafts get 1.02 to 1.05 times faster by our estimate; the direct measurement gave 1.05 and 1.10, but other programs disturbed it. The step reads 3 and 5% more from DRAM, and one with eight tokens 14 and 16% more. That missed the limit of 5% that we had set, and we do not know the reason. The speeds in the tables above are without this patch.
- **A new kernel for 2 to 4 tokens, for the matrices outside the experts.** For four tokens, llama.cpp calculates in tiles of eight columns and throws half of them away. For two tokens with Q4_K, it loads the same weights twice. The new kernel does neither. It covers Q4_K and Q6_K in widths that are multiples of 512. For Q4_K with 3 to 8 tokens, llama.cpp has an [open proposal](https://github.com/ggml-org/llama.cpp/pull/35920) of its own, 13 to 18% faster in its author's measurement on an M2 Ultra. In a quick comparison on our M2 Pro, for matrices of 2048 by 6144 and 6144 by 2048 weights and four tokens, it took 7% more and 6% less GPU time than b13728, and our kernel took 45 and 44% less. Like ours, the proposal removes the loss of precision described above.
- **Cheaper unpacking, in all of our kernels.** A `half` without exponent bits is a multiple of 2⁻²⁴, so the bits of a weight are a number as they are. For eight weights in Q4_K, five bit operations are enough instead of twelve. Metal allows a GPU to treat such small values as zero, and llama.cpp avoids them for that reason. The M2 Pro keeps them. The patch relies on this on Apple's own GPUs since the M1, of which we could test only this one, and converts the integers on all others. The same patch also has a small kernel that puts the inputs of the experts into a better order. The times are for all three changes together.
- **The products are correct:** no element is off by more than 0.000002 of the typical size. In the shapes that the new kernel takes, llama.cpp's own Q4_K kernels for three and four tokens are off by up to 0.03, the known problem mentioned above. The tests of llama.cpp for these operations pass, and the check found all of the 15 faults that we put in on purpose. It had missed a real one, which an audit found: in the first version, an infinite value in one token spoiled the tokens next to it. That is corrected, and now part of the check.
- **Speed of answers of 64 tokens.** In MiniCPM5 with three drafts, the third patch makes them 1.07 times as fast (1.065–1.087) as the first two, and all three together 1.33 times as fast (1.32–1.34) as llama.cpp b13728. With seven drafts, the third patch changes hardly anything (1.006). It reads the same bytes as the first two. For LFM2.5 the speed is undecided, because both of our runs missed a [limit that we had fixed in advance](specs/2026-12-26-dram-per-token-design.md): llama.cpp itself, which had not changed, took 4.5% longer without drafts than in the run behind finding 4, and in the first run also 2.7% longer with three drafts. The likely reason for the 4.5% is that macOS kept the server on the slower CPU cores when there were no drafts. We did not test that, and unlike before, the display was on. The 2.7% we cannot explain. In these void runs the third patch gave 1.08 and 1.11; the second run started on battery, and without the answers affected by that it gave 1.09. We had decided to change the numbers of finding 4 only if both models passed, so they stay as they are.
- **Draft models in 4 bits.** The published ones have 8 bits for LFM2.5 and 16 for MiniCPM5. With all three patches and three drafts, 4 bits make answers 1.06 and 1.07 times as fast as the published files, and the drafts are accepted almost as often. Compared with no drafts at all, that is 1.11 (1.00–1.15) and 1.06 (0.98–1.13) times the speed; with the published files it is 1.05 and 1.00. Both intervals include 1, the first one only just, and these are only the first 64 tokens; the next point is about whole answers. It depends on the prompt: by kind of prompt, the values go from 0.93 to 1.26 and from 0.79 to 1.27. The 1.11 for LFM2.5 is probably too high, because the answers without drafts ran almost only on the slower CPU cores. If that cost them the 4.5% from above, 1.06 would be left.
- **Up to 1,024 tokens, three drafts are slower than none; in MiniCPM5 the difference is small.** We wrote 224 new prompts, counted the tokens per verification in the first 1,024 tokens of each answer, and timed 24 answers up to 512 tokens. The mix of uses, such as writing, chat and summaries, follows what people sent to the API of OpenAI ([table 1 there](https://arxiv.org/abs/2203.02155)). The table is for all patches, draft models in 4 bits, and a [fourth patch](../src/llama_draft_b13728.patch) that removes unused work from the draft model and makes a verification 1.04 and 1.02 times as fast.

  | With three drafts per verification | LFM2.5 | MiniCPM5 |
  |:--|--:|--:|
  | tokens per verification | 2.42 (2.39–2.46) | 2.50 (2.46–2.54) |
  | needed to break even | 2.72 (2.71–2.73) | 2.58 (2.57–2.59) |
  | speed against no drafts | 0.89 (0.88–0.91) | 0.97 (0.95–0.98) |
  | prompts that get faster | 31% | 47% |

  Drafts help in the first 64 tokens (1.07 and 1.12 times the speed) and lose after them. They also help when a text has to be rewritten (1.12 and 1.14, 15 prompts) and, in MiniCPM5, in programs (1.18, 22 prompts; in LFM2.5 1.01). The speeds are calculated from the tokens and the time per verification; measured directly on the 24 timed answers, they are 0.90 and 0.96.

  For 111 and 162 of the 224 prompts, the answer was longer than 1,024 tokens, and we do not know the rest. That matters for MiniCPM5. Its loss shrinks along the answer, and the 62 answers that ended before the limit got faster (1.07). In LFM2.5, they did not (0.94).

  Drafts also changed the text of 2 and 19 of the 24 timed answers, although no kernel here has the loss of precision described above. In MiniCPM5, the first change came after 32 to 462 tokens. We think that rounding decides between two words that are almost equally likely, but did not test it.

To know what a kernel could reach, we measured what the GPU charges for single operations. Apple does not publish this; [metal-benchmarks](https://github.com/philipturner/metal-benchmarks) has done it for earlier chips. An integer addition takes about as long as a multiply-add, a conversion from an integer to a float about four times as long. A load of 16 bytes per thread takes about twice as long if they lie 64 bytes apart instead of in a row (1.2 to 2.3 times in five rounds, within 1 MB that is read again and again). `make gpu-costs` repeats this in under a minute.

#### A CPU core that stays awake

When llama.cpp has handed a step to the GPU, it lets the CPU sleep until the GPU has finished. On this Mac, that costs time. A [patch of its own](../src/llama_awake_b13728.patch) adds a setting, `GGML_METAL_WAIT_AWAKE`, that keeps one core awake while it waits. The same program with and without the setting, 16 prompts, answers of 512 tokens:

| | | ms per token, asleep → awake | Speed | Energy per token, whole computer |
|:--|:--|--:|:--|:--|
| LFM2.5-8B-A1B | llama.cpp b13728 | 9.07 → 8.54 | 1.063 (1.060–1.066) | 1.004 (0.993–1.014) |
| | with our four patches | 8.60 → 8.10 | 1.062 (1.058–1.065) | 1.013 (1.007–1.019) |
| | and three drafts | 9.80 → 9.40 | 1.043 (1.041–1.045) | 1.030 (1.007–1.054) |
| MiniCPM5-15B-A2.5B | llama.cpp b13728 | 15.14 → 14.30 | 1.058 (1.054–1.063) | 1.016 (1.005–1.028) |
| | with our four patches | 13.18 → 12.40 | 1.063 (1.061–1.066) | 1.026 (1.014–1.039) |
| | and three drafts | 14.00 → 13.48 | 1.040 (1.035–1.045) | 1.031 (1.017–1.046) |

- **The setting does not change the answers:** they are the same, token by token, in all 96 comparisons.
- **It costs about 3 W** for the whole computer, and 0 to 3% more energy per token on average. By our criterion, four of the six use more energy, and two hardly differ.
- **In single steps, measured outside the server,** the time from start to end shrinks by 1.5 to 7.4%, but the GPU time only by 0.1 to 3.7%. DRAM reads stay the same. We do not know why the GPU gains less there.
- **All five patches together, without drafts,** are 1.12 (LFM2.5) and 1.22 (MiniCPM5) times as fast as llama.cpp b13728 in this run. We had fixed no criterion for this comparison.
- **It should help less when other programs keep the CPU busy anyway.** In a trial, an unrelated program on one fast core had nearly the same effect. Four slow cores had almost none (0.5%).
- **Why the GPU gets faster:** mainly because of data that stay in the caches of the sleeping core ([next section](#why-the-gpu-is-slower-while-the-cpu-sleeps)). The table above also includes the shorter gaps between the steps.
- **Others saw the effect before.** Light background work makes MLX faster on an M4 ([The Gap Is the Loop](https://neurips.cc/virtual/2026/171323); we could read only the abstract). It blames the gaps between the steps of the GPU, and closes them by handing over the next step early. In our trials, more than half of the time saved was time in which the GPU works: 0.33 of 0.52 ms per token in LFM2.5, 0.55 of 0.93 ms in MiniCPM5, and 0.89 of 1.32 ms per verification with three drafts in LFM2.5.

#### Why the GPU is slower while the CPU sleeps

While the CPU sleeps, the GPU works more slowly. In our test, the main cause is what the core that wrote the commands still holds in its caches. If that core first drives these data out and then sleeps, the GPU is almost as fast as with an awake core.

We tested this in a changed copy of our server. It writes the commands for eight tokens at once, in 2 to 3 ms, and then has about 45 ms (LFM2.5) or 73 ms (MiniCPM5) until the GPU is done. For each group of eight tokens, we chose at random what the CPU does. The table shows how the GPU time of tokens 3 to 8 changed, compared with a CPU that just sleeps. (During the first two, the reading competes with the GPU for DRAM.) In brackets: 95% intervals over 8 starts of the server, with about 3,000 groups per model. We dropped and repeated 1 of 17 starts that another program disturbed, by criteria fixed in advance.

| | What the CPU does | What it tests | LFM2.5 | MiniCPM5 |
|:--|:--|:--|:--|:--|
| 1 | One fast core stays awake | the whole effect | −4.7% (−4.8 to −4.6) | −4.5% (−4.8 to −4.3) |
| 2 | The core that wrote the commands reads 96 MB of other data, which drives them out of its caches, then sleeps | do the data in its caches matter? | −4.3% (−4.4 to −4.2) | −4.2% (−4.5 to −4.0) |
| 3 | The same, but it reads before it writes the commands | are they older than the commands? | −0.9% (−1.1 to −0.7) | −1.0% (−1.2 to −0.9) |
| 4 | A slow core reads the 96 MB, and the fast ones sleep | does the reading itself help? | 0.0% (−0.2 to 0.1) | −0.2% (−0.4 to 0.0) |
| 5 | The core works about as long as in row 2, but reads nothing, then sleeps | does it help to sleep later? | 0.0% (−0.1 to 0.1) | 0.1% (0.0 to 0.2) |

- **What is left in the caches of that core is the main cause,** by criteria fixed in advance. Row 2 brings 91 and 93% of what an awake core brings, and rows 4 and 5 bring nothing. We did not check directly what was still in the caches. In trials, the effect grew slowly with the amount read, up to 48 MB, without a step at the 16 MB of the shared cache. Something else may bring the rest.
- **More than half of the effect comes from what the core wrote in those 2 to 3 ms,** the commands included: 72 and 70%, row 2 less row 3. Row 3 still brings about a fifth. That may come from older data in the caches, but we did not check.
- **It is no better than an awake core.** The reading slows down the first token, so the GPU takes about 1% longer for eight tokens. That is why we do not use it.
- **The awake core** almost always shared its cache with the core that wrote the commands, so we cannot say whether any fast core would do.
- **We do not know where in the chip the GPU waits.** Perhaps its reads have to check the caches of the sleeping core. Related effects are known: on [an older AMD chip](https://chipsandcheese.com/p/amds-pre-zen-interconnect-testing), the GPU gets less bandwidth on the path that checks the caches of the CPU, and an [NVIDIA patent](https://patents.google.com/patent/US7991939B1/en) from 2006 wakes the CPU before the GPU reads from memory, because a CPU that wakes up in the meantime holds up the reading. In a short search, we found nobody who traced the effect to the caches on Apple's chips.
- **Old commands are no way out.** Inside llama.cpp, running the same commands again gained only 1.8% in a trial, probably because the GPU runs such commands more slowly.

`make asleep` builds everything and measures for about 8 minutes. The [patch](../src/llama_asleep_b13728.patch) is for this experiment only.

#### Eight tokens in a row

To write a token, llama.cpp multiplies the last state of the model with the whole output matrix, scores about 130,000 entries of the vocabulary, and lets the CPU pick one. The matrix takes 215 MB in LFM2.5 and 219 MB in MiniCPM5: 20 and 14% of what a token reads. A [patch](../src/llama_chain_b13728.patch) changes this:

1. **The GPU picks the token itself,** and goes on with the next one. It takes eight steps before the CPU looks again.
2. **A small table proposes entries.** It is the best approximation of the output matrix with 256 columns, for states that the model had while it answered 32 other texts ([word_table.py](../src/word_table.py)). In 4 bits, it takes under 20 MB. The GPU scores the 4,096 best entries with the rows of the real matrix, which are another 7 MB.
3. **One read of the whole matrix checks all eight.** The GPU keeps the eight states and multiplies them together. If the table missed the best entry, the patch takes the right one, and goes back to that place.

Every version below ran the same 16 texts, with 512 tokens each. "Ours" is all our patches, a CPU core that stays awake, and one token at a time:

| | ms per token | Speed | Energy per token, whole computer |
|:--|--:|:--|:--|
| **LFM2.5-8B-A1B** | 7.28 | | |
| against ours | 8.16 | 1.118 (1.110–1.125) | 0.873 (0.861–0.885) |
| against eight in a row that read the whole matrix each time | 7.97 | 1.093 (1.087–1.099) | 0.870 (0.848–0.892) |
| against llama.cpp b13728 | 9.24 | 1.261 (1.247–1.275) | 0.697 (0.678–0.716) |
| **MiniCPM5-15B-A2.5B** | 11.16 | | |
| against ours | 12.44 | 1.115 (1.103–1.126) | 0.906 (0.898–0.914) |
| against eight in a row that read the whole matrix each time | 11.74 | 1.052 (1.042–1.062) | 0.922 (0.914–0.930) |
| against llama.cpp b13728 | 15.05 | 1.346 (1.334–1.358) | 0.735 (0.723–0.747) |

- **The answers stay the same as ours:** in all 16 texts, token by token, for both models. Those of b13728 differ from ours in 15 of 16 texts. Our kernels round differently, and the repair below also changes how prompts are read. A later trial separates the two: with only this repair, 14 (LFM2.5) and 2 (MiniCPM5) of the 16 answers of b13728 are the same as here.
- **Two things help:** not waiting for the CPU brings 1.02 (LFM2.5) and 1.06 times the speed, for which we had fixed no criterion, and the table 1.09 and 1.05 times.
- **DRAM delivers less, by as much as calculated:** 162 MB per token less in LFM2.5 (15%) and 165 MB in MiniCPM5 (10%).
- **The table missed 2 of 8,200 tokens** in LFM2.5, and 18 of 8,234 in MiniCPM5. Each miss costs the steps after it, and in LFM2.5, the steps before it run again.
- **It has limits.** This patch only works if you always take the most likely token; a later one also covers [sampling](#with-sampling). Both are only for the two models here, whose output matrix is in Q6_K. Text arrives eight tokens at a time. If an answer ends early, up to seven steps are wasted; our texts were chosen so that this never happened. We measured with a [program of our own](../src/chain_load.cpp); a later patch brings it [to llama-server](#the-same-in-llama-server), where the server needs about 73 MB (LFM2.5) and 83 MB (MiniCPM5) more memory at its peak, not counting the file of the model.
- **The parts are known.** Proposing entries with a small matrix goes back to [SVD-Softmax](https://papers.nips.cc/paper/2017/hash/4e2a6330465c8ffcaa696a5a16639176-Abstract.html) (2017); [FlashHead](https://arxiv.org/abs/2603.14591) searches clusters of entries instead. A [fork of llama.cpp](https://github.com/CambrianTech/sage/pull/178) scores in two passes on Metal. Others prove after every token that the pick is right ([knlp.io](https://knlp.io/lm_head_decode.html), and a [pull request](https://github.com/ddalcu/mlx-serve/pull/1970) for mlx-serve that was closed without being merged). llama.cpp has an experimental option to pick tokens on the GPU (`--backend-sampling`), and MLX can hand over steps early (`async_eval`). To write ahead, check later and go back is the idea of speculative decoding; here, the draft comes from the same model, with a small table in place of its output matrix. We did not find this combination elsewhere, in a search that cannot be complete.
- **One line repairs llama.cpp.** Its GPU code unpacked Q4_K weights with a division in half precision, which changed answers of MiniCPM5 once the GPU read the embeddings. [ggml-org/llama.cpp#34347](https://github.com/ggml-org/llama.cpp/pull/34347) had found and fixed this before us; the patch contains the same fix.

While this ran, the same Mac was also used to edit text and to search. We dropped and repeated 9 of 73 runs that other programs disturbed, by criteria fixed in advance. `make chain` builds everything, makes the tables, and measures for about 20 minutes.

#### A step in fewer stages

To write one token, llama.cpp gives the GPU a few hundred operations. Between the products with the matrices, most are tiny: a norm, an addition, a softmax. But most of them need the result of the one before, so the GPU has to wait until the last thread of a stage has finished. In LFM2.5, that happens 387 times per token, in MiniCPM5 547 times. (We counted the barriers that the program gives to Metal.)

In our trials (no criterion fixed, tools not published), such a wait cost about 0.47 µs for each time that a thread waits for a load, one after the other, whatever the thread calculates. That suggests two things: fewer stages, and in each, loads that are sent off together. A [patch](../src/llama_stages_b13728.patch) does both:

1. **The products take over the small operations around them.** A product divides by the norm of its input, adds the residual, and prepares the next norm.
2. **The experts are two stages:** the first half of all chosen experts, and the second half with their weighted sum. The shared expert of MiniCPM5 joins them.
3. **The attention is one stage,** from the rotation to the new entries of the cache, the softmax and the gate. So is the short convolution of LFM2.5, together with the product before it.

149 and 196 waits per token remain. Every version below ran the same 16 texts, with 512 tokens each. "All" is the seven patches together, with eight tokens in a row; "stages" writes one token at a time, as llama.cpp does:

| | ms per token | Speed | Energy per token, whole computer |
|:--|--:|:--|:--|
| **LFM2.5-8B-A1B**, all | 5.82 | | |
| against the same without this patch | 7.28 | 1.250 (1.244–1.256) | 0.950 (0.931–0.969) |
| against llama.cpp b13728 | 9.26 | 1.586 (1.575–1.596) | 0.679 (0.672–0.685) |
| stages, against llama.cpp b13728 | 6.86, 9.26 | 1.350 (1.349–1.351) | 0.781 (0.776–0.788) |
| **MiniCPM5-15B-A2.5B**, all | 9.18 | | |
| against the same without this patch | 11.10 | 1.208 (1.196–1.220) | 0.967 (0.948–0.985) |
| against llama.cpp b13728 | 15.06 | 1.639 (1.625–1.653) | 0.707 (0.695–0.719) |
| stages, against llama.cpp b13728 | 10.19, 15.06 | 1.477 (1.471–1.483) | 0.778 (0.767–0.789) |

- **The answers differ from those of llama.cpp, but by no more than rounding.** The order of the additions changed. We let both versions read the same 16 texts and answers one token at a time, and compared the probabilities of the next token at 7,168 places. As a yardstick, we took our kernels reading whole texts at once, which rounds differently as well. The distance (KL divergence) from b13728 is below the yardstick for both models: 0.00008 against 0.00024 nats per token on average in LFM2.5, 0.00053 against 0.00088 in MiniCPM5, and the medians are below it, too. The texts are as likely as before, to within 0.0002 nats per token. Still, one different token changes all that follow: 1 of 16 answers in LFM2.5 and none in MiniCPM5 are the same as those of b13728.
- **In LFM2.5, most of the difference comes from half precision in llama.cpp,** by trials after the final run (no criterion fixed). There are two places:
  - *Whole prompts.* They go through code with the [known](https://github.com/ggml-org/llama.cpp/pull/34347) division in half precision that our patches repair. We repaired only this line in b13728. Then 13 of its 16 answers in LFM2.5 are the same as ours, at the same speed as before. In MiniCPM5 still none are, but they part later on the whole (median 67 instead of 52 tokens).
  - *The attention.* llama.cpp rounds the query to half precision, and our stage does not. We read three passages of this report, one token at a time, and scored 128 tokens after the first 128 and 512:

    | KL divergence in LFM2.5, nats per token, after 128 and 512 tokens | from b13728 | from b13728 without flash attention, which does not round the query |
    |:--|:--|:--|
    | b13728 | | 0.0021, 0.0031 |
    | with this patch | 0.0022, 0.0029 | 0.00003, 0.0007 |
    | with this patch, query rounded on purpose | 0.0003, 0.0001 | |

    Our other patches alone stay closer to b13728 (0.0003 after 128 tokens), but this patch is closer to the more precise way. In MiniCPM5, rounding the query hardly changes the distance (0.0019 and 0.0014 from b13728 without it, 0.0018 and 0.0015 with it): other rounding matters more there. How far the probabilities move depends on the text: in these passages, many times as far as in the answers above.
- **Eight tokens in a row change nothing more:** with this patch, they are the same as one at a time, in all 16 texts for both models.
- **DRAM delivers as much as before** (1.00 times). Against b13728, all patches together read 15% less in LFM2.5 and 9% less in MiniCPM5, because of the output matrix.
- **We did not separate the causes.** Besides fewer waits, the patch brings other shapes of the products, loads that are sent off together, and one line that keeps the scheduler from waiting for the GPU to copy an empty input. In LFM2.5, this line saves about 0.25 ms per token (a trial).
- **The computer draws more power while it writes faster:** 52 instead of 43 W in LFM2.5, 51 instead of 44 W in MiniCPM5, compared with the same without this patch. That is why the energy per token falls by only 5 and 3%.
- **It also helps with tokens drawn at random.** In a trial with four prompts in llama-server, without the eight in a row, one after the other, answers of 300 tokens came 1.32 to 1.34 times as fast as from b13728 in LFM2.5, and 1.52 to 1.53 times in MiniCPM5, both with the most likely token and with tokens drawn at random. We had fixed no criterion. A [later measurement](#with-sampling) gave 1.32 and 1.48 times.
- **DRAM is not far away.** The bytes alone would take 4.7 ms per token in LFM2.5 and 7.4 ms in MiniCPM5, at the 193 GB/s that a large matrix product reached while the CPU was busy too. A loop that only reads has reached up to 202 GB/s, which would make these times 4% shorter.
- **It has limits.** Without the eight in a row, it also works if you draw tokens at random. It is only for these two model families on Metal, with weights in Q4_K or Q6_K and one text at a time; in other settings, such as LoRA or a cache split by sequence, the patch takes the usual way or stops. The criterion covers 448 tokens of each answer. In a trial with long prompts in llama-server, the patch was 1.29 (LFM2.5) and 1.49 times (MiniCPM5) as fast as b13728 after 128 tokens, and 1.27 and 1.37 times after 8,192. The shapes are those that were fastest on this GPU.
- **The ideas are known.** Norms after the product: [FlashNorm](https://arxiv.org/abs/2407.09577). Merged kernels: [Mirage](https://arxiv.org/abs/2405.05751), [metal-megakernels](https://github.com/KevGomes1403/metal-megakernels), and [BaseRT](https://arxiv.org/abs/2607.00501), which reports up to 1.56 times the speed of llama.cpp on an M3 and an M4 Pro with other models. A fork of llama.cpp puts norms and residuals into the products, and norm, rotation and the new keys into one kernel ([first version](https://github.com/tetherto/qvac-fabric-llm.cpp/pull/397), with other changes: +18.4% for Qwen3-4B, +5.6% for a mixture of experts, on an M3 Ultra; [merged version](https://github.com/tetherto/qvac-fabric-llm.cpp/pull/413): +2.6% for another model). We claim no new idea. Our trials of what a wait costs guided the shapes.

An audit before the final run found a setting in which the patch gave wrong answers without a word, a cache split by sequence; it now takes the usual way there. After the run, we added two more such conditions, and checked with four texts per model that the patch still writes the same tokens as in the final run. A third came later: the whole model has to be on the GPU. We dropped and repeated 7 of 71 runs that other programs disturbed, by criteria fixed in advance; counting them instead changes no ratio by more than 0.005. `make stages` builds everything and measures for about 30 minutes.

#### The same stages, found in any model

The patch above was written by hand into the files of two models. A [second one](../src/llama_merge_b13728.patch) deletes that part and looks for the same steps in the graph that llama.cpp builds for any model, right before the GPU gets it. It does not ask for the name of the model. Where a step does not have the right shape, it stays as it was.

For the two real models, the result is almost as fast as the version by hand: 1.002 times (1.000–1.005) in LFM2.5 and 0.990 times (0.984–0.996) in MiniCPM5, with eight tokens in a row. In LFM2.5, all 16 answers are the same as with that version. In MiniCPM5 3 of 16 are, because rounding differs and a close choice then falls the other way. The new version now takes the place of the old one, also in `make serve`. The speeds at the top of the README, and those of the server below, still come from the old one: for MiniCPM5, that is 109 tokens per second instead of 107.

We also timed models with the sizes of four well-known ones. Their weights are placeholders, blocks from LFM2.5, so the choice of experts is not realistic. One token at a time, with at most 192 tokens of context, ms per token:

| Shape | llama.cpp b13728 | our other patches | with merged steps | against b13728 |
|:--|--:|--:|--:|:--|
| Llama 3.2 3B | 14.30 | 13.26 | 12.14 | 1.176 (1.169–1.182) |
| Qwen3 4B | 18.81 | 17.38 | 15.42 | 1.219 (1.218–1.221) |
| OLMoE 1B-7B | 6.78 | 5.71 | 5.10 | 1.323 (1.305–1.341) |
| Qwen3 30B-A3B, only 8 of 48 layers | 4.45 | 3.94 | 3.48 | 1.279 (1.277–1.280) |
| *LFM2.5-8B-A1B, the real one* | 9.10 | 7.95 | 6.67 | 1.363 (1.343–1.383) |
| *MiniCPM5-15B-A2.5B, the real one* | 14.73 | 12.11 | 9.94 | 1.475 (1.460–1.490) |

- **The scores were compared for 158 kinds of small models,** all that the tests of llama.cpp can make, with merged steps against without, both on the GPU. They have random weights in two formats, and read a text in five ways. 154 of them work one token at a time, and in 152, at least one step was merged.
- **The first run missed our criterion.** One kind of model differed by 11% more than allowed. The reason was not the patch: llama.cpp rounds the query of the attention to half precision, our stage does not, and the limit had not taken that into account. Without this rounding in llama.cpp, the difference became 600 times smaller. We corrected the limit, had it audited, and repeated this comparison, but not the timings. All 3,090 passed, 3,070 of them with other random weights. By the old limit, the same kind of model would have missed again.
- **Not every model gains as much.** In our trials, which are not in `results/`, the attention of about 100 kinds had the shape that the patch knows. That of GLM, gpt-oss and Gemma 3, for example, does not. There it merges only the other steps. The eight tokens in a row still need a table made for each model.
- **Finding the steps takes about 1 ms,** in one of these trials, and llama.cpp uses a graph again for the next tokens: it made 9 graphs for 96 tokens.
- **Other programs disturbed 14 of the 222 timed runs.** We dropped and repeated them, by criteria fixed in advance. Counting them instead changes no ratio by more than 0.004.
- **The idea is known.** Compilers merge operations in a graph, for example [DNNFusion](https://arxiv.org/abs/2108.13342), and llama.cpp does so for some neighboring ones.

#### The same in llama-server

A server has to do more than our test program: an answer can end within the eight tokens, the next question continues from the cache that the last answer left, and some settings do not allow eight in a row at all. [One more patch](../src/llama_server_b13728.patch) takes care of that. We compared three servers, each for one user at a time and with the most likely token: llama.cpp b13728, ours one token at a time, and ours with [eight in a row](#eight-tokens-in-a-row). Ours has the first eight patches and both switches, `GGML_METAL_WAIT_AWAKE=1` and `LLAMA_STAGES=1`. Each wrote 16 long answers of up to 512 tokens, timed from the first token to the last, and 48 answers to short questions, timed with the reading of the question:

| | ms per token | Speed, long answers | Energy per token, whole computer | Speed, short questions |
|:--|--:|:--|:--|:--|
| **LFM2.5-8B-A1B**, eight in a row | 5.85 | | | |
| against ours, one at a time | 6.84 | 1.174 (1.156–1.192) | 0.851 (0.816–0.887) | 1.118 (1.102–1.134) |
| against llama.cpp b13728 | 9.08 | 1.552 (1.544–1.559) | 0.698 (0.686–0.709) | 1.551 (1.485–1.620) |
| **MiniCPM5-15B-A2.5B**, eight in a row | 9.25 | | | |
| against ours, one at a time | 10.17 | 1.088 (1.063–1.114) | 0.911 (0.885–0.939) | 1.075 (1.063–1.088) |
| against llama.cpp b13728 | 15.15 | 1.620 (1.583–1.659) | 0.719 (0.698–0.742) | 1.618 (1.460–1.792) |

The ratios are averages over eight blocks of runs, with 95% intervals in brackets. They can differ a little from the ratio of the two times.

- **Eight in a row did not change the answers of our server:** all long and short answers are the same as one at a time, for both models. So are 29 conversations that end, continue or change an answer in many ways, even when we damaged the small table on purpose so that it misses more tokens.
- **They differ from those of b13728** because of rounding, as above: no long answer is the same, and about half of the short ones are. Our short answers were also about 3% shorter. Per token, calculated afterwards, the short questions are 1.50 and 1.61 times as fast.
- **It has limits.** It is for one user at a time (`-np 1`, which `--chain` sets by itself; see [the patches](#the-patches) for the switches). With tokens drawn at random (but see [below](#with-sampling)), penalties, a grammar or other settings that need more than the most likely token, it writes one token at a time by itself. Text arrives eight tokens at a time, about every 47 ms in LFM2.5 and 74 ms in MiniCPM5. The answers to the short questions had 160 to 183 tokens on average. In trials, an answer of 26 tokens was slower than one at a time, and a list of primes in LFM2.5 gained nothing, because the table missed too often.

An audit before the final run found that the server crashed together with `--context-shift`. We repaired that and added it to the conversations. While this ran, the same Mac was also used to edit texts and to take screenshots. We dropped and repeated 18 of 66 runs that other programs disturbed, by criteria fixed in advance. Counting the first run of each instead changes no ratio of times by more than 0.02 and one ratio of energy by 0.04 (LFM2.5, against ours one at a time: 0.891 instead of 0.851). No verdict changes. `make server` builds everything and measures for about 30 minutes.

#### With sampling

By default, `llama-server` draws the next token at random from the likely ones, and the makers of both models recommend that, too. Eight in a row works there as well, with a [ninth patch](../src/llama_draw_b13728.patch). The random numbers do not depend on the model, so the CPU can draw the next eight in advance. The GPU uses them to guess each token from the small table, with the same penalties, top-k, top-p, min-p and temperature. After eight tokens, the real output matrix gives all scores, and llama.cpp's own sampler on the CPU draws each token again from them, with the same random numbers. Only what the CPU draws goes into the answer; at the first difference, the rest is thrown away.

We compared three servers as above, ours now with all nine patches. There were 16 long texts that no earlier test had used and the same 48 short questions. The settings are from the model cards: for LFM2.5 temperature 0.2, top-k 80 and a repetition penalty of 1.05, for MiniCPM5, in its thinking mode, temperature 1.0, top-p 0.95 and no min-p. What the cards do not mention stayed as in llama.cpp.

| | ms per token | Speed, long answers | Energy per token, whole computer | Speed, short questions |
|:--|--:|:--|:--|:--|
| **LFM2.5-8B-A1B**, eight in a row | 6.08 | | | |
| against ours, one at a time | 7.04 | 1.158 (1.148–1.168) | 0.881 (0.850–0.914) | 1.111 (1.098–1.125) |
| against llama.cpp b13728 | 9.30 | 1.526 (1.515–1.537) | 0.710 (0.692–0.728) | |
| **MiniCPM5-15B-A2.5B**, eight in a row | 9.57 | | | |
| against ours, one at a time | 10.16 | 1.067 (1.044–1.091) | 0.930 (0.901–0.960) | 1.073 (1.063–1.082) |
| against llama.cpp b13728 | 15.13 | 1.582 (1.550–1.614) | 0.719 (0.704–0.734) | |

- **Eight in a row did not change the answers of our server:** all 32 long and 96 short answers are the same as one at a time. So are 72 conversations per model with other settings, also with a damaged table; 28 of them have to go one at a time, and do. Because eight tokens at once round a little differently than one, a different token is possible, by calculation once in about 1.5 to 2.5 million tokens.
- **Against b13728, there is no ratio for the short questions.** With random numbers, a small difference in rounding leads to another answer of another length.
- **It has limits.** Top-k has to be between 1 and 100, penalties may look back at most 64 tokens, and the samplers have to stay in their usual order. With other settings, the server writes one token at a time by itself. One at a time, ours was 1.32 (1.312–1.324) and 1.48 times (1.469–1.495) as fast as b13728 here. We timed one setting per model, with one seed, and in MiniCPM5 the gain over one at a time varies with the text, from 1.02 to 1.10. The server needs 77 and 96 MB more memory at its peak than one at a time. In a trial, the other settings that we tried were 1.10 to 1.15 times as fast as one at a time.
- **The idea is known.** Guessing with random numbers that are fixed in advance, and checking with the same ones, was described [in 2020](https://arxiv.org/abs/2002.09928) and for speculative decoding [in 2024](https://arxiv.org/abs/2408.07978). There are versions for [vLLM](https://github.com/vllm-project/vllm/pull/70842) (open) and in a [fork of llama.cpp](https://github.com/routhjim/llama.cpp-lab/pull/26). That fork reports that one random number per token, as we use it, did not help its draft model, because the two sides had different candidates; it uses one random number per candidate instead, and that helped. Here, one per token works: the guess comes from the same model, with exact scores for 4,096 candidates.

An audit before the final run found that one setting, `backend_sampling`, gave wrong tokens; the server now writes one at a time there. We dropped and repeated 5 of 53 runs that other programs disturbed, by criteria fixed in advance; counting them instead changes no ratio by more than 0.01. `make draws` builds everything and measures for about 30 minutes.

#### Reading the prompt

All speeds above are for writing the answer. The server reads a prompt in pieces of up to 512 tokens, and there our kernels have little to do. We let llama.cpp b13728 and our server, with all patches, read the same prompts, and started each server 8 times (in brackets: 95% intervals):

| Time to read a prompt, b13728 → ours | LFM2.5 | Speed | MiniCPM5 | Speed |
|:--|--:|:--|--:|:--|
| 128 tokens | 167 → 159 ms | 1.052 (1.048–1.056) | 253 → 250 ms | 1.010 (1.005–1.016) |
| 512 tokens | 455 → 446 ms | 1.020 (1.015–1.024) | 753 → 753 ms | 1.000 (0.995–1.005) |
| 2,048 tokens | 1772 → 1760 ms | 1.007 (1.004–1.009) | 3275 → 3275 ms | 1.000 (0.995–1.005) |

- **It takes about as long as before.** In LFM2.5, the patches save 8 to 12 ms per prompt. The server reads the last four tokens of a prompt in a step of their own, so that it can save its state just before them, and our patches make such small steps faster. In three short trials without this split, most of the difference was gone. We cannot explain all of it.
- **DRAM is unlikely to set this speed.** Reading all weights from DRAM once would take about 27 ms in LFM2.5 and 47 ms in MiniCPM5. A piece of 512 tokens takes 17 and 16 times as long. We think that most of the rest is calculation on the GPU, but we did not count the bytes or break the time down.

We dropped and repeated 9 of 41 runs that other programs disturbed, by criteria fixed in advance; counting them instead changes no ratio by more than 0.001. We measured up to 2,048 tokens of plain text, one prompt at a time, not conversations. `make reads` builds everything and measures for about 10 minutes.

### 5. Which bank and which row

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/banks-dark.svg">
    <img src="../assets/banks-light.svg" width="760" alt="Histogram of the time until two reads that were sent together are both back, on a logarithmic scale. Almost all pairs take about 151 ns. A separate group, one pair in 258, takes 58 ns longer.">
  </picture>
</p>

A bank of DRAM can keep one row open. Two reads that need different rows of the same bank have to wait for each other, and that shows: one random pair in 258 takes 58 ns longer. A 256-bit bus of LPDDR5 has 16 channels with 16 banks each, 256 in total, and the standard allows a new row in the same bank after about 60 ns.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/rows-dark.gif">
    <img src="../assets/rows-light.gif" width="760" alt="Illustration. The 64 blocks of a page of 16 KB go to 64 different banks out of 256. The next three pages use the rows that the first one opened. Another page that needs the same banks but other rows has to wait.">
  </picture>
</p>

Physical addresses are hidden from programs, but conflicts give the map away:

- **A page spans 64 banks.** Any two pages either never collide, or each block of 256 bytes in one collides with one block in the other. This sorts all but 160 of 16,384 pages into four groups. For pairs of sorted pages that were not used to build the map, it predicts the collisions in 99.9% of the cases, and their absence in 99.8%.
- **A row continues in the neighbouring pages.** Among the pages of the buffer, 1,459 runs of four (36% of all pages) follow one pattern; we take them for neighbours in physical memory. Block *b* of the first page is in the same bank as blocks *b*⊕9, *b*⊕6 and *b*⊕15 of the next three, but they do not collide (31 exceptions in 5,080 pairs of pages), so they share a row. Outside these runs, too, nearly all neighbouring pages that share banks without colliding have one of these three offsets (3,504 of 3,519). The four blocks make up 1 KB. A row of LPDDR5 holds 2 KB, and we could not settle what fills the other half (`make whole-rows`). It seems to be four pages from elsewhere, with the blocks *b*⊕16, *b*⊕22, *b*⊕25 and *b*⊕31: whenever two pages that are not neighbours shared a row, their blocks differed by one of these. But other programs disturbed the last run. One of its two halves missed our criterion for the map of the banks, and too few rows had all eight of their pages in the buffer (13, where we had asked for 30 in each half).
- **A page seems to spread over all 16 channels, 1 KB on each.** We let the GPU read only 16 of the 256 banks. When our rule puts all of them on one channel, they reach 12.4 to 12.7 GB/s together, and a channel of 16 bits carries at most 12.8 GB/s. When it puts them on four channels, they reach 20 to 24 GB/s. The 32 banks of any two channels reach 24 to 25 GB/s. The rule: a page consists of 16 aligned pieces of 1 KB, and each of them is on another channel. It met all limits that we had fixed in advance, in three new buffers of 256 MB. A fourth run did not count, because other programs read memory at its end. That these are channels is an inference from the limit and their number. Some channels also slow each other down a little, and we do not know why (`make channels`).
- **The two halves of a block belong together.** With shuffled pieces of 128 bytes instead of 256, DRAM needs about 1.6 W more at the same traffic if each thread reads 128 bytes, but only 0.5 W more if each reads 32. So the difference is not simply the price of opening a row once more, as we first thought. The whole computer shows it too: 1.35 W (0.89–1.81) between pieces of 128 bytes and of 2 KB, with 128 bytes per thread.

### 6. What a better order could still save

With the map, the GPU can read the same blocks four at a time from one row, or in other orders. The last column compares each order with a matrix-vector product at the same GB/s. That product reads its weights two matrix rows at a time, as llama.cpp does.

| Order of the same blocks | GB/s | DRAM sensor | Above the matrix-vector product |
|:--|--:|--:|--:|
| four blocks of one row at once | 169 | 5.3 W | 0.0 W |
| four blocks of the same pages at once, but of other rows | 171 | 6.1 W | +0.8 W |
| each block by itself, shuffled | 191 | 6.4 W | +0.6 W |
| in order, 128 bytes per thread | 189 | 6.3 W | +0.4 W |
| in turns of 4 KB from four pages | 181 | 6.0 W | +0.4 W |

- The other orders need 0.4 to 0.8 W more. The matrix-vector product avoids that without knowing the map, and it is 11% faster than the order made for the rows.
- Reading in order is not enough by itself: the simple loop needs 0.4 W more. In a later test with a similar loop, this depended on how much each thread reads: 0.5 W more with 128 bytes, 2.2 W with 512, and nothing with 32. With 512 bytes, 0.4 W is left when 32 threads take turns, so that neighbours are read together, but that loop is 14% slower. With 128 bytes, 0.3 W is left. We did not find out why (`make neighbours`).
- Reading four neighbouring pages in turns was our idea for using the rows without a map. It did not work in this form.
- By the limits fixed in advance, both runs failed to confirm that reading a row at once saves the cost of opening it. The second and the third order should have needed the same energy per byte; they differ by 1.8 and 1.9 pJ where 1.65 was allowed.

So how far are real models from that product?

| Load | DRAM sensor | Above the matrix-vector product | Share of the computer's power |
|:--|--:|--:|--:|
| Qwen2.5-3B, 8 bits, one token | 4.4 W | −0.06 to −0.03 W | 0% |
| Qwen2.5-3B, 8 bits, five tokens | 4.3 W | +0.24 to +0.26 W | 0.7% |
| Qwen2.5-3B, 4 bits, one token | 3.9 W | −0.02 to 0.00 W | 0% |
| Qwen2.5-3B, 4 bits, five tokens | 3.3 W | +0.60 to +0.62 W | 1.9% |
| LFM2.5-8B-A1B, no drafts | 3.7 W | +0.11 to +0.13 W | 0.3% |
| LFM2.5-8B-A1B, three drafts | 2.9 W | +0.21 W | 0.5% |
| MiniCPM5-15B-A2.5B, no drafts | 3.2 W | −0.03 to 0.00 W | 0% |

The share is small even where the reads are inefficient: with 4 bits and five tokens, DRAM needs 8 pJ per byte more than for the product, but it delivers only 75 GB/s.

These shares compare with that product, not with a perfect order. We cannot say how much a perfect order would save: an earlier estimate here (at most 2.4%) relied on a price per row opening that the later test did not support.

Speed has little to gain either: shuffling every 128 bytes within 64 MB keeps 95% of the bandwidth. One thing does hurt. Shuffled over 256 MB or more, the bandwidth falls to 23 to 42%. The reason is probably that the GPU has to look up where the pages are. It behaves as if it remembered the addresses of about 1,000 blocks of 128 KB, eight pages each. With that assumption, we predicted 45.5 GB/s for reading every 2nd, 4th or 8th page of 1 GB, and 79.6 GB/s for every 32nd, and measured 45 and 79 (`make page-units`). The number of blocks is rough (800 to 1,500), and we do not know where the GPU keeps them. Two tests with 256 bytes in a row were about 30% slower than the formula. Models should hardly suffer from this, because they read each matrix in order, but we did not measure that in a model. Pieces of 1 KB shuffled over 1 GB, the most we tested, were as fast as within 64 MB.

**In practice, on this machine:** read fewer bytes, not the same bytes in a cleverer order. Going from 8 to 4 bits per weight helps directly as long as tokens come one at a time. Before adding drafts to a 4-bit model, measure.

## Profile your own code

Run `make profile-example` once; it builds the tools and installs MLX. Then write a script with a dictionary of functions. Each does one step and waits for its result; [this example](../examples/quantized_matmul.py) multiplies large matrices.

```python
steps = {"8 bits, 1 token": lambda: mx.eval(model(token))}
```

```bash
uv run python -m dram_per_token.profile examples/quantized_matmul.py
```

```text
step              GB read   step ms    GPU ms  GB/s while running  share of DRAM
8 bits, 1 token     2.140     11.77     11.00               194.6  1.096 (95% 0.954-1.178): MOSTLY DRAM
8 bits, 8 tokens    2.144     12.84     12.03               178.2  0.988 (95% 0.852-1.060): MOSTLY DRAM
4 bits, 1 token     1.133      6.69      5.87               193.0  1.026 (95% 0.928-1.101): MOSTLY DRAM
4 bits, 8 tokens    1.135     11.18     10.28               110.4  0.071 (95% 0.064-0.081): MOSTLY NOT DRAM
```

"GB read" is counted, not calculated from the shapes. "Share of DRAM" compares two runs: in one, four CPU cores take bandwidth away; in the other, they run the same instructions on their caches. Near 1, the step slows down as much as a loop that only reads. Near 0, it does not notice.

A high share means that the step suffers when others use DRAM. It does not promise that fewer bytes make it as much faster: with 8 tokens, 4 bits read 47% less than 8 bits and save 15% of the GPU time.

Use `--python` to run the script with your own environment, which needs MLX and NumPy.

## How it is measured

- **Bytes** come from the memory controller's counters, through IOReport, a private macOS interface that needs no root. Loads of 1 GB are counted within 1%. In the experiments behind findings 1 to 4 and in the profiler, a known load runs alongside, and the measurement is void if it is off by more than 5%. The power and energy runs, the animation, and the answers in finding 4 and in the breakdown of finding 3 were recorded without it.
- **Limits first.** The pass and fail limits of every experiment behind these findings were committed before its final run. For some of them, a trial had already shown what to expect. The first test for banks failed because of a timing fault and was repeated, and the reference load of finding 6 was replaced after its first run. The [notes](specs/2026-12-26-dram-per-token-design.md) say where, and keep the failed predictions and void runs.
- **Noise.** The order of the runs behind the findings is random, with three exceptions that ran one setting after the other: the numbers of bits in the figure on GPU time, the numbers of drafts in the share of DRAM, and the models in the second table of finding 6. For the bytes of findings 1 to 4, what moves while nothing runs is subtracted, and rounds disturbed by other programs are repeated by a fixed rule. For the answers of finding 4 and of the breakdown in finding 3, we looked for other programs only before and after each block of eight. The power figures are simpler: 6 seconds per run in findings 5 and 6, and 13 to 25 seconds for the energy per token. All traffic counts, and nothing is subtracted.
- **Review.** Two AI agents that had not done the work recomputed the numbers from the raw data and went through this text. They found, among other errors, the experts in finding 3 overestimated and an unfair comparison in finding 6; these are corrected. Two more looked for what the project had overlooked, which led to finding 4. Three others audited that finding: its numbers, its kernels, and the comparison with the newer llama.cpp. Another two went through the part that is under way, before its final measurement: the text and the limits, and the third patch. One more recomputed the results of that measurement and found errors in how we had described the runs that do not count; these are corrected.

## Running it

You need an Apple silicon Mac on mains power, the Xcode command line tools and [uv](https://docs.astral.sh/uv/). Only the M2 Pro has been tested. Close other programs first; an experiment stops without a verdict if the machine is too busy.

```bash
make accuracy                # counters against loads of known size
make profile-example         # the profiler; installs MLX
make banks page row-mates channels  # finding 5, and the first table of finding 6
make scatter units blocks sensor page-table page-units neighbours
make dram-share bits         # findings 1 and 2; downloads 3.6 GB of models
make moe moe-share moe-time  # finding 3; downloads 15.5 GB and builds llama.cpp
make kernels expert-format   # finding 4; builds llama.cpp a second time, with the patch
make kernels-new             # finding 4 in b13728; also downloads that build and compiles it twice
make kernels-shared          # weights shared by two tokens; compiles b13728 once more
make kernels-few draft-models  # under way: kernels for 2 to 4 tokens, and draft models in 4 bits
make draft-texts             # under way: do drafts pay off up to 1,024 tokens?
make gpu-costs               # what instructions and loads cost on the GPU
make awake                   # a CPU core that stays awake
make asleep                  # why the GPU is slower while the CPU sleeps
make chain                   # eight tokens in a row, and the small tables for it
make stages                  # a step in fewer stages: all patches against b13728
make merged                  # the same stages, found in any model
make server                  # the same in llama-server
make draws                   # the same with sampling
make reads                   # how fast llama-server reads a prompt
make serve                   # no measurement: starts llama-server with all patches, for your own use
make trace                   # a timeline of findings 3 and 4; open results/timeline.json.gz in ui.perfetto.dev
make locality energy         # the second table of finding 6, and energy per token; needs all models
```

### The patches

They are made for llama.cpp b13728 and go on top of each other in this order:

| Patch | What it does | Switch |
|:--|:--|:--|
| [kernels](../src/llama_kernels_b13728.patch) | faster products for the experts of a few tokens | |
| [shared](../src/llama_shared_b13728.patch) | tokens that choose the same expert share its weights | |
| [few](../src/llama_few_b13728.patch) | products for 2 to 4 tokens | |
| [draft](../src/llama_draft_b13728.patch) | less unused work in the draft model | |
| [awake](../src/llama_awake_b13728.patch) | a CPU core stays awake while the GPU works; also works alone | `GGML_METAL_WAIT_AWAKE=1` |
| [chain](../src/llama_chain_b13728.patch) | eight tokens in a row, for programs that use the library | |
| [stages](../src/llama_stages_b13728.patch) | fewer stages per token; only with the default format of the KV cache (with `-ctk q8_0`, the program stops) | `LLAMA_STAGES=1` |
| [server](../src/llama_server_b13728.patch) | eight tokens in a row in `llama-server`, with the small table that `make serve` builds | `--chain 8 --chain-table FILE` |
| [draw](../src/llama_draw_b13728.patch) | the same with sampling | |
| [merge](../src/llama_merge_b13728.patch) | finds the stages in any model. Apply it after all the others: it removes the code of the stages patch, so that `LLAMA_STAGES` no longer does anything | `GGML_METAL_STAGES=1` |

Qwen2.5-3B is licensed for research and evaluation only ([license](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE)), and LFM2.5 has a license of its own. This repository contains no model weights.

## Limits

- One machine. Other chips have other buses, controllers and GPUs.
- Answers are 64 tokens long, except where finding 4 gives another length. They take the most likely token every time unless we say otherwise, and belong to prompts written for this project. Other prompts give other acceptance rates.
- For the mixtures of experts, these 64 tokens are only the beginning. Without drafts, 63 of 64 answers were still in the part where the model thinks. Beginnings are easier to draft: with three drafts, a verification brought 3.3 tokens over the first 16 tokens and 2.65 over tokens 33 to 64, in both models. Over longer answers, drafts pay off less than the tables say; the last point of finding 4 shows how much.
- The counters and power sensors are undocumented. The DRAM sensor (`PZD1`) was identified by comparing it with traffic, and with the whole computer for one pair of loads. For a second pair, the orders with and without shared rows, the whole computer showed the difference in one run (0.57 W, 0.10 to 1.01) but not in the repeat (0.11 W, −1.23 to 0.92).
- Rows and banks are inferred from time and power. The counters named after row openings do not follow the traffic. Which blocks share a row was timed for one pair of blocks per pair of pages; the rest follows if address bits are combined by XOR. That a page puts 1 KB into each of 16 channels is inferred from a limit of about 12.8 GB/s that sets of 16 banks share. A limit on how often a channel can open rows could give the same number.
- Metal reports the GPU time of a step 0.1 to 0.2 ms too short. That matters for steps under 5 ms.
- The breakdown in finding 3 was measured twice. In the first run, the server used slower CPU cores, and 16% and 12% of the additional time were without work on the GPU; by the limits fixed in advance, that run is void. We do not know why it differed. The slower cores came back in the measurement of the part under way, for LFM2.5 without drafts. The single steps behind finding 3 were also measured again, after the audit found a mistake in how their GPU time was added up; no verdict changed.
- MLX runs the dense model and llama.cpp the mixtures of experts. Do not compare times between them. MiniCPM5 and its draft fill 10 of 16 GB; 30 of its 456 runs were disturbed by other memory traffic and repeated.

## Related work

- Drafts that slow 4-bit models down on a Mac and speed up fp16 ones: [arXiv 2607.17283](https://arxiv.org/abs/2607.17283), from run times. Six drafting methods that all slow a 4-bit model down on an M2 Pro: [2610.31479](https://arxiv.org/abs/2610.31479). The same paper has new MLX kernels that make mixtures of experts 1.09 to 1.12 times faster on that chip without drafts, and, on a machine that the table does not name, take seven drafts for a dense 4-bit model from 0.99 to 1.13 times the speed without drafts. Slow 4-bit arithmetic for a few tokens at once: [MLX #3553](https://github.com/ml-explore/mlx/issues/3553).
- Experts of 2 to 16 tokens that take longer although DRAM delivers no more, as in finding 3: a [measurement on an M4](https://github.com/ggml-org/llama.cpp/pull/30047#issuecomment-6678466072) from November 2026, with synthetic weights and products of the experts only.
- Faster Metal kernels in llama.cpp: for the experts of a few tokens, [#34822](https://github.com/ggml-org/llama.cpp/pull/34822) (merged after v1.2.0) and [#30047](https://github.com/ggml-org/llama.cpp/pull/30047) (open); for other matrices, [#29869](https://github.com/ggml-org/llama.cpp/pull/29869) and [#35920](https://github.com/ggml-org/llama.cpp/pull/35920) (open).
- More experts per verification: [2506.20675](https://arxiv.org/abs/2506.20675), [2609.22156](https://arxiv.org/abs/2609.22156). Waiting outside the GPU: [MLX #4509](https://github.com/ml-explore/mlx/issues/4509).
- A comment in [llama.cpp #30047](https://github.com/ggml-org/llama.cpp/pull/30047) argues, from run times on an M4, that DRAM traffic does not set the cost per token. For Qwen2.5-3B at 4 to 8 bits, one token at a time, our counts say it does; for the mixtures of experts, only in part.
- Taking bandwidth away to see what suffers: [Bandwidth Bandit](https://doi.org/10.1109/CGO.2013.6494987), on CPUs. [agxprof](https://github.com/arjunrawal1/agxprof) also sorts Metal kernels into limited by memory or by arithmetic, from bytes that the user states.
- Timing row conflicts to find banks: [DRAMA](https://arxiv.org/abs/1511.08756), [Knock-Knock](https://arxiv.org/abs/2509.19568). Choosing layouts by their use of open rows, for GPUs with 3D-stacked DRAM: [TileDRAM](https://arxiv.org/abs/2610.23767).
- [metal-cost-probe](https://github.com/sady4850/metal-cost-probe) measures the costs of Apple GPUs from instructions to memory, including slower reads over larger ranges. [mactop](https://github.com/metaspartan/mactop) shows DRAM bandwidth live.

The working notes are in Japanese: the [experiments](specs/2026-12-26-dram-per-token-design.md) with all limits fixed in advance, and the [research log](research/2026-12-26-survey.md).

MIT license. The patches contain lines of [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT license, The ggml authors).

<!-- 最終更新: 2026-12-29 -->
