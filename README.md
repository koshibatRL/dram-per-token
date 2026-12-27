# dram-per-token

What DRAM does while a MacBook runs a language model, measured down to single rows and banks.

"LLMs are limited by memory bandwidth" is usually a guess from run time. This project counts the bytes that DRAM delivers, takes bandwidth away to see what slows down, and times pairs of reads to find out which addresses share a bank or a row. A small profiler does the first two for your own MLX code.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/race-dark.gif">
    <img src="assets/race-light.gif" width="760" alt="Animation of one answer of 64 tokens, generated in four ways, with the bandwidth at which the GPU reads DRAM. 8 bits, one token at a time: 214 GB in 1.24 s. 8 bits with 2 drafts per check: 119 GB in 0.93 s. 4 bits, one token at a time: 113 GB in 0.71 s. 4 bits with 2 drafts: 69 GB in 0.82 s.">
  </picture>
</p>

Drafts cut the bytes in both cases, but only the 8-bit model gets faster. The reasons are below.

## Findings

All of this was measured on one 14-inch MacBook Pro: M2 Pro, 16 GPU cores, 16 GB of LPDDR5, macOS 27.2.

| | | |
|:--|:--|:--|
| 1 | One token at a time, the bytes read from DRAM explain why Qwen2.5-3B is faster at 4 bits than at 8 | 1.89 times fewer bytes, 1.73 times faster |
| 2 | Its drafts pay off at 8 bits and not at 4 | Two drafts per check: 1.32 times the speed at 8 bits, 0.85 times at 4 |
| 3 | In two mixture-of-experts models, three drafts per check cut the bytes per token, and the models still get slower | 16 to 22% fewer bytes, 0.85 to 0.90 times the speed. About half of the additional time is arithmetic with the experts |
| 4 | Banks and rows can be mapped without root | A page of 16 KB opens rows in 64 of 256 banks. The three pages next to it use the same rows |
| 5 | A better read order would save little | An order built from that map needs no less DRAM power than a matrix-vector loop with the read pattern of llama.cpp. Seven real loads need at most 1.9% of the computer's power more than that loop |

### 1 and 2. When DRAM sets the speed

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/crossover-dark.svg">
    <img src="assets/crossover-light.svg" width="760" alt="GPU time of one pass of Qwen2.5-3B against the bytes it reads from DRAM, at 3, 4, 6 and 8 bits per weight. For one token at 4 to 8 bits, the time lies close to the line that DRAM alone would need. For five tokens at once it stays between 17 and 20 ms at every number of bits, far above the line at 3 and 4 bits and closer to it at 8 bits.">
  </picture>
</p>

Speculative decoding lets the model check a few drafted tokens in one pass, which reads the weights only once. Five tokens at once take 17 to 20 ms of GPU time at 3, 4, 6 and 8 bits. At 8 bits, a single token takes 17 ms anyway, so the check costs little extra. At 4 bits, a single token takes 9 ms, and the check needs almost twice that. The draft model's own work also weighs more against the faster 4-bit model.

Fewer bits stop helping at 4: with 3 bits, a single token reads 22% less and saves only 3 to 4% of the GPU time.

The first 64 tokens of the answers to 32 prompts, Qwen2.5-3B with drafts from Qwen2.5-0.5B, on MLX 0.32.5:

| Drafts per check | Accepted | GB per token, 8 / 4 bits | ms per token, 8 / 4 bits | Speed, 8 bits | Speed, 4 bits |
|--:|--:|--:|--:|:--|:--|
| 0 | | 3.29 / 1.74 | 19.3 / 11.1 | 1 | 1 |
| 1 | 67% | 2.17 / 1.23 | 16.5 / 13.6 | 1.17 (1.14–1.23) | 0.82 (0.80–0.85) |
| 2 | 57 / 58% | 1.83 / 1.10 | 14.6 / 13.2 | 1.32 (1.25–1.45) | 0.85 (0.81–0.90) |
| 4 | 42% | 1.71 / 1.06 | 14.6 / 13.0 | 1.32 (1.23–1.52) | 0.85 (0.74–0.95) |

Speeds are relative to no drafts, with 95% intervals over the prompts. With two drafts, 31 of 32 prompts got faster at 8 bits, and 6 of 32 at 4 bits. The 4-bit model without drafts stays the fastest of all. The loss at 4 bits holds for this draft model; one that is accepted more often could turn it around.

(The figure shows the GPU time of single passes, with four busy CPU cores. In trial runs with an idle CPU, their GPU time was 13 to 28% longer; we do not know why. The table shows the whole time per token, with an idle CPU.)

With two drafts, the whole computer needed 0.78 times the energy per token at 8 bits (0.73–0.83) and 0.95 times at 4 bits (0.93–0.99), with the display off. This rests on two sets of 16 prompts with three runs each, so the small gain at 4 bits may not hold for other prompts.

### 3. Mixture-of-experts models

One token at a time, both models read their chosen experts and the rest of the weights, and nothing more: 1.00 times the calculated bytes. Tokens that are checked together share only some of their experts, so a check of four tokens reads about 2.4 times the experts of one. With three drafts, the draft model adds 0.6 to 1.2 GB per check, about as much as the additional experts. A single draft does not save bytes per token (0.99 and 1.06 times).

These are the official drafts of each model, run with llama.cpp v1.2.0 at 4 bits (Q4_K_M):

| | Drafts per check, at most | Accepted | Experts read per check (estimated) | GB per token | Speed |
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

The additional time goes mostly into arithmetic, not into DRAM. We recorded when an unmodified llama.cpp server starts each computation, and when the GPU works on it:

| With three drafts per check | LFM2.5 | MiniCPM5 |
|:--|--:|--:|
| Time per check, without → with drafts | 9.7 → 32.9 ms | 16.0 → 53.0 ms |
| Share of the additional time: the large model | 63% | 73% |
| the draft model | 31% | 25% |
| no work on the GPU | 6% | 2% |

- **The large model does not wait for the additional bytes.** Four tokens that choose different experts read twice as much as four that choose the same ones, and take the same time within 2%. In LFM2.5, the share of DRAM ([explained below](#profile-your-own-code)) also falls, from 0.60 without drafts to 0.29 with three. MiniCPM5 leaves too little memory for that test.
- **It computes.** For fewer than 32 tokens, llama.cpp multiplies every token with each of its experts separately. Four tokens take 3.7 times as long as one, and that alone is about half of the additional time per check. Merging the tokens that share an expert would save little with three drafts: we estimate 1.5 of 22.5 ms and 3.3 of 39.9 ms per pass of the large model.
- **A better draft model is not enough.** If it took no time at all, LFM2.5 would reach 1.09 times the speed without drafts (1.03–1.19), and for MiniCPM5 even a gain is uncertain (1.06, 0.94–1.18).

Could a file format made for the memory controller help? A file decides the order of the weights; macOS and the controller decide which rows and banks they land in. We ran only the products with the experts, in other orders and encodings:

| GPU time against the file as it is | LFM2.5, 1 / 4 tokens | MiniCPM5, 1 / 4 tokens |
|:--|--:|--:|
| The chosen experts next to each other | 1.00 / 1.00 | 1.00 / 1.00 |
| The three matrices of each expert together | 0.99 / 1.00 | 1.00 / 1.01 |
| Nearly everything from the cache of the chip, a bound for any order | 1.02 / 1.02 | 0.94 / 0.93 |
| All in Q4_K | 0.94 / 0.94 | 1.04 / 1.05 |
| All in Q4_0, the same size as Q4_K | 0.75 / 0.74 | 0.69 / 0.66 |

The order makes no difference, because the GPU is busy unpacking the weights. An encoding that is easier to unpack does. Q4_0 usually loses more precision than Q4_K; we did not test the answers, nor a whole model in this format.

### 4. Which bank and which row

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/banks-dark.svg">
    <img src="assets/banks-light.svg" width="760" alt="Histogram of the time until two reads that were sent together are both back, on a logarithmic scale. Almost all pairs take about 151 ns. A separate group, one pair in 258, takes 58 ns longer.">
  </picture>
</p>

A bank of DRAM can keep one row open. Two reads that need different rows of the same bank have to wait for each other, and that shows: one random pair in 258 takes 58 ns longer. A 256-bit bus of LPDDR5 has 16 channels with 16 banks each, 256 in total, and the standard allows a new row in the same bank after about 60 ns.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/rows-dark.gif">
    <img src="assets/rows-light.gif" width="760" alt="Illustration. The 64 blocks of a page of 16 KB go to 64 different banks out of 256. The next three pages use the rows that the first one opened. Another page that needs the same banks but other rows has to wait.">
  </picture>
</p>

Physical addresses are hidden from programs, but conflicts give the map away:

- **A page spans 64 banks.** Any two pages either never collide, or each block of 256 bytes in one collides with one block in the other. This sorts all but 160 of 16,384 pages into four groups. For pairs of sorted pages that were not used to build the map, it predicts the collisions in 99.9% of the cases, and their absence in 99.8%.
- **A row continues in the neighbouring pages.** Among the pages of the buffer, 1,459 runs of four (36% of all pages) follow one pattern; we take them for neighbours in physical memory. Block *b* of the first page is in the same bank as blocks *b*⊕9, *b*⊕6 and *b*⊕15 of the next three, but they do not collide (31 exceptions in 5,080 pairs of pages), so they share a row. Outside these runs, too, nearly all neighbouring pages that share banks without colliding have one of these three offsets (3,504 of 3,519). The four blocks make up 1 KB. A row of LPDDR5 holds 2 KB; we did not find the other half.
- **The two halves of a block belong together.** Read at different times, they cost DRAM 1.4 W more at the same traffic. The whole computer shows about the same between pieces of 128 bytes and of 2 KB: 1.35 W (0.89–1.81).

### 5. What a better order could still save

With the map, the GPU can read the same blocks four at a time from one row, or in other orders. The last column compares each order with a matrix-vector product at the same GB/s. That product reads its weights two matrix rows at a time, as llama.cpp does.

| Order of the same blocks | GB/s | DRAM sensor | Above the matrix-vector product |
|:--|--:|--:|--:|
| four blocks of one row at once | 169 | 5.3 W | 0.0 W |
| four blocks of the same pages at once, but of other rows | 171 | 6.1 W | +0.8 W |
| each block by itself, shuffled | 191 | 6.4 W | +0.6 W |
| in order, 128 bytes per thread | 189 | 6.3 W | +0.4 W |
| in turns of 4 KB from four pages | 181 | 6.0 W | +0.4 W |

- The other orders need 0.4 to 0.8 W more. The matrix-vector product avoids that without knowing the map, and it is 11% faster than the order made for the rows.
- Reading in order is not enough by itself: the simple loop needs 0.4 W more. We did not find out why.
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

These shares compare with that product, not with a perfect order. If the remaining row openings cost nothing either, we estimate at most 2.4%.

Speed has little to gain either: shuffling every 128 bytes within 64 MB keeps 95% of the bandwidth. One thing does hurt. Shuffled over 256 MB or more, the bandwidth falls to 23 to 42%. It falls at the same range when only a sixteenth of each page is read, so the range, or the number of pages in it, decides, not the number of bytes.

**In practice, on this machine:** read fewer bytes, not the same bytes in a cleverer order. Going from 8 to 4 bits per weight helps directly as long as tokens come one at a time. Before adding drafts to a 4-bit model, measure.

## Profile your own code

Run `make profile-example` once; it builds the tools and installs MLX. Then write a script with a dictionary of functions. Each does one step and waits for its result; [this example](examples/quantized_matmul.py) multiplies large matrices.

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

- **Bytes** come from the memory controller's counters, through IOReport, a private macOS interface that needs no root. Loads of 1 GB are counted within 1%. In the experiments behind findings 1 to 3 and in the profiler, a known load runs alongside, and the measurement is void if it is off by more than 5%. The power and energy runs and the animation were recorded without it.
- **Limits first.** The pass and fail limits of every experiment behind these findings were committed before its final run. For some of them, a trial had already shown what to expect. The first test for banks failed because of a timing fault and was repeated, and the reference load of finding 5 was replaced after its first run. The [notes](docs/specs/2026-12-26-dram-per-token-design.md) say where, and keep the failed predictions and void runs.
- **Noise.** The order of the runs behind the findings is random, with three exceptions that ran one setting after the other: the numbers of bits in the figure on GPU time, the numbers of drafts in the share of DRAM, and the models in the second table of finding 5. For the bytes and times of findings 1 to 3, what moves while nothing runs is subtracted, and rounds disturbed by other programs are repeated by a fixed rule. The power figures are simpler: 6 seconds per run in findings 4 and 5, and 13 to 25 seconds for the energy per token. All traffic counts, and nothing is subtracted.
- **Review.** Two AI agents that had not done the work recomputed the numbers from the raw data and went through this text. They found the experts in finding 3 overestimated and an unfair comparison in finding 5; both are corrected.

## Running it

You need an Apple silicon Mac on mains power, the Xcode command line tools and [uv](https://docs.astral.sh/uv/). Only the M2 Pro has been tested. Close other programs first; an experiment stops without a verdict if the machine is too busy.

```bash
make accuracy                # counters against loads of known size
make profile-example         # the profiler; installs MLX
make banks page row-mates    # finding 4, and the first table of finding 5
make scatter units blocks sensor
make dram-share bits         # findings 1 and 2; downloads 3.6 GB of models
make moe moe-share           # finding 3; downloads 15.5 GB and builds llama.cpp
make moe-time expert-format  # where its time goes, and other formats of the experts
make locality energy         # the second table of finding 5, and energy per token; needs all models
```

Qwen2.5-3B is licensed for research and evaluation only ([license](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE)), and LFM2.5 has a license of its own. This repository contains no model weights.

## Limits

- One machine. Other chips have other buses, controllers and GPUs.
- Answers are 64 tokens long, always take the most likely token, and belong to prompts written for this project. Other prompts give other acceptance rates.
- The counters and power sensors are undocumented. The DRAM sensor (`PZD1`) was identified by comparing it with traffic, and with the whole computer for one pair of loads. For a second pair, the orders with and without shared rows, the whole computer showed the difference in one run (0.57 W, 0.10 to 1.01) but not in the repeat (0.11 W, −1.23 to 0.92).
- Rows and banks are inferred from time and power. The counters named after row openings do not follow the traffic. Which blocks share a row was timed for one pair of blocks per pair of pages; the rest follows if address bits are combined by XOR. That a page puts 1 KB into each of 16 channels is a guess from small delays.
- Metal reports the GPU time of a step 0.1 to 0.2 ms too short. That matters for steps under 5 ms.
- MLX runs the dense model and llama.cpp the mixtures of experts. Do not compare times between them. MiniCPM5 and its draft fill 10 of 16 GB; 30 of its 456 runs were disturbed by other memory traffic and repeated.
- Reading the counters every 2 ms can make macOS run the llama.cpp server on slower CPU cores. A first breakdown of the time in finding 3 was void for that reason, with 16% and 12% of the additional time without work on the GPU. The one shown was recorded without counting bytes; its speeds with three drafts are 0.85 and 0.86.

## Related work

- Drafts that slow 4-bit models down on a Mac and speed up fp16 ones: [arXiv 2607.17283](https://arxiv.org/abs/2607.17283), from run times. Six drafting methods that all slow a 4-bit model down on an M2 Pro: [2610.31479](https://arxiv.org/abs/2610.31479). Slow 4-bit arithmetic for a few tokens at once: [MLX #3553](https://github.com/ml-explore/mlx/issues/3553).
- More experts per check: [2506.20675](https://arxiv.org/abs/2506.20675), [2609.22156](https://arxiv.org/abs/2609.22156). Waiting outside the GPU: [MLX #4509](https://github.com/ml-explore/mlx/issues/4509).
- A comment in [llama.cpp #30047](https://github.com/ggml-org/llama.cpp/pull/30047) argues, from run times on an M4, that DRAM traffic does not set the cost per token. For Qwen2.5-3B at 4 to 8 bits, one token at a time, our counts say it does; for the mixtures of experts, only in part.
- Taking bandwidth away to see what suffers: [Bandwidth Bandit](https://doi.org/10.1109/CGO.2013.6494987), on CPUs. [agxprof](https://github.com/arjunrawal1/agxprof) also sorts Metal kernels into limited by memory or by arithmetic, from bytes that the user states.
- Timing row conflicts to find banks: [DRAMA](https://arxiv.org/abs/1511.08756), [Knock-Knock](https://arxiv.org/abs/2509.19568). Choosing layouts by their use of open rows, for GPUs with 3D-stacked DRAM: [TileDRAM](https://arxiv.org/abs/2610.23767).
- [metal-cost-probe](https://github.com/sady4850/metal-cost-probe) measures the costs of Apple GPUs from instructions to memory, including slower reads over larger ranges. [mactop](https://github.com/metaspartan/mactop) shows DRAM bandwidth live.

The working notes are in Japanese: the [experiments](docs/specs/2026-12-26-dram-per-token-design.md) with all limits fixed in advance, and the [research log](docs/research/2026-12-26-survey.md).

MIT license.

<!-- 最終更新: 2026-12-27 -->
