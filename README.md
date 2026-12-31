# tigweld

A fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) that runs three large language models, one at a time, on one ordinary PC. Its graphics card is from 2018 and has 8 GB.

| | Qwen4 35B A3B | NemoChonk-Nano 95B A7B | Muse Glimmer 1.5 30B |
|---|---|---|---|
| Kind | mixture of experts | mixture of experts | dense |
| Weights | 16.6 GB, and a word table of 41 GB | 34.1 GB | 11.0 GB |
| Quant | GSQ-RCO Q3_K, the word table in BF16 | GSQ-RCO IQ2_S | GSQ-RCO IQ2_XS |
| Context | 1,048,576 tokens | 1,048,576 tokens | 1,048,576 tokens |
| Writes, with 4K / **32K** / 128K tokens in the chat | 165 / **188** / 183 tok/s | 90 / **93** / 90 tok/s | 59 / **58** / 43 tok/s |
| Reads 4K / **32K** / 128K tokens | 2,042 / **2,600** / 2,479 tok/s | 1,560 / **2,129** / 2,045 tok/s | 953 / **1,020** / 882 tok/s |
| llama.cpp on the same PC, 32K, best of several settings | writes 55, reads 1,237 tok/s | writes 19, reads 250 tok/s | writes 6.0, reads 397 tok/s |
| Details | [qwen4.md](docs/tigweld/qwen4.md) | [nano.md](docs/tigweld/nano.md) | [glimmer.md](docs/tigweld/glimmer.md) |

<img src="docs/tigweld/writes.png" width="400" alt="Writing with 32,800 tokens in the chat, llama.cpp and tigweld. Qwen4 (GSQ-RCO Q3_K): 55 and 188 tok/s. Nano (GSQ-RCO IQ2_S): 19 and 93 tok/s. Glimmer (GSQ-RCO IQ2_XS): 6.0 and 58 tok/s.">
<img src="docs/tigweld/reads.png" width="400" alt="Reading 32,800 tokens, llama.cpp and tigweld. Qwen4 (GSQ-RCO Q3_K): 1,237 and 2,600 tok/s. Nano (GSQ-RCO IQ2_S): 250 and 2,129 tok/s. Glimmer (GSQ-RCO IQ2_XS): 397 and 1,020 tok/s.">

Measured on December 29, 2026 with the start scripts, 1,048,576 tokens of context and [bench.py](scripts/tigweld/bench.py). It sends source files of this repository and a question or a small task, and the model answers with 512 tokens. Nothing comes from a cache. Each number is the mean of three runs, only Glimmer at 128K is one run. The reading speed of Glimmer is from the newest version of this fork, its writing speed from the version before, which has the same kernels for writing. The first request after a start is slower, it is part of the numbers for 4K. llama.cpp is [f81a5a7](https://github.com/ggml-org/llama.cpp/tree/f81a5a79b057ddc4f09ca02718eaa037b16dc07b), the base of this fork, measured on December 27 and 29. We tried several settings for each model, all with a shorter context, which leaves it more of the card. The table and the charts show the best number for writing and the best one for reading, also if they come from different settings. Most of them are one run, some with shorter answers. Qwen4 and Nano ran, also with llama.cpp, as uncensored copies of the files that we link to: the copy of Qwen4 has the same size, the one of Nano is 0.2 GB larger. The model pages have the single runs behind this table and the settings.

### Longer chats

One chat that grows from 4K to 1M tokens, December 30, 2026, with `bench.py --grow`. The numbers are writes / reads in tok/s. Writing is the mean of three answers with 512 tokens each. Reading is for the part of the chat that is new in the row, once per row, and the first row is the first request after the start:

| Context | Qwen4 35B (Q3_K) | Nano 95B (IQ2_S) | Glimmer 30B (IQ2_XS) |
|---|---|---|---|
| 4K | 166 / 1,212 | 90 / 1,076 | 75 / 865 |
| 32K | 184 / 2,475 | 94 / 2,032 | 56 / 1,024 |
| 64K | 193 / 2,391 | 95 / 1,925 | 56 / 937 |
| 90K | 184 / 2,266 | 96 / 2,027 | 52 / 857 |
| 128K | 186 / 2,277 | 95 / 1,938 | 46 / 795 |
| 160K | 185 / 2,253 | 89 / 1,895 | 44 / 724 |
| 212K | 180 / 2,194 | 87 / 1,856 | 43 / 663 |
| 256K | 178 / 2,113 | 83 / 1,627 | 41 / 602 |
| 512K | 178 / 1,991 | 74 / 1,386 | 30 / 458 |
| 1M | 177 / 1,754 | 58 / 1,052 | 19 / 297 |

Qwen4 writes at 1M tokens nearly as fast as at 32K. Nano keeps its speed up to about 128K tokens and writes 58 tok/s at 1M. Glimmer is dense and its attention sees the whole chat in 13 layers, so it gets slower all the way.

The model pages also tell how it got there and what does not work.

**This is made for exactly one PC.** The kernels (the small programs that run on the card) are written for its card, the threads for its CPU, and the sizes in the start scripts for these model files. It is not a faster llama.cpp for everybody. If your PC is different, take it as a collection of ideas with measurements.

## What is in it

The weights take 11 to 34 GB and the card has 8 GB. So the work is about three questions: which bytes are on the card, who computes the rest, and who waits for whom.

Qwen4 and Nano are mixtures of experts. Most of their weights are hundreds of small networks per layer, the experts, and a token uses only 8 or 10 of them per layer. The ones that are used most (hot) are on the card, the others in RAM. Nano does not fit in the RAM either, so its experts that are hardly used (cold) stay on the SSD. Glimmer is dense: each token needs all weights.

```mermaid
flowchart LR
    SSD["SSD<br>cold experts, word table, saved chats"]
    RAM["RAM, 32 GB<br>experts, chat memory of Qwen4 and of very long chats of Nano, exact rows of the output matrix"]
    CPU["CPU, 12 cores<br>experts and neurons that are not on the card"]
    GPU["Card, 8 GB<br>attention, recurrent layers, hot experts, chat memory of Nano and Glimmer, rough output matrix"]
    SSD -- "3 GB/s" --> RAM
    RAM -- "PCIe, 12.8 GB/s" --> GPU
    RAM --> CPU
    CPU <-- "flags in RAM" --> GPU
```

- **Idle card memory holds experts.** llama.cpp already keeps experts in the compute buffer while no large prompt needs it. Here the cache also gets the chat memory (K/V) that the chat has not reached yet and most of the other free card memory, until somebody needs it. Qwen4, in an early build (December 22): 59.5 -> 45.5 ms per step with the compute buffer and the chat memory. About 3 of these 14 ms come from the part that llama.cpp has too (one run). A step makes some drafts, checks them in one pass of the model and writes one or more tokens. [More](docs/tigweld/how-it-works.md#idle-card-memory-holds-experts)
- **A model that does not fit in the RAM.** Nano takes 34.1 GB, and the system and other programs need RAM too. The most used experts are on the card, the next ones in RAM, the rest is read from the SSD. In a test chat of 292,000 tokens, 0.6 to 2.5% of the uses waited for the SSD while the model wrote. [More](docs/tigweld/how-it-works.md#a-model-that-does-not-fit-in-the-ram)
- **A million tokens of chat with 8 GB.** Each attention layer of Qwen4 reads only about 2,000 tokens of the chat for a new token, however long the chat is. So the chat is in RAM, the card has an index of it and the parts that were used last, and a kernel fetches the other parts by itself. Nano reads 2,048 picked tokens: up to 399,000 tokens its chat is on the card, the rest is in RAM. [More](docs/tigweld/how-it-works.md#a-million-tokens-with-8-gb)
- **The card waits for the CPU by itself.** The card gets the work of a whole step in a few pieces, and not one kernel after the other. Some of the kernels wait for a flag in RAM, which the CPU sets when its experts are done. [More](docs/tigweld/how-it-works.md#the-card-waits-for-the-cpu-by-itself)
- **Several operations as one kernel, for 1 to 8 tokens.** That is the size of a step while a model writes. A merged kernel reads the same numbers once, a chain of small kernels reads them several times. In Nano a single kernel does all the work of the card between the experts of one layer and the router of the next one. [More](docs/tigweld/how-it-works.md#kernels-for-1-to-8-tokens)
- **The output matrix is split.** A copy with 1 or 2 bits per value rules out the words that have almost no chance to win, and the card reads the exact rows of the few others from RAM. That frees about 240 MiB for experts. [More](docs/tigweld/how-it-works.md#the-output-matrix-is-split)
- **Dense layers are split by neurons.** The card and the CPU compute the same layer of Glimmer at the same time, while the weights of the next ones arrive over PCIe. The chat memory takes its room from these weights only as the chat grows, 52 MiB for each 14,563 tokens, and there is a plan for each of these steps. So a limit of a million tokens does not slow down a short chat. [More](docs/tigweld/how-it-works.md#dense-layers-are-split-by-neurons)
- **Prompts stream.** The experts of the next layer arrive while the card computes this one. Together with batches of 4,096 tokens and new kernels for them, Qwen4 reads 32,800 tokens at 2,600 tok/s. llama.cpp reads them at 1,237 tok/s with the best settings that we found, and at 398 with its default settings. For Nano the dense matrices are also unpacked only once per batch: it reads them at 2,129 tok/s, llama.cpp at 250. [More](docs/tigweld/how-it-works.md#prompts)
- **Lists in place of masks.** The attention of Nano picks 2,048 keys for each token, so it reads only those and not the whole chat. In a test of one layer with 256 new tokens and a chat of 131,072 tokens, search and attention took 3.7 ms in place of 21.4. [More](docs/tigweld/how-it-works.md#lists-in-place-of-masks)
- **Drafts that are worth their time.** A guess only goes into the check if its chance to be right is worth the time that it costs. [More](docs/tigweld/how-it-works.md#drafts)
- **The chat goes first.** Side requests of an agent, such as titles and summaries, stop when a message of the chat comes, keep their state and go on later. The start scripts of Nano and Glimmer turn this on, the one of Qwen4 does not. [More](docs/tigweld/how-it-works.md#server)

[How it works](docs/tigweld/how-it-works.md) explains these and more, with the numbers, the [related work](docs/tigweld/how-it-works.md#related-work) and [what did not work](docs/tigweld/how-it-works.md#what-did-not-work). [What comes next](docs/tigweld/plan.md) is the plan.

## The PC

| | |
|---|---|
| Card | NVIDIA RTX 2070, 8 GB (Turing), PCIe 3.0 x16. It also shows the desktop |
| CPU | AMD Ryzen 9 3900X, 12 cores, 4 x 16 MB of L3 cache, AVX2 |
| RAM | 32 GB of DDR4-3600, two channels. It ran at 2133 MT/s until December 24, 2026, and some numbers on these pages are from before that |
| SSD | Samsung 970 EVO Plus, 500 GB, NVMe |
| System | Arch Linux, CUDA 13.5, GCC 16 |

## Try it

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_NATIVE=ON -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build -j 8 --target llama-server

MODELS=~/models scripts/tigweld/run-qwen4.sh
```

[scripts/tigweld](scripts/tigweld/README.md) has one start script per model, the links to the model files and a small benchmark. The speeds in the table were measured with side files. Most of them are in this repository. The draft layer of Nano (1.1 GB) is [on Hugging Face](https://huggingface.co/tigew/NemoChonk-Nano-draft-IQ2_S-GGUF), and one small file each for Qwen4 and Nano is yours to make [from your own chats](scripts/tigweld/README.md#directions-from-your-own-chats), because ours are not public. Without any side files these two models write 17 to 23% slower (one test per model), and Nano has no drafts. The same page tells what the files hold.

Most changes are switches (`TIGWELD_...`), and nearly all of these are off by default. [switches.md](docs/tigweld/switches.md) lists them, with what each one needs and if it can change the text. A few changes are [always on](docs/tigweld/switches.md#always-on).

## What to expect elsewhere

- **Another NVIDIA card:** the kernels are written for Turing (`-DCMAKE_CUDA_ARCHITECTURES=75`) and tuned on this card only. On an RTX 3070 with an EPYC 7402 the Turing build of Nano runs too, after a small change in `ggml-cuda.cu` that is not in this repository: it reports the card as Turing. The driver translates the kernels, so the first start takes about four minutes. With the larger IQ3_S weights, all of them in RAM, it wrote 94 to 107 tok/s and read 2,017 to 2,051 tok/s at 32K (December 31, 2026, three runs, without the directions). Kernels made for that card are [planned](docs/tigweld/plan.md).
- **Another system:** only Linux on an x86-64 CPU with AVX2, GCC and CUDA is built and tested. Windows, macOS, ARM, clang and AMD cards will most likely not even compile. Use llama.cpp there.
- **Another model:** most switches look for the exact shape of these three models and do nothing when they do not find it.
- **More than one user:** the server is tuned for one chat at a time.

## How it was made

One person and [Claude Code](https://claude.com/claude-code), in December 2026. Nearly all code that this fork adds to llama.cpp was written by Claude. Most steps were measured on this PC against the build without them, and many ideas did not survive that. The numbers are from one PC, mostly from one to three runs, and the pages say so where it matters. Names like d35d96cd2 on these pages are commits of this repository. Its history is a cleaned copy of ours: our lab notes are not in it, many messages are new, and the commits show the day but not the time. Only its last state was built and tested in this form.

If something here is broken, it is our fault: please do not report it to llama.cpp. The base is [f81a5a7](https://github.com/ggml-org/llama.cpp/tree/f81a5a79b057ddc4f09ca02718eaa037b16dc07b) of December 2026, and its README is in [README.llama.cpp.md](README.llama.cpp.md).

## Credits

- [llama.cpp and ggml](https://github.com/ggml-org/llama.cpp) and their authors. Everything here stands on their work, also the expert cache, the drafts and the prompt cache that this fork extends.
- Pull requests of llama.cpp that are in here but not in our base: [#31156](https://github.com/ggml-org/llama.cpp/pull/31156) by am17an (graphs of several lengths), [#35590](https://github.com/ggml-org/llama.cpp/pull/35590) by HeisenBug-QAQ (tool arguments of Muse), [#35371](https://github.com/ggml-org/llama.cpp/pull/35371) by budiony (DFlash2 without needless copies), [#35176](https://github.com/ggml-org/llama.cpp/pull/35176) by orangedude27 (the attention of Nano reads only the keys that its index picks).
- More from llama.cpp that gave us the idea, the code here is our own: [#35243](https://github.com/ggml-org/llama.cpp/pull/35243) and [#35307](https://github.com/ggml-org/llama.cpp/pull/35307) by JohannesGaessler (the kernels for prompts turn IQ2_XS and IQ2_S into 8-bit blocks), [#35767](https://github.com/ggml-org/llama.cpp/pull/35767) by Lin-Fusion for [issue #35562](https://github.com/ggml-org/llama.cpp/issues/35562) by xploit9 (attention sums in FP32).
- The models: [Qwen4 35B A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), [NemoChonk-Nano 95B A7B](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview), [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B). The small files of all three are by [ISTA-DASLab](https://huggingface.co/ISTA-DASLab) (GSQ and RCO), the draft model of Glimmer is by [ARRANCORE](https://huggingface.co/ARRANCORE/DFlash2-Muse-Glimmer-1.5-30B-LowVRAM).
- Other engines and papers had some of these ideas before us, among them Strata, PolyStrata, Basalt, Qwen4-8G-Turbo, ChonkStream, Scream-P100 and Ostinato: [Related work](docs/tigweld/how-it-works.md#related-work).

MIT license, like llama.cpp. The models have their own licenses.
