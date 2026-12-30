# Start scripts

One script per model, with the switches and sizes that we use on one PC: RTX 2070 with 8 GB, Ryzen 9 3900X, 32 GB of DDR4-3600, NVMe SSD, Linux. On other hardware they are only a start: the numbers in MiB are measured for this card and these files, and a wrong one can end in "out of memory". [switches.md](../../docs/tigweld/switches.md) explains each switch.

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_NATIVE=ON -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build -j 8 --target llama-server

MODELS=~/models scripts/tigweld/run-qwen4.sh
MODELS=~/models scripts/tigweld/run-nano.sh
MODELS=~/models scripts/tigweld/run-glimmer.sh
```

`-j` needs a number: without one, make starts about 200 CUDA files at the same time, and the RAM can run out.

The server listens on 127.0.0.1:8080. `HOST` and `PORT` change that, other arguments go to `llama-server` as they are. It has no password, so do not open it to a network that you do not trust.

## Model files

| Script | Files |
|---|---|
| `run-qwen4.sh` | [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF): `Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf` (part 2 is not needed, the next file takes its place), `ngram/Qwen4-35B-A3B-ngram-BF16.gguf` (the word table), for images `mmproj-Qwen4-35B-A3B-BF16.gguf`. [make_mmproj_small.py](make_mmproj_small.py) `<in.gguf> <out.gguf>` turns the last one into `mmproj-Qwen4-35B-A3B-small.gguf`, which needs less card memory. The tool needs Python with numpy and pyyaml |
| `run-nano.sh` | [ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF): `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf`, for images `mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` |
| `run-glimmer.sh` | [ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF): `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf`, and as the draft model [ARRANCORE/DFlash2-Muse-Glimmer-1.5-30B-LowVRAM](https://huggingface.co/ARRANCORE/DFlash2-Muse-Glimmer-1.5-30B-LowVRAM): `DFlash2-Muse-Glimmer-1.5-30B-LowVRAM-L3.gguf`. For images `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` from the repository of the model |

All of them go directly into the folder `MODELS`, the word table of Qwen4 can also stay in the folder `ngram` there. The folder should be on an NVMe SSD: Qwen4 and Glimmer read their word tables from it, Nano its cold experts.

## Side files

Some switches need a side file that we made for one model. The draft file of Nano has 1.1 GB, the others have less than 100 MB. Where they are:

- **In the folder [files](files):** all of Glimmer, `qwen4-words.i32`, `qwen4-next.gguf`, `nano-words.i32` and `nano-router-bf16.gguf`. The scripts take them from there.
- **To download (1.1 GB):** `NemoChonk-Nano-draft-IQ2_S.gguf` from [tigew/NemoChonk-Nano-draft-IQ2_S-GGUF](https://huggingface.co/tigew/NemoChonk-Nano-draft-IQ2_S-GGUF), into the folder `MODELS`. Without it Nano has no drafts.
- **To make yourself:** `qwen4-dirs.f32` and `nano-dirs.f32`, see [below](#directions-from-your-own-chats). Ours are not here, because the one of Nano comes from our own chats.
- **Made by the server:** `nano.heat`. It comes from your chats, so do not give it to others.

If `FILES` is set, the scripts look only in that folder, otherwise in `MODELS` and then in [files](files) (Glimmer: only in [files](files)). They leave the switches out when a file is not there. Then the model is slower and can need more card memory. The tools that counted the words and fitted `qwen4-next.gguf` are not in this repository.

`nano-router-bf16.gguf` and the draft file are parts of the model of Mistral, under its license: [LICENSE-nano.md](files/LICENSE-nano.md).

We measured the first answer after the start with a build of December 27, behind a prompt of 4,100 to 4,300 tokens (one run each). With all files and with none of them: Qwen4 139 and 107 tok/s, Nano 70 and 58. With only the directions (and `nano.heat`) missing, both models also start and answer chats of 128K tokens. Behind a prompt of 32K tokens we measured 177 tok/s with Qwen4 and 90 with Nano, and 186 and 95 with directions that [make_dirs.py](make_dirs.py) made from public text (one run each). On December 30 we tested Qwen4 with directions from manual pages and three source files, on 32K tokens of other source code and of another manual: 182 tok/s with them and 174 without, 14.2 and 15.2 ms per step (means of six answers each). In all six pairs the steps were shorter with the directions. If Nano runs out of card memory at the start, a smaller `CELLS` should make room, for example `CELLS=262144`. Glimmer, with a build of December 29: 64 and 46 tok/s, and without the files its context has 400,128 tokens in place of 1M. This is what the files hold:

| File | Content | How it was made | Used for |
|---|---|---|---|
| `qwen4-words.i32`, `nano-words.i32`, `glimmer-words.i32` | the ids of all tokens as int32, the most used first | count of the tokens in public code and text. For Glimmer: source code, documentation and manual pages of free software, some pages of Wikipedia, answers of the model and our notes about this project | the short draft head, the split output matrix |
| `qwen4-dirs.f32`, `nano-dirs.f32`, `glimmer-dirs.f32` | 16 directions of `n_embd` float32 values | the 16 eigenvectors with the most energy of the inputs of the output matrix, over some text. [make_dirs.py](make_dirs.py) does the same | the split output matrix |
| `qwen4-next.gguf` | `moe_next.<layer>.weight` in Q8_0 and `moe_next.<layer>.bias` | a linear map from the input of a router to the output of the next one, by ridge regression, packed with [make_moe_next.py](../../tools/make_moe_next.py) | the CPU reads the next experts ahead, the card gets a step in few launches |
| `nano-router-bf16.gguf` (88 MB) | the tensors `blk.<n>.ffn_gate_inp.weight` in BF16 | copied from the model, where they are in FP32. All values fit without loss | 84 MiB less card memory |
| `NemoChonk-Nano-draft-IQ2_S.gguf` (1.1 GB) | the draft layer of `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (in the same repository as the model) with its experts in IQ2_S, without the word table and the output matrix | each expert matrix converted from MXFP4 | drafts |
| `nano.heat` | use counts of the experts | the server writes it when it stops | the most used experts are loaded first at the next start |

### Directions from your own chats

[make_dirs.py](make_dirs.py) makes `qwen4-dirs.f32` and `nano-dirs.f32`. It needs Python with numpy, and about 25,000 tokens of text like the text that you use the model for: exported chats, notes, source code. Stop the usual server, then start one that gives out the inputs of the output matrix:

```sh
# Qwen4
build/bin/llama-server -m ~/models/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf --ple ~/models/Qwen4-35B-A3B-ngram-BF16.gguf \
  --fit off -ngl 99 -cmoe -c 4096 -np 1 -b 512 -ub 512 --embeddings --pooling none
# or Nano
build/bin/llama-server -m ~/models/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf \
  --fit off -ngl 99 -cmoe -c 4096 -np 1 -b 512 -ub 512 --embeddings --pooling none
```

In a second terminal, with your own files or folders at the end:

```sh
scripts/tigweld/make_dirs.py ~/models/qwen4-dirs.f32 ~/my-chats ~/notes.md   # or nano-dirs.f32
```

- `.json` and `.jsonl` files are searched for chats: lists named `messages` whose entries have `role` and `content`. They get the chat template of the model. All other files are read as plain text.
- It uses 48 blocks of 512 tokens, spread evenly over all inputs (`--blocks` changes the number). The texts go only to your own server.
- Then stop this server and start the usual script. It finds the file in `MODELS`. The log of the server says `cannot read` if something is wrong with it.
- The file has no text in it, but it is computed from your chats. Think about that before you publish it. For a file to share, use public text.
- With a file that does not fit your texts, the server reads more rows of the output matrix from RAM.

With source code of this repository as the text, the two steps took 2 minutes with Qwen4 and 5 minutes with Nano on our PC. We made our own files with other tools and the same calculation.

## Hints

- Close other programs that use the card. The scripts of Qwen4 and Nano keep 300 MiB of it free. Glimmer takes about 7 GiB. If less is free at the start, its script leaves more of the weights in RAM, and each 64 MiB cost about 1.4 ms per step. With less than 6,884 MiB it takes a context of 400,128 tokens. While it runs, the driver can take back up to 168 MiB when another program needs them. When another program takes the last free memory of the card, the server can end.
- The experts are in pinned memory, which the system cannot move to swap. For Qwen4 that is 12.6 GiB, and up to 6.2 GiB more for a chat of 1M tokens. For Nano it is `POOL` MiB (22016 if it is not set), and `KEEP` is what it leaves free for other programs. A chat of Nano above 399,000 tokens takes RAM from its experts, 3.7 GiB at 1M tokens. `CELLS` is the number of tokens whose K/V has room on the card (400640 if it is not set). With `CTX=409600 CELLS=0` every chat stays there.
- A limit protects the rest of the PC: `MODELS=~/models systemd-run --user --scope -p MemoryMax=27G -p MemorySwapMax=0 scripts/tigweld/run-nano.sh`. 27G is right for Nano, 24G for Glimmer (20G with `CTX=400128`).
- [bench.py](bench.py) measures reading and writing speed on a running server.
- [nothp.py](nothp.py) starts the server of Nano without transparent huge pages. `run-nano.sh` uses it, so it needs Python 3.

## Measure your PC

The four programs in [measure](measure) gave us the numbers of this PC: `pcie_bench.cu` (PCIe, card memory and kernels), `mem_bench.cpp` (RAM), `compute_bench.cpp` (CPU) and `nvme_bench.c` (SSD). The first lines of each file say how to build and run it.
