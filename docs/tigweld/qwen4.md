# Qwen4 35B A3B

A mixture of experts with 40 layers. Each layer has 256 experts, and a token uses 8 of them. 30 layers are recurrent, 10 have a sparse attention. A table of 41 GB gives extra rows for groups of words, and a small draft layer guesses the next tokens.

| | |
|---|---|
| model file | `Qwen4-35B-A3B-GSQ-RCO-Q3_K`, 16.6 GB, the experts mostly in Q3_K and Q2_K |
| word table | `Qwen4-35B-A3B-ngram-BF16.gguf`, 41 GB, stays on the SSD |
| context | 1,048,576 tokens, K/V in NVFP4 |
| start script | [run-qwen4.sh](../../scripts/tigweld/run-qwen4.sh) |

The numbers since December 24 are from an uncensored copy of this file. 78 of its 911 tensors have other values, the size and all types are the same.

## Speed

December 29, 2026, RAM at 3600, context 1,048,576, the start script with its three [side files](../../scripts/tigweld/README.md#side-files). The directions are not in this repository. [bench.py](../../scripts/tigweld/bench.py) sends source files of this repository and a question or a small task, and the model writes 512 tokens. Nothing comes from a cache. Every single run, the first one with 4,148 tokens is the first request after the start:

| tokens in the prompt | reads, tok/s | writes, tok/s | ms per step |
|---|---|---|---|
| 4,148 | 1,562, 2,248, 2,316 | 147.2, 185.6, 162.7 | 16.1, 14.6, 13.1 |
| 32,821 | 2,592, 2,605, 2,605 | 191.9, 202.5, 170.1 | 15.7, 15.3, 14.1 |
| 131,126 | 2,483, 2,478, 2,476 | 187.1, 175.0, 185.5 | 15.1, 14.5, 14.6 |

A step makes some drafts, checks them in one pass of the model and writes one or more tokens. How many depends on the text, so the ms per step are the better measure of the engine.

llama.cpp f81a5a7, the base of this fork, on the same PC on December 29, with `-t 12 -c 40000 -ctk q8_0 -ctv q8_0`. The shorter context leaves it more of the card for experts. Its [guide](../moe-cache.md) says that the share of the missing experts that the CPU computes has to be measured. We did that with its script `scripts/moe-cache-tune.py`: 0.95 was the best of 0, 0.5 and 0.95, and a cache of 2,624 MiB was better than one of 1,216 MiB. The drafts come from `--spec-type draft-mtp --spec-draft-n-max 3`:

| other options | tokens in the prompt | reads, tok/s | writes, tok/s | ms per step |
|---|---|---|---|---|
| drafts, `--moe-cache-fit --moe-cache-cpu-share 0.95` | 4,148 | 858 | 49.0 | 45.4 |
| | 32,821 | 949, 950, 949 | 53.8, 54.7, 56.9 | 46.6, 47.9, 47.0 |
| drafts, `-cmoe -ngl 99 --fit off -lm none --moe-cache-mib 2624 --moe-cache-cpu-share 0.95` | 32,821 | 444, 458 | 52.7, 57.0 | 44.6, 44.2 |
| drafts, `-ub 2048 -b 2048 -lm none` | 32,821 | 990 | 51.3 | 55.1 |
| no drafts, `-ub 4096 -b 4096 -lm none`, 64 tokens written | 32,821 | 1,237 | 41.3 | 24.2 |

So the first one is the best for writing (55 tok/s as a mean) and the last one for reading. A share that is not measured costs a lot: on December 27, with `-c 140000`, drafts and only `--moe-cache-fit`, it read 626 to 654 tok/s and wrote 27.4 to 34.7 tok/s with 4,148 and 32,820 tokens (six runs), and with 131,126 tokens 595 and 29.3. With its default settings (only `-c 140000`, no drafts) it read 384, 414 and 418 tok/s with 4,150 tokens, and 398 and 399 with 32,820. It wrote 30.2 to 31.6 tok/s, at 31.7 to 33.1 ms per step.

In use, an earlier build of this fork (d35d96cd2, December 24, 2026) wrote 196.4 and 195.6 tok/s, at 15.1 ms per step. This is from two replays of a part of a coding session: 13 requests in chats of 34K to 100K tokens, with the same answers each time. With the reading of the new tokens in between, about 880 per request, it is 187 to 188 tok/s. The first prompt of 29K tokens is not counted.

One chat that grows from 4K to 1M tokens, December 30, 2026, with the same start script and `bench.py --grow`. Each row adds source code of this repository and then asks three questions, one after the other, with 512 tokens per answer. The answers are left out of the chat again. The reading speed is for the new tokens of the row only, and the first row is the first request after the start. One run:

| tokens in the chat | new tokens | reads them, tok/s | writes, tok/s | ms per step |
|---|---|---|---|---|
| 4,154 | 4,154 | 1,212 | 150.2, 180.5, 166.2 | 16.7, 14.0, 13.1 |
| 32,845 | 28,717 | 2,475 | 167.4, 197.5, 187.2 | 15.0, 15.3, 14.7 |
| 65,632 | 32,813 | 2,391 | 195.4, 189.3, 193.5 | 15.3, 14.9, 14.3 |
| 92,275 | 26,669 | 2,266 | 176.3, 177.6, 197.0 | 14.4, 14.2, 15.0 |
| 131,206 | 38,957 | 2,277 | 181.4, 191.9, 185.7 | 14.4, 15.8, 14.6 |
| 163,993 | 32,813 | 2,253 | 181.1, 179.5, 194.5 | 14.9, 14.4, 14.4 |
| 217,260 | 53,293 | 2,194 | 182.2, 184.5, 172.5 | 14.5, 14.6, 14.4 |
| 262,335 | 45,101 | 2,113 | 180.3, 178.6, 174.4 | 14.7, 14.7, 14.8 |
| 524,498 | 262,189 | 1,991 | 184.2, 178.0, 172.8 | 16.2, 16.7, 15.6 |
| 1,040,229 | 515,757 | 1,754 | 158.3, 181.9, 192.2 | 15.2, 16.4, 17.8 |

Reading all of the 1M tokens took 9 minutes.

## How it got there

The first table is from the original file (December 21 to 23). Fixed prompts with the RAM at 2133 MT/s, three runs or more per number. Only the two numbers at 120K in the first row are from an earlier test next to other programs (one run for reading, two for writing).

| build | what is new | reads 32K / 120K, tok/s | writes at 4K / 32K / 120K, tok/s |
|---|---|---|---|
| llama.cpp f81a5a7 | plain settings, 3 drafts | 337 / 333 | 31.9 / 29.4 / 25.0 |
| 36a3935cd | settings of llama.cpp (batches of 2,048, K/V in Q8_0, its expert cache), and idle card memory holds experts | 1,013 / 903 | 65.7 / 59.0 / 53.2 |
| 55a7aa3f3 | shorter steps, prompts stream the experts | 1,480 / 1,264 | 105.6 / 103.0 / 77.6 |
| 4b62ad8f2 | kernels for small and large batches, longer drafts | 2,375 / 2,219 | 145.0 / 126.1 / 99.1 |

The texts were not the same in all rows, so the steps between them are not exact: with the texts of the last row, 55a7aa3f3 read 1,472 / 1,314 and wrote 112.0 / 106.7 / 85.8 tok/s. A third of the runs at 4K in the last row are short chats.

The next build, d35d96cd2, wrote 171.6 tok/s in the replay in which 4b62ad8f2 wrote 125.9. The same test with the RAM at 3600 in place of 2133 gave 191.9, so the RAM alone made it 12% faster (one run each). The 196 above are from later runs with the start script.

Some of the changes from 4b62ad8f2 to d35d96cd2, measured one at a time, in ms per step (RAM at 2133, chats of 30K tokens where no length is given):

| change | gain |
|---|---|
| K/V in RAM, a block store on the card | 1.21 at 79K tokens, 1.50 at 110K |
| split output matrix | 0.91 at 8K, 1.66 at 110K |
| one operation picks the blocks of the attention | 0 at 8K, 0.77 at 79K, 1.07 at 110K |
| shared expert as one kernel | 0.45 |
| few launches per step, the card waits for the CPU | 0.41 |
| K/V in NVFP4 | 0.35 |
| kernel for experts with 64 values per thread | 0.27 |
| server queue without needless wake-ups | 0.25 to 0.30 |

[How it works](how-it-works.md) has the ideas behind them.

## Quality

The weights are not changed by any of this. The numbers are rounded in another way, because experts are computed on the card or on the CPU, some new kernels add in another order, and the K/V are in 4 bits.

All three columns ran the same file, the uncensored copy, on December 24:

| check | llama.cpp f81a5a7, K/V in FP16 | 4b62ad8f2, K/V in Q8_0 | d35d96cd2, K/V in NVFP4 |
|---|---|---|---|
| hidden facts at 128K tokens | 121 of 129 | 121 of 129 | 121 of 129 (a build shortly before it) |
| loss of the first token after a prompt, mean of 400 prompts (the differences have an error of 0.005) | 0.4830 | 0.4773 | 0.4860 |
| same best token as llama.cpp there | | 98.5% | 97.8% |

- Perplexity with NVFP4 in place of Q8_0: 1.0012 +- 0.0023 times as large, and no loss that grows with depth up to 256K tokens.
- Another text with hidden facts, K/V in NVFP4: 26 of 26 found at 128K tokens, 101 of 104 at 512K, 195 of 209 at 1M (development builds of December 24).
- 4b62ad8f2, one run each: HumanEval 151 of 164, 40 of 40 bug fixes with tools, 36 of 40 math problems. The uncensored copy: 153 of 164, 40 of 40, 36 of 40.
- At temperature 0 the same prompt does not always give the same words. An expert can be on the card in one run and on the CPU in the next one, and the two round differently.
- The build of December 29 against the one of December 27, six prompts of 1,500 to 17,000 tokens at temperature 0, two runs each: the answers of the two builds part after 0 to 320 tokens (320 is the end of the answer), those of two runs of the older build after 0 to 154.

## Images

With the smaller image file that [make_mmproj_small.py](../../scripts/tigweld/make_mmproj_small.py) makes. Its weights stay in the file and go to the card layer by layer while an image is encoded. In the running server (December 27, 2026):

| image | tokens | encoding |
|---|---|---|
| 640 x 480 | about 310 | 0.3 s, the first one after the start 1.0 s |
| 1280 x 720 | about 890 | 0.9 to 1.0 s |
| 1920 x 1080 | about 2,050 | 2.3 s |

In this test all 26 answers were right: 22 about numbers, colors and small text in images, two about chats with an image in them, and two others. The lowest free memory of the card was 275 MiB meanwhile.

## Memory with 1M of context

| card | MiB |
|---|---|
| dense weights | 1,985 |
| compute buffer, lent to experts while the model writes | 1,088 |
| work area for the K/V of a prompt, also lent | 576 |
| index of the attention and its 4-bit copy | 586 |
| split output matrix | 155 |
| K/V: the blocks that were used last and the last 1,024 tokens, and the recurrent state | 180 |
| rows of the large model for the draft layer | 128 |
| experts | 865, and up to 3,000 more when they are free. 300 stay free for the desktop |

RAM: 12.6 GiB of locked weights (12.2 GiB of experts, the rest is the exact output matrix), and up to 6.2 GiB of K/V when the chat has 1M tokens.

## Limits

- The start script saves no chats on the SSD, so after a restart a chat is read again: about a minute for 128K tokens, about 10 minutes for 1M. With `--cache-disk` the server saves chats, but not one of more than 17K tokens that waits in RAM while another one runs.
- If the CPU is late by more than about a second, the request ends with "Compute error." and the next one goes on from the last checkpoint.
- A chat that does not fit in the free RAM gets an error.
