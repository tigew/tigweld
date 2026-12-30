# Muse Glimmer 1.5 30B

A dense model with 52 layers, 1M tokens of context and pictures on a card with 8 GB. The weights alone take 11 GB, so the card and the CPU compute the feed-forward part of each layer at the same time.

| | |
|---|---|
| model file | `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf`, 10.99 GB. Most weights have 1.6 to 3.4 bits, the word table (2.7 GB of the file) has 16 |
| draft model | `DFlash2-Muse-Glimmer-1.5-30B-LowVRAM-L3.gguf`, 0.90 GB |
| image encoder | `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf`, 2.06 GB. It stays on the SSD, the card gets it part by part while it reads a picture |
| context | 1,048,576 tokens, or 400,128 with 4 GB less RAM (`CTX=400128`). The start script takes 400,128 by itself if less than 6,884 MiB of the card are free. K/V in Q4_0, in the 39 layers with a window of 2,048 tokens in Q8_0 |
| memory | 6.9 GiB on the card, and 168 MiB more that the desktop can take back at any time. In RAM: 13.2 GiB in a chat of 24,825 tokens and 16.4 GiB in one of 995,553, and up to 4 GiB of saved chats |
| start script | [run-glimmer.sh](../../scripts/tigweld/run-glimmer.sh). It uses two small [side files](../../scripts/tigweld/README.md#side-files) of this repository. Without them the model runs slower, and 1M tokens do not fit |

## Speed

December 29, 2026, RAM at 3600, the start script with its side files and 1M tokens of context. [bench.py](../../scripts/tigweld/bench.py) sends source files of this repository and a question about them, and the model writes 512 tokens. Nothing comes from a cache. The reading speed is the one of the newest version, which has faster kernels for prompts. The other two columns are from the version before it: the kernels for writing are the same (only the small one that adds up the parts of the attention has changed), and other programs were busy on the PC when we measured the newest one (in that session it wrote 40 to 55 tok/s with 52 to 62 ms per step). Every single run, the first one with 4,274 tokens is the first request after the start:

| tokens in the prompt | reads, tok/s | writes, tok/s | ms per step |
|---|---|---|---|
| 4,274 | 885, 983, 991 | 63.8, 59.4, 54.5 | 47.6, 45.3, 45.3 |
| 32,945 | 1,018, 1,017, 1,024 | 51.4, 56.4, 66.9 | 47.3, 48.4, 53.0 |
| 131,250 | 882 | 43.0 | 57.2 |

On average a step writes 2.2 to 4 tokens, because the draft model guesses ahead. That depends on the text, so ms per step is the better measure of the engine.

One chat that grows from 4K to 1M tokens, December 30, 2026, with the same start script and `bench.py --grow`. Each row adds source code of this repository and then asks three questions, one after the other, with 512 tokens per answer. The answers are left out of the chat again. The reading speed is for the new tokens of the row only, and the first row is the first request after the start. One run:

| tokens in the chat | new tokens | reads them, tok/s | writes, tok/s | ms per step |
|---|---|---|---|---|
| 4,280 | 4,280 | 865 | 67.7, 69.0, 87.5 | 46.6, 44.1, 45.3 |
| 32,968 | 28,711 | 1,024 | 55.9, 54.0, 58.7 | 47.1, 47.3, 47.1 |
| 65,752 | 32,807 | 937 | 56.6, 58.6, 52.5 | 51.3, 50.1, 49.7 |
| 92,392 | 26,663 | 857 | 45.8, 55.2, 54.1 | 53.1, 51.7, 51.9 |
| 131,320 | 38,951 | 795 | 43.4, 48.4, 47.0 | 55.8, 55.9, 56.4 |
| 164,104 | 32,807 | 724 | 46.2, 47.2, 39.1 | 58.6, 58.5, 59.7 |
| 217,368 | 53,287 | 663 | 43.0, 40.4, 45.7 | 63.9, 63.8, 65.4 |
| 262,440 | 45,095 | 602 | 34.6, 46.8, 41.7 | 67.7, 68.2, 68.1 |
| 524,600 | 262,183 | 458 | 28.5, 31.5, 29.2 | 93.5, 97.0, 95.6 |
| 1,040,328 | 515,751 | 297 | 18.4, 20.0, 18.4 | 148.3, 147.4, 149.3 |

Longer chats, December 29, the same settings. The chats are made of source files and manual pages and were saved before. Each answer has up to 300 tokens, the ms are the median step of each draft length, averaged by how often each length occurs in daily use, and the reading speed is for about 4,400 new tokens at the end of the chat. Here too the reading speed is from the newest version and the ms are from the one before it:

| tokens in the chat | reads, tok/s | ms per step |
|---|---|---|
| 24,825 | 954 | 48.6 |
| 76,581 | 832 | 52.8 |
| 382,905 | 462 | 80.7 |
| 995,553 | 242 | 147.4 |

The time per step is about the same with the newest version. We ran both versions in two sessions, in chats of 24,825 and 76,581 tokens. In the first one the newest version was 2.6 ms slower (it still had an earlier rule for the memory that it lends to the desktop). In the second one it was 1 to 3 ms faster, but other programs took more of the CPU while the older one ran (1.4 to 2.6 cores, 0.4 to 1.3 with the newest one). In the two longest chats it took 80.9 and 148.8 ms on a quiet PC, also with the earlier rule, and 87.6 and 156.0 ms in the second session, while other programs used 1.5 to 2.9 cores.

A step takes longer in a longer chat for two reasons: 13 of the 52 layers look at the whole chat, and the chat takes card memory from the weights (52 MiB for each 14,563 tokens).

llama.cpp f81a5a7, the base of this fork, on the same PC on December 29, 2026, with a shorter context (`-c 40000`), one run each. The feed-forward part of the first N layers stays in RAM (`-ncffn N`, the smallest N that works, `-lm none`), all other parts are on the card. While it writes, the CPU computes the parts that are in RAM. With `GGML_OP_OFFLOAD_MIN_BATCH=1` the card computes them too, and their weights cross PCIe in each step:

| settings | tokens in the prompt | reads, tok/s | writes, tok/s | ms per step |
|---|---|---|---|---|
| `-ub 4096 -b 4096 -ncffn 29`, K/V in Q4_0, no drafts | 32,945 | 397 | 2.2 | 463 |
| `-ub 2048 -b 2048 -ncffn 23`, K/V in Q8_0, no drafts | 32,945 | 396 | 2.3 | 426 |
| `-ub 512 -ncffn 16`, K/V in Q8_0, no drafts | 32,945 | 361 | 3.3 | 301 |
| `GGML_OP_OFFLOAD_MIN_BATCH=1 -ncffn 27`, K/V in Q4_0, 7 drafts | 32,945 | 340 | 5.9 | 445 |
| the same with 3 drafts | 32,945 | 340 | 6.0 | 364 |
| the same with 7 drafts | 4,274 | 335 | 8.2 | 440 |
| the same with 3 drafts | 4,274 | 336 | 8.2 | 361 |
| the same with `-ncffn 15`, no drafts | 4,274 | 375 | 5.0 | 201 |

With its default settings, which put whole layers on the CPU, and with 7 drafts it read 313 and wrote 3.5 tok/s with 32,946 tokens in the prompt (December 27).

## How it got there

The first run, with the build made for Qwen4, K/V in NVFP4 and 16K of context: 9.1 to 9.7 tok/s without drafts (the feed-forward part of the last 12 layers on the CPU), 5.7 to 7.2 tok/s with drafts (21 layers), and 106 tok/s for reading 9,763 tokens. Most of the slow reading came from NVFP4: with Q4_0 and nothing else changed it was 325 in place of 113 tok/s.

ms per step, if nothing else is named. They come from different tests, so a row does not always start where the one before ends. The first rows are steps with 4 drafts, the first two of them with 16K tokens of context and K/V in Q8_0. The rows from the tiles on are means over the lengths of the drafts in daily use, in chats of 24K / 75K tokens. A cell is the place of one token in the chat memory (K/V).

| change | before | after |
|---|---|---|
| Kernels for 1 to 3 bit matrices with a few tokens at once (5 in this test), on the card and on the CPU | 341 to 346 | 172 to 174 |
| Each feed-forward matrix is split by neurons, both parts run at the same time. Faster kernels for Q2_K and Q3_K are in this number too | 172 to 174 | 108 to 110 |
| Chat memory that no chat uses yet holds weights until the chat needs it (400K context, short chats, the gain gets smaller as the chat grows) | 147 to 149 | 101 to 103 |
| While the CPU waits for the card, one thread per L3 cache reads the first weights of the next layer | 104 to 108 | 94 to 100 |
| Weights go over PCIe while the CPU computes, a simulated step plans who does what | 89 to 94 | 80 to 81 |
| Split output matrix: the card screens all 202,048 words, the exact rows of the few that count come from RAM. In the same test the drafts got a word list of up to 16,384 words | 82 to 83 | 73 to 74 |
| Drafts of up to 7 tokens, as long as the next one is worth its time, and a split of the matrices that is planned for such steps (2 runs of 6 prompts each, about half of the gain comes from one prompt) | 41.3, 42.6 tok/s | 45.6, 45.6 tok/s |
| New attention kernel for 4-bit K/V: a faster way to load K and V (half of the gain), and K times Q in INT8. One layer, the kernel alone, 512 tokens at 41K / 131K / 393K cells | 16.2 / 52.0 / 158.0 ms | 10.5 / 34.0 / 103.5 ms |
| Faster matrix kernels for prompts, this attention, checkpoints that no longer cut a batch in two, smaller changes: reading 10,863 tokens in pieces of 512 | 354 tok/s | 517, 535 tok/s |
| The same bits in another order: tiles of 4 rows and 512 values. One kernel on each side of the CPU part, denser rows for the CPU, a plan with the new times | 64.5 / 70.3 | 54.9 / 59.0 |
| 168 MiB more of the card, in memory that the driver takes back when the desktop needs it, and a part of the draft model on the CPU | 54.9 / 59.0 | 52.4 / 56.1 |
| A kernel for the tiles with 512 columns: reading 9,231 tokens | 502 tok/s | 800 tok/s |
| 1M in place of 400K tokens of context: all free card memory is one connected area, with a plan for each size of the chat. A chat of 382,905 tokens with a limit of 1M | 93.1 | 84.0 |
| A second attention kernel for long chats. One layer, the kernel alone, 5 / 8 / 512 tokens at 196,608 cells | 0.63 / 0.81 / 51.6 ms | 0.42 / 0.51 / 29.5 ms |
| Attention kernels for prompts: one for the 13 layers that see the whole chat, from 9 tokens on, and one for the 39 layers with a window, from 97 tokens on. One layer, the kernel alone, 512 tokens: 196,608 cells / a window of 2,048 tokens | 29.0 / 0.89 ms | 25.2 / 0.46 ms |
| The loop of the matrix kernel for prompts waits less for its loads (17 to 25% less time, depending on the type of the weights, the kernel alone), and matrices with the same input share its 8-bit copy. With the two attention kernels of the row before, both versions in one session: reading about 4,400 new tokens in chats of 24,825 / 76,581 tokens | 792 / 706 tok/s | 954 / 832 tok/s |
| The 168 MiB that the desktop can take back: while the desktop was in use, parts of them came back and went away again all the time, mostly because the server looks every 0.5 seconds but asked for missing pages only in every second look. Now each look asks for them, and a loss within 50 steps after a return doubles the wait until the next return, from 1 to at most 16 seconds. The time per step that this coming and going cost, as a mean over all steps of the same two chats (before: 63 times in 613 steps, after: 6 times in 667) | 2.9 | 0.2 |

With so many weights outside of the card, drafts first made the model slower: each extra token in a step was expensive, and the draft model took card memory from the layers. Only the kernels for a few tokens at once and the split turned this around.

On our PC the model file is a mix: 75 of the matrices (30 of the feed-forward part, 45 of the attention) come from the other files of the same maker, with fewer bits, and the K and V weights have 4 and 5 bits in place of 8. The model has the same measured quality as the file of the table with K/V in Q4_0 in all layers, because the chat memory of the layers with a window is finer (Q8_0). Both changes together: 49.9 / 54.3 -> 46.5 / 50.6 ms per step. The start script uses the file of the table as it is.

More in [How it works](how-it-works.md).

## How exact it is

- Sums over many cells. In a test with made-up data and batches of 512 tokens, plain FP16 sums gave 72% of the right value when the attention was spread evenly over 131,072 cells, and 27% over 393,216 cells. While writing (1 to 8 tokens) they were right. The first of the new attention kernels moves its FP16 sums to FP32 after 1,024 cells for this reason, the newer ones move them to a second set in FP16 (next point).
- The newer attention kernels add in FP16 for 1,024 cells and then move their sums to a second set, which is in FP16 too. The start script uses them in every chat for the layers that see the whole chat, and for batches of 97 tokens and more in the layers with a window. A simulation of the one for up to 8 tokens with real K, V and Q of the model has an error of 0.2% per layer in a chat of 1.06M tokens. The 4 bits of K alone cost 6.6% per layer, the ones of V 3.8%.
- The newest kernels for prompts (two attention kernels and the loop of the matrix kernel, see the table above): the log loss of the model with them is the same within the noise of the test. Answers with 62,244 tokens: 0.5772 -> 0.5774 (+0.0002 +- 0.0005). Tool calls with 1,761 tokens: 0.7456 -> 0.7470 (+0.0014 +- 0.0019). The attention kernel for the layers with a window has the same error as the one before it in a test with made-up data (0.00018).
- K times Q in INT8: in a test of the whole attention on the card with made-up data, the error was the same as with FP16 (0.0002 to 0.0003). All 404 tests for attention with Q4_0 in `test-backend-ops` pass with the switches of the start script. 14 of them run the first of the new kernels: large values of V cancel out over 8,192 cells there, and the limit is 0.03. The others have other shapes and run other kernels (limit 0.0005). The newer kernels for Q4_0 have a test of their own, `test-cuda-attn-long` (limit 0.001 to 0.005).
- Finding small facts in a very long chat: one chat of source files, grown to 1,040,000 tokens, with a line like "the locker number of Marlow is 14401" about every 16,000 tokens. At 250K, 500K, 750K, 1,000K and 1,040K tokens we asked for 12 of these numbers, picked at random from the whole chat: 12 of 12 were right each time. This was one run with the model file of our PC, and it tests finding, not understanding.
- The new tensor core kernel for IQ1_M has twice the error of the old one, the ones for IQ2_S and IQ2_XS 8 to 11% more.
- The split output matrix can leave out words that are more than 10 logits below the best one (less than 1/22,000 of its probability). Its safety distance for the error of the rough copy is 3 standard deviations (Nano 4, Qwen4 6), so about 1 in 740 words that stand right at this limit are missed.
- The largest rounding is not in the kernels: K/V has 4 bits, and most weights have 1.6 to 3.4 bits. We did not measure what that costs with this model, and there was no large benchmark of its quality.

## What did not work

- 100 tok/s was the goal and is not reached. Card, PCIe, CPU and RAM are all busy at the same time.
- Skipping weak parts of the chat: 90% of the attention of a typical head goes to about 4,100 of 81,000 cells, but which ones is only known after the search, and a block of cells that no head needs is rare.
- Huge pages for all memory: the system moves pages while the CPU needs the RAM. Only for memory that asks for them they save 1.2 ms per step.
- Threads fixed to cores (no gain in the model, 6 to 9% slower in a loop of the CPU kernels), core scheduling (25% slower in the same loop), 11 threads in place of 12 (the same speed in an early test).
- Compressing the weights without loss: a sample of about 46 MiB of the file could shrink by only 3.6 to 5.5%.
- Draft trees (on paper -3 to +7%, the middle is +1%) and more than 7 drafts. In an older build the same test gave 35.9 tok/s with up to 7 drafts and 30.2 tok/s with up to 10: a step with 7 drafts took 102 ms, one with 8 took 125 ms and one with 10 took 196 ms.
- 2 bits for the attention weights and 3 bits for K/V: the text gets worse.
