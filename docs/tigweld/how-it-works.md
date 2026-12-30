# How it works

The weights of the three models have 11 to 34 GB, and the card has 8 GB. Qwen4 also has a word table of 41 GB, which stays on the SSD. So most of the work here is about three questions: which bytes are on the card, who computes the rest, and who waits for whom.

| Place | Size | Speed |
|---|---|---|
| card memory | 8 GB, about 7.2 GiB of it are free next to the desktop | 448 GB/s on paper |
| PCIe 3.0 x16 | | 12.8 GB/s measured, one direction |
| RAM | 32 GB DDR4-3600, two channels | 57.6 GB/s on paper |
| SSD | NVMe | 3.1 GB/s measured |

The numbers below come from December 2026 and from the PC that is named in the [README](../../README.md). Most of them compare two runs, with and without the change. Some compare two builds, and then other changes can be in the number too. Most tests are one to three runs. They come from different days and builds, so do not add them up. The RAM ran at 2133 MT/s until December 24 and at 3600 MT/s after that. On this page all numbers of Qwen4, except the 2.3 s for an image, are from before that day's change, those of Nano and Glimmer from after it.

Some words that come up often:

- **Expert:** a small part of a layer. In a mixture of experts each token uses only a few of them, so the others can stay outside of the card. The other weights are called dense, every token needs them.
- **Step:** one round while a model writes: the drafts, the check of the drafts by the large model and the choice of the words. It writes one or more tokens.
- **Draft:** a guess for the next token, made by a small model or an extra layer. The large model checks several guesses at once. **Row:** one token in such a check.
- **K/V, or chat memory:** what the attention keeps of each token of the chat.
- **Router:** the matrix that picks the experts of a token.
- **Kernel:** a small program that runs on the card. **Launch:** a call that starts one kernel or a recorded list of them.
- **Pinned RAM:** RAM that the system cannot move. The card can read and write it by itself.
- **Checkpoint:** a copy of the recurrent state, so that the server can go back to an earlier place of a chat.

The names that start with `TIGWELD_` are [switches](switches.md). Without them nearly all of this is off, the rest is in the list of what is [always on](switches.md#always-on).

- [Memory](#memory)
- [Card and CPU at the same time](#card-and-cpu-at-the-same-time)
- [Long chats](#long-chats)
- [Prompts](#prompts)
- [Drafts](#drafts)
- [Server](#server)
- [What did not work](#what-did-not-work)
- [Related work](#related-work)

## Memory

### Idle card memory holds experts

llama.cpp has a cache that keeps the most used experts of a model on the card (`--moe-cache-mib`). While the model writes, it also uses the compute buffer, which is only full while a prompt is read. Here the cache has two more places: chat memory that the chat has not reached yet, and free memory of the card. When the server needs the memory itself, the cache gives it back first. The start scripts of Qwen4 and Nano keep 300 MiB free for other programs.

Qwen4: 59.5 -> 45.3 to 46.2 ms per step with the same context and the same prompt speed (4 runs, two of them with a smaller share for the CPU). Only idle chat memory and the compute buffer were used. In the 59.5 ms, llama.cpp's own use of the compute buffer was off. One run with it had 55.9 ms against 59.3. The cache has room for up to 2,783 experts in place of 854. As a test, the experts in the cache were read back from the card again and again and compared with the originals: 1,631,730 comparisons, no difference.

`TIGWELD_MOE_CACHE_ELASTIC`, `TIGWELD_LEND_ALL`, `TIGWELD_SPARE_MIB`, `TIGWELD_ONE_RANGE`. Code: `src/llama-moe-cache.cpp`. Related work: BigRabbit.

### A model that does not fit in the RAM

The file of Nano has 34.1 GB (31.7 GiB). The PC has 32 GiB of RAM, of which Linux and all programs together can use 30.8 GiB. So the most used experts are on the card, the next ones in pinned RAM, and the rest is read from the SSD when it is needed. While the model writes, three use counts decide who stays in RAM. In the first one a use counts half after 64 tokens, so it follows the text. In the second one that takes 8,192 tokens, so it keeps the favorites. The third one (1,024 tokens) counts only the tokens that the model writes. While a long prompt is read, those stay that are probably needed again soonest. When another program needs RAM, the store gives some back and takes it again later. It looks 4 times a second and waits for the end of the batch that runs.

While the model writes in a chat of 292,000 tokens, 45 to 49% of the expert uses are on the card, nearly all others in RAM, and 0.6 to 2.5% come late from the SSD.

`TIGWELD_MOE_STORE_MIB` and the other `TIGWELD_MOE_STORE_` switches. Code: `src/llama-moe-store.cpp`. Related work: ChonkStream, Strata, MoE-Infinity, ProMoE.

### What a prompt may push out

A large batch of a prompt uses nearly all experts of a layer. The answer after it uses only a few of them, and other ones. If the prompt simply takes all places, the first steps of the answer wait for the SSD. These rules are for that:

- The last large batch of a prompt does not push the experts out of RAM that the answer will probably need. After it, the 600 most used ones that are missing are read again in the background.
- For the places on the card, a whole batch of a prompt counts like 16 written tokens. The places that a prompt had borrowed are not filled at once with the first experts that are missing, but step by step with those that are used often.
- An expert in borrowed card memory has no second copy in RAM. That was 1.15 GB of the same bytes twice. It goes back to RAM before the owner of the memory needs it.
- A block of RAM that holds experts of one size can change to another size.

The test is a recorded session of an agent with Nano: 38 requests, 181,000 tokens to read and 17,600 to write, with the same text each time. The rules for the card alone, turned on and off from answer to answer (29 pairs): 4.0 +- 0.6% less time to write. From the version of December 27 to the one of December 29 the time that a step waits for the SSD went from 3.1 to 0.9 ms, with the same amount of RAM for experts. That is one run each, with all changes together. In an earlier test the rules for the RAM alone, without the third point of this list, brought 3.5 -> 2.3 ms.

`TIGWELD_MOE_STORE_LAST`, `TIGWELD_MOE_STORE_REFILL`, `TIGWELD_MOE_STORE_MOVE`, `TIGWELD_MOE_LENT_ONLY`, `TIGWELD_MOE_PROMPT_USES`, `TIGWELD_MOE_FILL`, `TIGWELD_MOE_SWAP_AFTER`.

### The output matrix is split

The last matrix of a model has one row per word, and only the best few words count. Here the card keeps the exact rows of 16,000 to 37,000 words (the most used ones and the last ones of the chat) and a rough copy of all rows with 1 or 2 bits per value and a known error. The best of the exact rows set a limit. The rough copy rules out the words that cannot reach it, and the card reads the exact rows of the few that are left from RAM. The memory that gets free holds experts, with Glimmer other weights.

| Model | On the card before | After | Check |
|---|---|---|---|
| Qwen4 | 397.9 MiB | 155.2 MiB | 0 of 108,824 needed logits missed, all with the same bits |
| Nano | 408.0 MiB | 161.7 MiB | 0 of 464 close entries missed in 250 states |

With Qwen4 the check of the drafts is 0.9 ms shorter at 8K tokens of chat and 1.7 ms at 110K. The limit is a statistical one: the chance to miss a row that stands right at it is about 1e-9 for Qwen4, 3e-5 for Nano and 1e-3 for Glimmer. Glimmer also leaves out words that are 10 logits below the best one. Requests to Qwen4 that need all logits at each step take 20 to 30 ms longer per step.

`TIGWELD_SPLIT_HEAD`, together with `TIGWELD_DRAFT_VOCAB` and `TIGWELD_DEVICE_TOP_K` or `TIGWELD_DEVICE_MIN_P`. Code: `ggml/src/ggml-cuda/split-head.cu`. Related work: Qwen4-8G-Turbo, PolyStrata, Strata, L2S, SVD-softmax, RaBitQ.

### An image encoder without memory of its own

The weights of the image encoder stay in the file and go to the card layer by layer while an image is encoded. An image takes longer when the file is not in RAM yet.

| Model | Image | Card | CPU | Free card memory that it needs while it runs |
|---|---|---|---|---|
| Qwen4 | 1920 x 1080 | 2.3 s with the model loaded | 36.6 s (8 threads, low priority) | about 325 MiB (calculated), with the [smaller image file](../../scripts/tigweld/README.md#model-files) |
| Nano | 1280 x 720 | 1.8 to 1.9 s, with or without the model loaded | 47.2 s (12 threads, low priority) | 48 MiB |
| Glimmer | 1280 x 720 | 1.8 s with the model loaded | 31 s (12 threads, with the model loaded) | 48 MiB |

The first images after a start take longer, up to 3.9 s with Nano, because their weights are not in RAM yet. The times of Qwen4 and Nano on the CPU are without the language model next to it.

`TIGWELD_MMPROJ_HOST`. Code: `tools/mtmd/mtmd-subcontext.cpp`.

## Card and CPU at the same time

### The card waits for the CPU by itself

The CPU computes the experts that are not on the card, so a step goes back and forth between the two at each layer. Normally the CPU starts more than 2,000 kernels for a step and waits for their results in between. Here the work of a whole graph is recorded and sent ahead in a few launches. The kernels write the numbers of the picked experts to pinned RAM, where the CPU waits for them. A small kernel on the card waits for the result of the CPU in the same way.

Qwen4: -0.41 +- 0.02 ms per step (30K tokens of chat). If the CPU is late by more than about a second, the request ends with an error, and the next one goes on from the last checkpoint.

A kernel that waits has three rules. The first and the third one come from tests that failed, the second one from a review of the code. If its blocks also wait for each other, it needs a cooperative launch. It must leave a unit of the card (SM) free if the CPU can need the result of another kernel meanwhile. And the other kernel must be able to start there: a unit changes its split of cache and shared memory only while it is idle, so the other kernel has to be content with the split that is there.

`TIGWELD_ONE_LAUNCH`, `TIGWELD_ROUTER_HOST`, `TIGWELD_ROUTER_FLAG`, `TIGWELD_HC_HOST`. Code: `ggml/src/ggml-backend.cpp`. Related work: Ostinato, Strata, Basalt.

### Kernels for 1 to 8 tokens

While a model writes, a step has 1 to 8 rows. A chain of small kernels reads the same numbers several times. Here several operations are one kernel: the router with its top-k, the recurrent layer between its two large matrices, the mix of the residual streams, the front of the attention. New matrix kernels read each weight once for all rows.

Qwen4: 26.5 -> 23.9 ms per step (4K tokens of chat). Glimmer: new kernels for 1 to 3 bits on the card and on the CPU together 341 to 346 -> 172 to 174 ms per step with 4 drafts. Nano: the second matrix of the experts of a layer 67.2 -> 32.1 us for one token (the kernel alone), because the 16 lanes that work together no longer read from the same banks of the shared memory.

Two newer kernels are for Nano. One does all the work between two layers, from the sum of the experts to the router of the next layer: 26 operations in one launch, 2.3% less time per step, and another 0.6% since it writes its results straight to RAM. The other one loads low-bit weights as one steady stream of whole cache lines, and several matrices with the same input share one launch: 1.9% less. Both were turned on and off within the same session, the error of these numbers is about 0.3%.

`TIGWELD_ROUTER_FUSE`, `TIGWELD_GDN_FUSE`, `TIGWELD_HC_FUSE`, `TIGWELD_ATTN_FUSE`, `TIGWELD_NEMO_FUSE`, `TIGWELD_MOE_RELU`, `TIGWELD_MMVQ_FEW`, `TIGWELD_MMVQ_WIDE`, `TIGWELD_MMVQ_FLOW`, `TIGWELD_MMVF_FEW`, `TIGWELD_MOE_FEW`, `TIGWELD_CPU_FEW`. Code: `ggml/src/ggml-cuda/q8-share.cu`, `attn-front.cu`, `mmvq-wide.cu`, `mmvq-flow.cu`, `nemo.cuh`, `nemo-hand.cuh`, `moe-relu.cuh`, `ggml/src/ggml-cpu/few-rows.cpp`.

### Zeros are skipped

The experts of Nano use a squared ReLU, and 84% of their hidden units are exactly zero for a given token. The second matrix is in RAM by columns, so the CPU reads only the columns of the units that are not zero. When the card needs such an expert, a kernel turns the columns back into rows. For one token on one core, single columns in place of groups of 8 columns brought 145 -> 83 us for one expert, with the same bits.

Part of the expert store (`TIGWELD_MOE_STORE_MIB`). Code: `ggml/src/ggml-cpu/moe-relu-x86.h`. Related work: Basalt, QEngine and SmallTide skip the zeros too.

### Dense layers are split by neurons

Glimmer has no experts, and 5.2 GiB of its feed-forward weights have no fixed place on the card (2.9 GiB with 400K of context). These matrices are split by neurons: the card computes some of them and the CPU the others, at the same time. Five more things take work from the CPU:

- Chat memory that is still empty holds weights: 147 to 149 -> 101 to 103 ms per step at the start of a chat with 400K of context.
- In each step some weights (917 MiB in this test) go over PCIe into a small ring while the CPU works on others: 89 to 94 -> 80 to 81 ms.
- All of the free card memory is one connected area. The chat memory for 1M tokens takes 3.7 GiB, in pages of 2 MiB. The pages that the chat has not reached yet get a second address right behind the other weights, the last ones first. With each 14,563 tokens 52 MiB go back to the chat, and the next one of 72 plans says which weights leave. With a limit of 1M tokens, a chat of 382,905 tokens took 93 ms per step without this and 84 ms with it. Up to 400K tokens the higher limit costs almost no time.
- 168 MiB are in managed memory. The driver takes them back when another program needs card memory, and the CPU computes these parts until they return. A missing part of 28 MiB costs about 1 ms per step. Twice a second the server asks for the pages that are gone. A part leaves if more than half of its pages are gone and there is no room for them. One step takes 12 ms longer when a part leaves, and one 36 ms longer when it comes back, so a part has to stay for about 50 steps. If one leaves sooner after a return, the wait until the next return doubles, from 1 to at most 16 seconds.
- A planner simulates a step and decides who computes what.

`TIGWELD_FFN_CPU_MIB`, `TIGWELD_FFN_LEND`, `TIGWELD_FFN_RING`, `TIGWELD_FFN_POOL`, `TIGWELD_FFN_LOAN_MIB`. Code: `src/llama-ffn-split.cpp`, `ggml/src/ggml-cpu/ffn-host.cpp`. Related work: PowerInfer.

### The CPU reads ahead

A small linear map guesses the experts of the next layer from the input of this one. Those that are not on the card are read from RAM into the L3 caches while the card still works. Qwen4: the check of 4 tokens by the large model takes 1.7 ms less.

`TIGWELD_MOE_CACHE_NEXT`, `TIGWELD_L3_READ`. Related work: Strata, ProMoE.

## Long chats

### A million tokens with 8 GB

10 of the 40 layers of Qwen4 have an attention that reads at most 512 blocks of 4 tokens, no matter how long the chat is. So the whole chat memory is in pinned RAM, and the card has only the last 1,024 tokens and the 4,096 blocks per layer that were used last. A kernel finds the blocks that are missing and reads them from RAM itself.

A chat of 1M tokens needs 6.2 GiB of RAM and about 590 MiB on the card for the index. In a chat that grew to this length (December 30) it wrote 158 to 192 tok/s there, at 15.2 to 17.8 ms per step. A context of 1M in place of 128K costs 0.19 ms per step in chats of 30K tokens, which is within the noise.

The keys and values are in NVFP4, a format with 4 bits. This model was trained for it, so this says nothing about other models. It takes 47% less memory than Q8_0. In a text with hidden facts the model found 121 of 129 at 128K tokens, the same number as llama.cpp with FP16. In another one it found 101 of 104 at 512K and 195 of 209 at 1M.

`TIGWELD_KV_SLOTS`, `TIGWELD_QSA_ONE`, `TIGWELD_QSA_SCAN`, and `TIGWELD_KPOOL_PACK`, which the others need. Code: `src/llama-kv-slots.cpp`, `ggml/src/ggml-cuda/qsa-scan.cuh`. Related work: Basalt, PolyStrata, QEngine, Qwen4-8G-Turbo, AVSG.

### Chat memory in two places

Nano needs 6,120 bytes of chat memory per token: K, V and search keys of 8 attention layers and of the draft layer. For 1M tokens that is 6.0 GiB, and the card has to hold much more than that. But an attention layer reads only 2,048 rows for a new token, however long the chat is.

So the chat memory has addresses for all 1M tokens and is made of pages of 2 MiB. Each page is on the card or in RAM, and the kernels do not know which: the card reads both at the same addresses. The start script gives it room for 400,640 tokens on the card. Up to about 399,000 tokens all pages are there, and nothing is different from before. In a longer chat all search keys stay on the card, because the search reads every one of them. The oldest rows of K and V stay there too, the newer ones are in RAM. A full chat of 1M tokens needs 3.7 GiB of RAM for that.

One chat grew to 1,026,155 tokens (public source text, one run): read at 1,748 tok/s up to 349K tokens, 1,152 at 700K, 923 at 1M; an agent wrote 82, 64 and 56 tok/s there; all 56 questions about hidden facts were answered right.

Things we learned: a recorded list of kernels stays right when a page changes its place. One copy call that touches pages of both kinds crashes in the driver, so a copy is split at each page that is in RAM. How much of the chat memory is on the card hardly matters for the speed of writing: with room for 220,160 tokens a chat of 292,000 tokens wrote at 80 and 83 tok/s, with room for 400,640 at 83 and 84. Reading gets a little slower when a part of it is in RAM.

`TIGWELD_KV_DEVICE_CELLS`. Code: `src/llama-kv-pages.cpp`, `ggml/src/ggml-cuda/pages.cuh`. Related work: AVSG.

### A search that reads half of the bytes

To find the best 512 of 262,144 blocks, a kernel first scans a copy of the keys with 4 bits and one error value per key. Only keys that can still win get their exact score: 69 in place of 136 bytes per key. The limit is a statistical one, 6 times the usual error of a key. No list was wrong in our tests, which is no proof. While the search runs, one part of the card already reads the blocks from RAM that are almost surely in the list.

This search is used while the model writes, in chats of 65,536 tokens and more. In shorter ones reading the full keys is as fast.

`TIGWELD_QSA_SCAN`, `TIGWELD_QSA_LOAD`. Code: `ggml/src/ggml-cuda/qsa-scan.cuh`. Related work: Strata, RaBitQ.

### Lists in place of masks

The attention of Nano picks the best 2,048 keys for each token. llama.cpp turns this into a mask over the whole chat, and for this model its attention reads every cell. Here the search gives a list, and the attention reads only those rows. In a test of one layer with made-up data, 256 tokens and 131,072 keys, search and attention together took 3.7 ms with lists and 21.4 ms with masks. The attention skipped the masked cells there too, so most of the gain is in the search: 17.1 -> 1.7 ms. The two ways do not pick exactly the same keys: 169 of 524,288 were different, most likely because the scores are rounded in another way.

The search takes a random sample to guess a limit, keeps the keys above it and sorts only these. Tokens with a bad guess go through a slower exact way. In two prompts with 268,000 tokens together no token needed it. At the end of a chat of 1M tokens it was needed in 7 of 97,896 searches (one search for each token and layer).

`TIGWELD_INDEXER_LISTS`. Code: `ggml/src/ggml-cuda/lightning-indexer.cu`, `ggml/src/ggml-cuda/fattn-lists.cu`. Related work: Scream-P100 has the same kind of search and attention over the list. llama.cpp #35176 lets the attention of this model skip the masked cells, and that change is in here too.

### Attention over 4 bits in integers

For Glimmer there is a new attention kernel for K/V in Q4_0. It loads K and V in a faster way, multiplies K and Q in INT8 on the tensor cores and stops at the last cell that is in use. One layer, the kernel alone, 512 tokens over 41K / 131K / 393K cells that are all in use: 16.2 / 52.0 / 158.0 -> 10.5 / 34.0 / 103.5 ms. Half of the gain comes from the loading.

In a test of the whole attention with made-up data the error was the same as with FP16 (0.0002 to 0.0003). All 404 tests for attention with Q4_0 in `test-backend-ops` pass with the switches of the start script. 14 of them run this kernel: large values of V cancel out over 8,192 cells there, and the limit is 0.03. The others have other shapes and run other kernels (limit 0.0005). The newer kernels for Q4_0 have a test of their own, `test-cuda-attn-long` (limit 0.001 to 0.005).

This kernel now moves its FP16 sums to FP32 after 1,024 cells. With FP16 sums alone, attention that is spread evenly over 131,072 cells gave only 72% of the right value in batches of 512 tokens. That was a test with made-up data. With random data, and with the 1 to 8 tokens of a writing step, the value was right.

In a very long chat this kernel still took most of the time. For up to 8 tokens there is a second one. It reads the cells of both K/V heads at once, so each row comes from the card memory in one piece, loads the next cells while it computes, and keeps its loop below 16 KB, the size of the instruction cache of a quarter of an SM. One layer, the kernel alone, 196,608 cells with 4 / 5 / 6 / 8 tokens: 0.43 / 0.63 / 0.81 / 0.81 -> 0.29 / 0.42 / 0.42 / 0.51 ms. With 512 tokens it took 29.5 ms in place of 51.6 ms.

For more than 8 tokens, so while the model reads, a third one has taken its place. A block works on 16 tokens and one K/V head. Half of its threads multiply K and Q in INT8 and compute the weights, the other half add up V in FP16. So both loops are short, and while one half waits for the memory the tensor cores work for the other half. One layer, the kernel alone, 512 tokens with K, V and Q of a real chat of 81,224 tokens: 12.0 -> 10.6 ms over 81,216 cells, 29.0 -> 25.2 ms over 196,608 cells (the same cells repeated).

39 of the 52 layers of Glimmer have a window of 2,048 tokens and K/V in Q8_0. For prompts they have a kernel of their own. It also multiplies K and Q in INT8, and it skips the cells that no token of a block can see. One layer, 512 tokens: 0.89 -> 0.46 ms. Below 97 tokens the older kernel is faster and stays in use, because a block always has places for 16 tokens and few blocks leave most of the card without work.

FP16 sums cannot hold many cells, and FP32 sums take twice the time. So the three newer kernels add in FP16 for 1,024 cells, then they move the sums to a second set in FP16 with a factor of 1/256, and no block takes more than 65,536 cells. In a simulation of the second one with real K, V and Q from a chat of 1.06M tokens the error is 0.2% per layer. The 4 bits of K alone cost 6.6%. Such a move first took 19 us, because each of the 64 values of a thread was read alone and waited for its answer. Now 32 are read at a time, and it takes about 4 us.

`TIGWELD_FATTN_Q4`, `TIGWELD_FATTN_LONG`, `TIGWELD_FATTN_WINDOW`, `TIGWELD_MASK_LENS`. Code: `ggml/src/ggml-cuda/fattn-mma-f16.cuh`, `ggml/src/ggml-cuda/fattn-long.cu`, `ggml/src/ggml-cuda/fattn-window.cu`. Related work: llama.cpp #35562 and #35767 for the sums.

## Prompts

### The next layers arrive while the card computes

A large batch needs nearly all experts of a layer. They go to the card in a ring while the layer before still computes. That is a known method. Batches of 4,096 tokens use each upload twice, and there are new kernels for large batches.

Qwen4, 120K tokens: 903 -> 1,264 tok/s in a first round and 1,314 -> 2,219 tok/s in a second one. llama.cpp with its default batches of 512 tokens read 130K tokens at 304 tok/s on the same PC. Plain options of llama.cpp bring a part of the gain: in an earlier test, batches of 2,048 tokens and K/V in Q8_0 were 2.5 times as fast (337 -> 832 tok/s at 32K tokens). With batches of 4,096 it read at 935 to 1,070 tok/s, but then it wrote only 18 tok/s in place of 26, because the larger buffer takes the place of experts.

`TIGWELD_STREAM`, `TIGWELD_RING`, `TIGWELD_PARTS`, `TIGWELD_PP`. Code: `src/llama-moe-cache.cpp`, `ggml/src/ggml-cuda/pp.cu`.

### Large batches in a small buffer

A batch of 4,096 tokens needs a compute buffer that did not fit next to 400K of chat memory. The recurrent and the dense blocks of Nano now compute a batch in parts of 512 tokens, and values that live only inside a fused kernel get no memory. The buffer has 608 MiB now (584 on December 27). A prompt of 286,000 tokens: 902 -> 1,399 to 1,445 tok/s, with some other changes of that day.

`TIGWELD_NEMO_PART`, `TIGWELD_NO_MEMORY`. The recurrent layer computes many tokens at once, an idea from Basalt.

### Weights are unpacked once per batch

A matrix with 2 to 4 bits has to be unpacked before the tensor cores can use it. The usual kernels do that again for every 128 tokens. In a batch of 4,096 tokens the large dense matrices of Nano are now unpacked once, into 8-bit numbers in the order in which the registers want them. After that a kernel has nothing to do but products and sums. All matrices of a recurrent layer with 4,096 tokens: 16.0 -> 7.6 ms in IQ3_S and 14.4 -> 7.6 ms in Q8_0.

The attention over lists has a kernel for large batches too. 1,024 tokens: 4.2 -> 1.6 ms in a chat of 24,576 tokens and 13.0 -> 2.7 ms with 200,000.

The numbers of a batch are rounded a little differently then. Over 20,300 positions the next-word probabilities differ by a KL divergence of 0.0023. Two runs with the same settings differ by 0.0015, because an expert is computed by the card in one run and by the CPU in the next one.

`TIGWELD_PP=3592`. Code: `ggml/src/ggml-cuda/pp-packed.cu`, `ggml/src/ggml-cuda/fattn-lists-pp.cuh`.

### Loads that do not wait for each other

Glimmer reads a prompt in batches of 512 tokens. In a chat of 33K tokens about two thirds of that time are products with matrices of 1 to 3 bits. Their kernel unpacks 64 rows of a matrix into 8-bit numbers and multiplies them with the numbers of all 512 tokens.

The compiler uses one of the six counters of a group of 32 threads for all of its loads from the card memory. So a wait for one load is a wait for all loads that are on their way, and the compiler likes to start new loads right before such a wait. Each step of the loop waited for loads that had just begun. Now the loads come in groups. Each group starts right after the wait for the group before, and two instructions without an effect keep the compiler from moving it. This loop takes 17 to 25% less time, depending on the type of the matrix, and 22.7% less with the mix of types in Glimmer.

Most of these matrices are on the card in another order of the same bits, in tiles of 4 rows and 512 values. Matrices in tiles with the same input now share its 8-bit copy. In the attention of Glimmer these are Q and the gate; K and V are not in tiles and still make their own. For groups of 512 tokens 64 numbers of it have a common scale, 32 before. The error against the exact product grows a little, from 0.0140% to 0.0147% (Q2_K) or from 0.0029% to 0.0036% (Q3_K) of the squared sum, far below the error of the weights themselves. The activation in the feed-forward part and the small operations between two parts of a layer (two sums, two norms and their factors, one kernel now) write this copy themselves, and then an input that nothing else reads gets no memory. For the input of the output matrix of the attention a small kernel still makes the copy.

`TIGWELD_TILES`. Code: `ggml/src/ggml-cuda/mmq-tiles.cu`, `ggml/src/ggml-cuda/mmq-tiles-src.cu`.

### A table of 41 GB that stays on the SSD

Qwen4 looks up 16 rows of 256 bytes in a table of 41 GB for each token, and each row is in another 4 KB page of the file. The table is never loaded as a whole. Threads start the reads for the next batch while this one computes, and each draft starts the reads of its own rows.

`TIGWELD_PLE_AHEAD`, `TIGWELD_PLE_DRAFTS`.

## Drafts

All three models have a small draft layer or draft model that guesses the next tokens, and the large model checks all guesses in one step. The check itself is exact: it does not change the probabilities of the text.

- The draft length follows the measured price of a row. A guess only goes into the check if it is likely enough to be right to be worth the time of its row. Glimmer, up to 7 guesses in place of always 4: 41.3 and 42.6 -> 45.6 and 45.6 tok/s.
- Qwen4 makes drafts of up to 6 tokens and stops early when it is not sure: 111.3 -> 119.8 tok/s against always 3 tokens.
- The draft head knows only 16,000 to 37,000 words: the most used ones and the last ones of the chat. A missing word costs a wrong guess, not a wrong answer. Qwen4: -2.5 ms per step with a first list of about 37,000 words, and about 0.2 ms more with the 16,000 that it uses now. Related work: FR-Spec, Strata.
- Block verification ([arXiv 2403.10444](https://arxiv.org/abs/2403.10444)) accepts a few more drafts at temperatures above 0: 1.6% more tokens with 4 guesses and 2.8% more with 7, in a simulation for Glimmer. Qwen4 does not use it.
- The graphs of the different lengths are kept, so a new length does not build a graph again (a port of [llama.cpp #31156](https://github.com/ggml-org/llama.cpp/pull/31156)).

`TIGWELD_SPEC_ADAPTIVE`, `TIGWELD_SPEC_STOP`, `TIGWELD_DRAFT_VOCAB`, `TIGWELD_BLOCK_VERIFY`, `TIGWELD_GRAPH_ARENAS`.

## Server

The server has one slot, and an agent is the user.

- **The chat goes first.** Agents also send side requests, such as titles and summaries. The server takes requests with a small token limit and without tools for such jobs, stops them when a message of the chat comes, keeps their state and lets them go on later. One check with Nano and a short chat: 0.39 s to the first token of the chat while a side request was writing. (`TIGWELD_BACKGROUND`, set in the scripts of Nano and Glimmer, there only for long jobs, and not for Qwen4)
- **Chats come back.** A chat that has to leave goes to the RAM, or straight from the card to a file if the RAM is full. One of 296,000 tokens (Nano) came back from its file with its first word after 3.1 s. Reading it had taken 215 s. Chats of Qwen4 with more than 17K tokens that wait in RAM are not written to a file. (`--cache-disk` of llama.cpp, extended)
- **A long chat of Qwen4 is put aside without a copy.** When another chat takes its place, its K/V stay where they are in RAM and only get a new address: 0.8 s each way for 1M tokens. Related work: Qwen4-8G-Turbo. (`TIGWELD_PARK`)
- **The tokens stay the same.** Clients send an answer back as text, and it can turn into other tokens. The server remembers the tokens that the model wrote. (`TIGWELD_KEEP_SPLITS`)

## What did not work

- **Long drafts of a fixed length.** 8 or 16 guesses per step were slower than 3 with Qwen4: 25.2 and 16.3 against 39.8 tok/s at that time.
- **Uploading guessed experts.** A simulation promised a gain of 2.4 ms per step, the real server showed no gain. The same guesses help when the CPU reads them into its cache.
- **Guessing experts early for Nano.** 10 names per token found 68% of the cold experts, but each one that came early pushed out another one that was often needed too. A turn took 2.28 to 2.41 s with it and 2.23 s without.
- **Fewer experts per token** (6 in place of 8, Qwen4). The step was 10 to 15% cheaper and four small test sets showed no loss, but the output changed clearly, and in tasks with several turns the model wrote 18% more.
- **All dense matrices in Q6_K** (Qwen4). That frees 398 MiB, but the step was slower (26.8 against 26.1 ms) and the text a little worse. With only the four large matrices of each layer a step was 0.5 ms shorter, also with a small loss of quality.
- **Block solver for recurrent layers.** Correct, but slower than one token after the other: 3.14 against 2.08 ms for 2,048 tokens.
- **Threads fixed to cores, core scheduling, huge pages** (Glimmer). Fixed threads: no gain in the model, 6 to 9% slower in a loop of the CPU kernels. Core scheduling: 25% slower in the same loop. Huge pages: less than 1%.
- **Compressing weights without loss** (Glimmer). A sample of the file could shrink by only 3.6 to 5.5%.
- **Stopping early in the first matrix of an expert** (Nano). A safe limit could prove a zero for only 1 to 2% of the rows.
- **Giving pinned RAM back from another thread.** The driver waits for the card, the card waited for experts, and the experts waited for the driver. Now it happens only while no batch runs.
- **Batches of 6,144 tokens** (Nano). They read 3% faster, but the larger buffer takes places from the experts, and the whole session took as long as with 4,096.
- **Less chat memory on the card** to have more room for experts (Nano). No gain in a chat of 292,000 tokens.
- **A sample at equal distances** for the key search. Tables have a period, and the sample saw the same column each time. It is random now.

## Related work

Most of the parts above are built on known ideas. These are the engines and papers that we know of with something close to a part of this. The code here is our own if nothing else is said.

| Engine | What is close |
|---|---|
| [Strata](https://github.com/Niko1221/Strata) | kernels that wait for a flag, the next experts read into the L3 cache, a short word list for the drafts, a search over the index of Qwen4 with an error limit per block, a rough copy of the output matrix of Nano |
| [PolyStrata](https://github.com/simplexai-labs/PolyStrata) | K/V of Qwen4 in RAM with a block store on the card, a draft head with a 2-bit copy and exact rows |
| [Basalt](https://github.com/jesdga95/basalt) | K/V of Qwen4 in RAM with a block store on the card, a small kernel that waits for the CPU, the recurrent layer of Nano over many tokens, zeros of the experts of Nano that are skipped |
| [QEngine](https://github.com/bpx03/QEngine) | K/V of Qwen4 in RAM with a block store on the card, zeros of the experts of Nano that are skipped |
| [Qwen4-8G-Turbo](https://github.com/appergb/Qwen4-8G-Turbo) | Qwen4 with 1M tokens on 8 GB, a 2-bit copy of the output matrix with the exact rows in RAM, long chats that change places by their page tables |
| [Scream-P100](https://github.com/Megla123/Scream-P100) | the key search of Nano with a sample, attention over the list |
| [ChonkStream](https://github.com/Straull/ChonkStream) | Nano with its experts on the card, in RAM and on the SSD |
| [SmallTide](https://github.com/raspy135/SmallTide) | zeros of the experts of Nano that are skipped |
| [KTransformers](https://github.com/kvcache-ai/ktransformers) | hot experts on the card, cold ones on the CPU |

| Paper | What is close |
|---|---|
| [Ostinato](https://arxiv.org/abs/2611.11533) | one graph for the whole model, card and CPU wait for each other in pinned RAM |
| [BigRabbit](https://arxiv.org/abs/2612.22935) | card memory that moves between the state of the requests and the expert cache |
| [MoE-Infinity](https://arxiv.org/abs/2401.14361), [ProMoE](https://arxiv.org/abs/2410.22134) | an expert cache that loads the next experts early |
| [PowerInfer](https://arxiv.org/abs/2312.12456) | the neurons of a model are split between card and CPU |
| [AVSG](https://arxiv.org/abs/2609.37538) | the K/V of a sparse attention in host memory, with a buffer for reuse on the device |
| [FR-Spec](https://arxiv.org/abs/2502.14856) | a draft head with only the most frequent words |
| [L2S](https://arxiv.org/abs/1810.12406), SVD-softmax | a cheap first look that picks the words for the exact output matrix |
| [RaBitQ](https://arxiv.org/abs/2405.12497) | rough copies of vectors with a known error |
| [Block verification](https://arxiv.org/abs/2403.10444) | the check of several drafts at once |

From llama.cpp: [#35243](https://github.com/ggml-org/llama.cpp/pull/35243) and [#35307](https://github.com/ggml-org/llama.cpp/pull/35307) by JohannesGaessler (IQ2_XS and IQ2_S as 8-bit blocks), [issue #35562](https://github.com/ggml-org/llama.cpp/issues/35562) by xploit9 and [#35767](https://github.com/ggml-org/llama.cpp/pull/35767) by Lin-Fusion (FP16 sums lose small values in long chats). The pull requests whose code is in here are in the [README](../../README.md#credits).

We did not find these three things in papers or in other engines, up to December 2026. We may have missed something:

- A kernel that reads the K/V for the attention from RAM while the search for them still runs.
- A search over the keys of an attention index that first reads a 4-bit copy with an error value per key, and then the full keys of only those that can still win. (Strata has near relatives for the same index: an error limit per block, where all full keys are read, and a coarse copy of groups of 16 blocks. The error value is known from RaBitQ.)
- An output matrix in which the exact rows of the frequent words set the limit, and a rotated rough copy of the others makes the chance of a miss known. (A rough copy on the card with the exact rows in RAM is known from Qwen4-8G-Turbo, similar screens from PolyStrata and Strata.)
