# NemoChonk-Nano 95B A7B

Also called Mistral 5 Nano, on these pages just Nano. A mixture of experts with 40 blocks. 28 of them have 512 experts each, and a token uses 10 of the 512. 32 blocks are recurrent, 8 have an attention that reads 2,048 picked positions, and a small draft layer guesses the next tokens. Its file does not fit in the RAM of the PC.

| | |
|---|---|
| model file | `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf`, 34.1 GB, 29.9 GB of it are the 14,336 experts |
| draft layer | a [side file](../../scripts/tigweld/README.md#side-files) of 1.1 GB that we made, with its experts in IQ2_S |
| context | 1,048,576 tokens, K/V in Q8_0 |
| memory | 6.6 to 6.9 GiB on the card, up to 21.5 GiB of RAM for experts, the rest is read from the SSD. The part of a chat above 399,000 tokens is in RAM, at 1M tokens that is 3.7 GiB, and the store of experts is smaller by as much |
| start script | [run-nano.sh](../../scripts/tigweld/run-nano.sh) |

All numbers are from an uncensored copy of this file. Its experts are the same, byte for byte, and the whole file is 0.2 GB larger.

## Speed

December 29, 2026, RAM at 3600, context 1,048,576, the start script with its [side files](../../scripts/tigweld/README.md#side-files). The directions and the use counts of the experts are not in this repository. [bench.py](../../scripts/tigweld/bench.py) sends source files of this repository and a question or a small task, and the model writes 512 tokens. Nothing comes from a cache. Every single run, the first one with 4,137 tokens is the first request after the start:

| tokens in the prompt | reads, tok/s | writes, tok/s | ms per step |
|---|---|---|---|
| 4,137 | 945, 1,869, 1,867 | 81.8, 96.0, 93.5 | 18.4, 17.7, 16.6 |
| 32,808 | 2,119, 2,138, 2,129 | 90.5, 96.2, 93.4 | 17.0, 17.0, 17.3 |
| 131,113 | 2,094, 2,022, 2,020 | 85.6, 94.1, 91.5 | 18.4, 19.1, 19.3 |

A step makes up to 2 drafts, checks them in one pass of the model and writes 1 to 3 tokens. How many depends on the text, so the ms per step are the better measure of the engine.

llama.cpp f81a5a7, the base of this fork, on the same PC on December 27 and 29, with `-t 12 -c 40000 -ctk q8_0 -ctv q8_0`. The shorter context leaves it more of the card for experts. The experts do not fit in the RAM. llama.cpp maps the file, so the system reads the missing ones from the SSD whenever they are needed, in a step as well. The drafts come from the draft layer of our start script (`--spec-type draft-mtp --spec-draft-n-max 2`):

| other options | tokens in the prompt | reads, tok/s | writes, tok/s | ms per step |
|---|---|---|---|---|
| `--moe-cache-fit --moe-cache-cpu-share 0.95` | 4,137 | 118 | 19.5 | 51.4 |
| | 32,808 | 250 | 18.8 | 53.3 |
| the same and `-ub 2048 -b 2048` | 32,808 | 199 | 16.5 | 60.6 |
| the same as the first one and drafts | 32,808 | 106 | 13.7 | 142.0 |
| `-cmoe -ub 4096 -b 4096`, and it reads the file past the page cache (`LLAMA_MOE_CACHE_DIRECT_IO=1`) | 32,808 | 173 | 14.6 | 68.5 |
| `--moe-cache-fit` (December 27) | 4,137 | 68, 144 | 15.8, 11.1 | 63.2, 90.0 |
| | 32,809 | 184 | 12.8 | 78.4 |
| `--moe-cache-fit` and drafts (December 27) | 4,137 | 71, 81 | 9.8, 5.2 | 173.3, 416.4 |
| | 32,809 | 78 | 10.3 | 198.1 |

So the first one is the best for writing and for reading. The runs of December 29 wrote 256 tokens, only 128 with `-ub 2048` and 64 with `-ub 4096`. With the share and `-ub 4096 -b 4096` it read the first 8,192 tokens at 132 tok/s, so we stopped that run.

One chat that grows from 4K to 1M tokens, December 30, 2026, with the same start script and `bench.py --grow`. Each row adds source code of this repository and then asks three questions, one after the other, with 512 tokens per answer. The answers are left out of the chat again. The reading speed is for the new tokens of the row only, and the first row is the first request after the start. One run:

| tokens in the chat | new tokens | reads them, tok/s | writes, tok/s | ms per step |
|---|---|---|---|---|
| 4,136 | 4,136 | 1,076 | 83.0, 93.4, 93.1 | 21.3, 19.1, 16.1 |
| 32,817 | 28,699 | 2,032 | 90.7, 95.1, 94.9 | 17.3, 17.8, 17.9 |
| 65,594 | 32,795 | 1,925 | 91.8, 97.9, 94.7 | 16.7, 17.8, 16.8 |
| 92,227 | 26,651 | 2,027 | 90.3, 99.3, 98.5 | 16.4, 19.2, 16.8 |
| 131,148 | 38,939 | 1,938 | 88.4, 95.2, 101.2 | 16.7, 17.0, 17.8 |
| 163,925 | 32,795 | 1,895 | 86.8, 90.6, 90.4 | 17.8, 19.6, 19.4 |
| 217,182 | 53,275 | 1,856 | 85.4, 94.5, 82.3 | 17.5, 19.9, 19.8 |
| 262,247 | 45,083 | 1,627 | 80.0, 83.3, 86.4 | 18.3, 18.3, 18.1 |
| 524,400 | 262,171 | 1,386 | 68.6, 74.7, 79.0 | 22.6, 22.9, 21.2 |
| 1,040,121 | 515,739 | 1,052 | 54.0, 61.4, 58.4 | 28.0, 35.1, 27.7 |

An earlier chat that grows to a million tokens, December 28, 2026. Each row adds public source text with 8 hidden facts, then asks for up to 12 of the facts hidden so far (a random choice), and then plays an agent with ten turns. One run:

| tokens in the chat | reads the new part | writes, answers | writes, agent | facts right |
|---|---|---|---|---|
| 349K | 1,748 tok/s | 92 tok/s | 82 tok/s | 8 of 8 |
| 519K | 1,407 tok/s | 88 tok/s | 81 tok/s | 12 of 12 |
| 700K | 1,152 tok/s | 75 tok/s | 64 tok/s | 12 of 12 |
| 862K | 967 tok/s | 78 tok/s | 62 tok/s | 12 of 12 |
| 1,020K | 923 tok/s | 63 tok/s | 56 tok/s | 12 of 12 |

All 56 questions were answered right (they were about 29 of the 40 hidden facts), and none of the 50 turns was a copy of an older one. At the end the chat had 1,026,155 tokens. Reading the five parts of text took 13.2 minutes, and the saved chat has 6.7 GB.

On December 29 the build of the speed table above went on with this chat, to 1,041,102 tokens. It read 9,345 new tokens at 665 tok/s, wrote 56 to 74 tok/s, and all 16 questions were answered right. In between it put the chat away for two short questions of other chats, one of them with a picture: saving it took 32 seconds, loading it again 15 (on a SATA SSD).

Other texts, with a build of December 27 (7766b5688). One run each, the long table two and with 20.0 GiB of RAM for experts:

| prompt | tokens | reads | writes |
|---|---|---|---|
| a question about 72,000 characters of documentation, first prompt after a start | 20,381 | 1,200 tok/s | 80.9 tok/s |
| long table with ten questions | 36,100 | 1,518 and 1,603 tok/s | 99.7 and 98.9 tok/s |
| long text, then turns in the same chat, two of them with a picture | 292,414 | 1,361 tok/s | 48.5 to 69.1 tok/s |
| a question in a new chat, right after the long one | 152 | 109 tok/s | 46.2 tok/s |
| short questions: facts, code, math, while another program held 160 MiB of the card | 25 to 57 | | 69.0, 84.2, 88.1 tok/s |

Writing by the length of the chat, mean over about 200 answers to an agent, with two older builds of December 27:

| tokens in the chat | under 50K | 50K to 100K | 100K to 200K | 200K to 300K | 300K to 400K |
|---|---|---|---|---|---|
| writes, tok/s | 81 | 78 | 72 | 66 | 65 |

## How it got there

Writing in tok/s at 32K context and temperature 0, one run each, from three sessions. Nearly the same settings gave up to a quarter less in another session, so the step from one row to the next is not the gain of that change alone:

| what was new | short | facts | code | math | after 3,094 tokens |
|---|---|---|---|---|---|
| experts on card, in RAM and on the SSD, no drafts | 40.2 | 51.6 | 51.5 | 52.3 | 55.2 |
| min-p on the card, experts change places between card and RAM | 45.2 | 58.5 | 58.2 | 61.8 | 59.5 |
| up to 2 drafts | 50.3 | 70.0 | 74.4 | 82.5 | 61.1 |
| unused memory lent to experts | 54.2 | 68.4 | 82.1 | 84.2 | 68.9 |
| K/V in 8 bits | 53.2 | 68.6 | 85.6 | 84.7 | 72.3 |
| the same as the row above, measured again in the next test | 54.5 | 74.6 | 75.0 | 80.5 | 68.2 |
| use counts with two half-lives | 51.9 | 75.3 | 80.2 | 85.6 | 77.3 |

Reading at 409,600 context. Before: batches of 1,024 tokens. After: batches of 4,096 tokens and other changes of December 27. Only the first and the last row have the new search kernels:

| tokens | before | after |
|---|---|---|
| 36,100 | 986 tok/s | 1,518 and 1,603 tok/s |
| 61,729 | 791 tok/s | 1,267 tok/s |
| 99,895 | 1,048 tok/s | 1,546 tok/s |
| 285,968 | 902 tok/s | 1,399 and 1,445 tok/s |

The changes of December 28 and 29, measured on December 29: a recorded session of a coding agent, played again with the same words. 38 requests in several chats, 180,871 tokens read and 17,610 written. One run each. Equal runs differ by up to 3%, and by about 5% when other programs work too:

| version | reads, tok/s | writes, tok/s | ms per step | whole session |
|---|---|---|---|---|
| December 27 (the settings of 7766b5688) | 1,373 | 83.6 | 19.7 | 342 s |
| December 29 | **1,748** | **96.1** | **17.1** | **287 s** |

What is behind it, more in [How it works](how-it-works.md):

- **Experts in three places.** While the model writes in a chat of 292,000 tokens, 45 to 49% of the expert uses are on the card, nearly all others in RAM, and 0.6 to 2.5% come late from the SSD.
- **The CPU starts early.** The router of this model reads its input from before the mixer of the block, so the CPU computes its experts while the card still runs the attention or the recurrent layer.
- **Zeros are skipped.** 84% of the hidden units of an expert are exactly zero for a given token.
- **Prompts in two passes.** The card computes the experts that it has, while others arrive in a scratch area. A second pass adds them. The CPU takes the rest: about half of the experts, but only 6 to 8% of the uses, because each of them is needed by only a few tokens of the batch.
- **Lists in place of masks** for the attention: 21.4 -> 3.7 ms for search and attention of one block with 256 tokens and 131,072 keys (a test of the kernels alone, with made-up data).
- **Batches of 4,096 tokens** in a compute buffer of 608 MiB.
- **Weights of the dense layers are unpacked once per batch**, not once per tile of the product. The four matrices of a recurrent layer with 4,096 tokens: 16.0 -> 7.6 ms (a test of the kernels alone).
- **A prompt does not push out what the model needs to write.** On the card a whole batch of a prompt counts like 16 written tokens, so most experts of the last answer stay there. The places that the prompt borrowed are filled again step by step. These two rules save 4% of the time to write the answers of an agent. In RAM the last large batch of a prompt spares the experts that the answer will probably need.
- **A chat in two places.** Up to 399,000 tokens all K/V is on the card. Above that the oldest rows stay there and the newer ones go to RAM, at the same addresses, so no kernel had to change.
- **The output matrix is split**: 161.7 MiB on the card in place of 408.0.

## Images

The image encoder (1.8 GB) stays on the SSD. Its layers go to the card one by one while an image is encoded, and its compute buffer uses the scratch area of the experts.

| image | tokens | CPU, 12 threads | card, only the encoder runs |
|---|---|---|---|
| 640 x 480 | 431 | 13.1 s | 1.4 s |
| 1280 x 720 | 1,221 | 47.2 s | 1.8 to 1.9 s |
| 1540 x 1540 | 2,161 | 121 s in full precision | 3.9 s |

In the running server (December 27, 2026) 640 x 480 took 0.4 to 0.6 s, 1280 x 720 1.8 to 1.9 s and 1920 x 1080 2.9 to 3.0 s. The first three images after the start took 3.4 to 3.9 s each. In this test all 26 answers were right: 22 about numbers, colors and small text in images, two about chats with an image in them, and two others. The lowest free memory of the card was 245 MiB meanwhile.

## Limits

- When another program needs RAM, the store of experts gets smaller and the model slower. In a test with an earlier build a program took 3 GiB in 5 seconds: all requests were answered, and 1,445 MiB was the least that stayed free.
- In mixed use (chats, titles, pictures) the SSD counts more than in one long chat. With a build of December 27 about 5% of the experts that the CPU computed while it wrote were not in RAM yet, and 13% while it read.
- When another program takes the last memory of the card, the server can end with "out of memory".
- At temperature 0 the same prompt does not always give the same words, not even a short one. An expert can be on the card in one run and on the CPU in the next one, and the two round differently.
- In our small checks all hidden codes in texts of 118K to 314K tokens were found, and 9 of 10 values of a long table were right. Beyond that there are only the growing chat above and an earlier one up to 590,000 tokens (24 of 24 answers right). There was no large benchmark of the quality.
- Others saw this model repeat its own turns in chats of 227,000 to 570,000 tokens, also with the original weights and other engines. Our growing chat did not show it, but it has little of the long thinking that seems to cause it.
