# What comes next

The plan of December 31, 2026. Nothing on this page is a result: the results are in the [README](../../README.md) and on the pages of the models.

## The goal

NemoChonk-Nano as fast as possible on two cards, with the same quality of answers:

| | RTX 2070 (Turing) | RTX 3070 (Ampere) |
|---|---|---|
| Card memory | 8 GB | 8 GB |
| RAM | 32 GB, the model does not fit | enough for the whole model |
| Weights | IQ2_S | IQ3_S |
| Kernels today | written for this card | the ones of the RTX 2070, translated by the driver |

And the server should fit itself to the PC it runs on, so that nobody has to tune it by hand.

## How it is done

Two copies of the model work on it as a team, one on each card, and Claude Code reviews. While no card is under test, both work: together on one card, or each on ideas for its own. While a card is under test its model is off, and the other one runs the tests. One queue holds all tests, and the two cards are never tested at the same time.

A change stays only if

- the gain repeats and is clearly larger than the noise,
- it arrives in the whole server and not only in the test of one kernel,
- nothing else gets slower,
- the answers are the same bits, or differ no more than two equal runs do.

Each card keeps its own winners. A new kernel runs in an emulator on the CPU before it runs on a card. What fails is written down too.

## Where we look

- **Every kernel** that the model uses: experts, dense products, recurrent layers, attention, search in long chats, output, images.
- **Machine code:** size of the hot loops, order of the instructions, registers, memory banks.
- **Kernels for the RTX 30 series** in place of translated ones.
- **Between the kernels:** fewer launches, joined steps, less waiting.
- **Data on its way:** PCIe transfers, experts that are loaded before they are needed.
- **The CPU:** expert code and places of the threads for each processor.
- **Memory:** what lies on the card, in RAM and on the SSD.
- **Drafts:** better guesses, and a cheaper draft layer.
- **New ideas** from papers and from llama.cpp.

## Settings that find themselves

At the start the server should measure the PC and choose: how many experts stay in RAM and how much RAM stays free, also inside a container with a limit; the size of the batches and of the expert cache on the card; the number and places of the threads; the kernels, and how far to read ahead. A value that is set by hand always wins. It is done when it equals or beats the settings that were tuned by hand, on both PCs.

## More than one SSD

Experts that do not fit in the RAM come from the SSD, and the model waits for some of them. The question is if copies on slower SATA drives help, when each read goes to the drive that can finish it first. This is measured and simulated first, and only built if the simulation wins.
