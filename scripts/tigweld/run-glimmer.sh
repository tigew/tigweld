#!/usr/bin/env bash
# Muse Glimmer 1.5 30B with 1M tokens of context on an RTX 2070 (8 GB), a Ryzen 9 3900X, 32 GB of RAM and an NVMe SSD
# The sizes in MiB fit this card and these files only. What each switch does: docs/tigweld/switches.md
#
#   MODELS=<folder with the gguf files> [BIN=<folder of llama-server>] ./run-glimmer.sh [more arguments for llama-server]
#   CTX=400128 for a shorter context, it needs 4 GB less RAM. With little free card memory the script takes it by itself
#   CPU_MIB=<MiB of the feed-forward weights that have no fixed place on the card>
#   CHATS=<folder> keeps chats on the SSD, IMAGES=0 without the image encoder
#   PLAN=<file> for the plans of the split (glimmer-plan.txt in MODELS if it is not set). The first start with new sizes searches one (10 seconds) and adds it to this file
#
# side files, see scripts/tigweld/README.md. They are in the folder files next to this script (FILES=<other folder>). Without one of them the switches that need it stay off:
#   glimmer-words.i32   word list for the drafts and for the split output matrix
#   glimmer-dirs.f32    directions for the split output matrix. These two only work together
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODELS="${MODELS:?folder with the gguf files}"
BIN="${BIN:-$HERE/../../build/bin}"
FILES="${FILES:-$HERE/files}"
MODEL="${MODEL:-$MODELS/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf}"
DRAFT="${DRAFT:-$MODELS/DFlash2-Muse-Glimmer-1.5-30B-LowVRAM-L3.gguf}"
MMPROJ="${MMPROJ:-$MODELS/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf}"
export LD_LIBRARY_PATH="$BIN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# MiB of the feed-forward weights that have no fixed place on the card
CTX="${CTX:-1048576}"
case "$CTX" in
  400128)  mib=3019 ;;
  1048576) mib=5307 ;;
  *) echo "CTX has to be 400128 or 1048576" >&2; exit 1 ;;
esac
cpu='blk\.\d+\.ffn_(up|gate|down)\.weight=CPU' args=()

if [ -e "$FILES/glimmer-words.i32" ]; then
  export TIGWELD_DRAFT_VOCAB="$FILES/glimmer-words.i32" TIGWELD_DRAFT_VOCAB_N=12288 TIGWELD_DRAFT_VOCAB_SEEN=4096
fi
if [ -e "$FILES/glimmer-words.i32" ] && [ -e "$FILES/glimmer-dirs.f32" ]; then
  # the output matrix stays in RAM, the card has a rough copy
  export TIGWELD_SPLIT_HEAD="$FILES/glimmer-dirs.f32" TIGWELD_SPLIT_HEAD_CUT=10 TIGWELD_SPLIT_HEAD_MARGIN=3
  cpu="$cpu,^output\\.weight\$=CPU"
else
  mib=$((mib + 420))
fi

# with these sizes the server takes 7140 MiB of the card. If the desktop leaves less, more weights stay in RAM
free="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1)" || free=
if [ -n "$free" ] && [ "$free" -lt 7140 ]; then
  less=$(((7140 - free + 63)/64*64))
  echo "only $free MiB of the card are free, $less MiB more of the weights stay in RAM"
  mib=$((mib + less))
fi
# 1M tokens fit if at most 5574 MiB of these weights have no fixed place: not without the side files, and not with less than 6884 MiB of free card memory
if [ "$CTX" = 1048576 ] && [ -z "${CPU_MIB:-}" ] && [ "$mib" -gt 5574 ]; then
  echo "1M tokens do not fit, the context is 400128 tokens"
  CTX=400128 mib=$((mib - 5307 + 3019))
fi

# the feed-forward weights are split between the card and the CPU: some stay in RAM, some go over PCIe in each step, some use free chat memory, and 168 MiB are in memory that the desktop can take back at any time
export TIGWELD_FFN_CPU_MIB="${CPU_MIB:-$mib}" TIGWELD_FFN_LEND=1 TIGWELD_FFN_RING=1 TIGWELD_FFN_POOL=1 TIGWELD_FFN_AHEAD=8 TIGWELD_FFN_TAIL_MIB=117 TIGWELD_FFN_INP_LAYERS=5 TIGWELD_FFN_LOAN_MIB=168
# who does what comes from a simulated step with these numbers of this PC: how often a step has 3 to 8 tokens, and the times of the attention
export TIGWELD_FFN_ROWS=3:3,4:50,5:26,6:6,7:4,8:11 TIGWELD_FFN_TIMES=200000,1.32,8000000 TIGWELD_FFN_CPU_SPEED=100 TIGWELD_FFN_PLAN="${PLAN:-$MODELS/glimmer-plan.txt}"
# the CPU has a part of the draft model too, after its part of the large model
export TIGWELD_DRAFT_FFN_CPU=2560 TIGWELD_SPEC_SHARE_TP=1

# drafts of up to 7 tokens, as long as the next one is worth its time. The numbers are ms per step with 1 to 8 tokens on this PC
export TIGWELD_BLOCK_VERIFY=1 TIGWELD_SPEC_TRIM=1 TIGWELD_SPEC_LAZY_CLONE=1
export TIGWELD_SPEC_ADAPTIVE=1 TIGWELD_SPEC_ADAPTIVE_CURVE=46.0,46.3,46.6,46.8,47.8,50.6,54.0,58.0 TIGWELD_SPEC_ADAPTIVE_MARGIN=1.2

# kernels
export TIGWELD_TILES=2 TIGWELD_FFN_ENDS=1 TIGWELD_ATTN_FUSE=1 TIGWELD_MMVQ_WIDE=1 TIGWELD_MMVQ_FEW=1 TIGWELD_MMVF_FEW=1 TIGWELD_CPU_FEW=1 TIGWELD_FEW_COLS=8 TIGWELD_Q8_SHARE=1
export TIGWELD_FATTN_GQA=1 TIGWELD_FATTN_Q4=2 TIGWELD_FATTN_LONG=4096 TIGWELD_FATTN_WINDOW=97 TIGWELD_MASK_LENS=1 TIGWELD_KV_PAD=4096 TIGWELD_KV_SWA=q8_0

# launches, copies, memory and sampling. GGML_CUDA_DISABLE_GRAPHS is a switch of llama.cpp
export TIGWELD_LATE_SYNC=2 TIGWELD_LATE_FILL=1 TIGWELD_ROUTER_HOST=1 TIGWELD_KERNEL_COPY=262144 TIGWELD_COPY_MERGE=1 TIGWELD_GRAPH_ARENAS=16
export TIGWELD_CUDA_STACK=512 TIGWELD_SMALL_POOL=1 TIGWELD_THP=madvise TIGWELD_TOKEN_CACHE=1
export TIGWELD_FAST_TOP_K=1 TIGWELD_DEVICE_TOP_K=64 GGML_CUDA_DISABLE_GRAPHS=1

# a new chat takes the common start of a saved one, a chat that its client has just shortened is not saved again
export TIGWELD_CKPT_SYSTEM=4096 TIGWELD_SKIP_COMPACTED=1 TIGWELD_KEEP_SPLITS=1
if [ -n "${CHATS:-}" ]; then
  mkdir -p -m 700 "$CHATS"
  args+=(--cache-disk "$CHATS" --cache-disk-max-size "${CACHE_DISK_MB:-20480}")
fi
# a request with max_tokens from 1 to 8192, without tools and without the cache key of a chat is background work: it gives way to a chat, then it goes on. BACKGROUND=0: off
export TIGWELD_BACKGROUND="${BACKGROUND:-1-8192}"

# images: the weights of the encoder stay on the SSD, it borrows card memory from the feed-forward weights while it reads an image
# a client sends all images of a chat again with each request, known ones are not unpacked again
if [ "${IMAGES:-1}" = 1 ] && [ -e "$MMPROJ" ]; then
  export TIGWELD_MMPROJ_HOST=2 TIGWELD_DEFER_IMAGES=1
  args+=(--mmproj "$MMPROJ")
fi

exec "$BIN/llama-server" -m "$MODEL" "${args[@]}" \
  --fit off -ngl 99 -c "$CTX" -np 1 -fa on -t 12 -ub 512 -b 512 -ctk q4_0 -ctv q4_0 -ot "$cpu" \
  --spec-draft-model "$DRAFT" --spec-draft-ngl 99 --spec-type draft-dflash2 --spec-draft-n-max 7 \
  --spec-draft-sampling probabilistic --spec-draft-n-ubatch 128 -ctkd q8_0 -ctvd q8_0 -otd '^selector_(predecessor|successor)\.weight$=CUDA0_Mapped,blk\.\d+\.ffn_(gate|up|down)\.weight=CPU' \
  --temp 1.0 --top-p 0.95 --top-k 64 --min-p 0 -cram "${CACHE_RAM_MB:-4096}" --host "${HOST:-127.0.0.1}" --port "${PORT:-8080}" "$@"
