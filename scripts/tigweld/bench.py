#!/usr/bin/env python3
"""Measures how fast a running llama-server reads and writes.

The prompts are source files of this repository, cut to a number of tokens, and a question. The prompt cache is off for each request, so all tokens are read.
The server has to be idle, and its context needs room for the longest prompt and the answer, about 1000 tokens more than the largest size.

  scripts/tigweld/bench.py --sizes 4096,32768,131072 --runs 3

With --grow it is one chat that grows from size to size, so a size only reads the text that is new. At each size the model answers all the questions, one after the other, and each answer is left out of the chat again.

  scripts/tigweld/bench.py --grow --sizes 32768,131072,262144,524288,1040000
"""
from __future__ import annotations

import argparse
import json
import re
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
FILES = ["src/llama-model.cpp", "src/llama-context.cpp", "src/llama-vocab.cpp", "src/llama-graph.cpp", "src/llama-sampler.cpp"]
QUESTIONS = [
    "Explain step by step what this code does and how its main parts work together.",
    "Write a complete C++ program that reads a text file and prints its ten most used words. Comment each part of it.",
    "Which three parts of this code would you change first, and why? Show the new code for each of them.",
]


def post(url: str, path: str, body: dict[str, Any]) -> dict[str, Any]:
    request = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=3600) as reply:
        return json.load(reply)


def long_text() -> str:
    """The source files of the repository, enough for more than a million tokens. Words that a chat template could use are changed."""
    paths = [ROOT / name for name in FILES]
    for folder in ("src", "common", "ggml/src", "tools"):
        paths += sorted(p for p in (ROOT / folder).rglob("*") if p.suffix in (".c", ".cpp", ".h", ".cu", ".cuh") and p.stat().st_size < 400000)
    text = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in dict.fromkeys(paths))
    text = text.replace("<|", "< |").replace("|>", "| >").replace("<__", "< __")
    return re.sub(r"<(/?[a-z_]+)>", r"(\1)", re.sub(r"\[(/?[A-Z_]{3,})\]", r"(\1)", text))


def grow(args: argparse.Namespace, sizes: list[int]) -> None:
    tokens = post(args.url, "/tokenize", {"content": long_text()[:6 * sizes[-1]]})["tokens"]
    if sizes != sorted(set(sizes)) or sizes[-1] > len(tokens):
        raise SystemExit(f"--sizes has to go up, and the text has only {len(tokens)} tokens")
    chat: list[dict[str, str]] = []
    results: list[dict[str, Any]] = []
    done = kept = 0
    print("| tokens in the chat | new tokens | reads them, tok/s | writes, tok/s | ms per step |")
    print("|---|---|---|---|---|")
    for size in sizes:
        code = post(args.url, "/detokenize", {"tokens": tokens[done:size]})["content"]
        chat += [{"role": "user", "content": f"Here is source code.\n\n{code}"}, {"role": "assistant", "content": "OK"}]
        timings = []
        for run, question in enumerate(QUESTIONS):
            body = {"messages": [*chat, {"role": "user", "content": question}], "max_tokens": args.tokens, "seed": run + 1, "cache_prompt": True}
            timings.append(post(args.url, "/v1/chat/completions", body)["timings"])
        first = timings[0]
        total = first["cache_n"] + first["prompt_n"]
        writes = ", ".join(f"{t['predicted_per_second']:.1f}" for t in timings)
        steps = ", ".join(f"{t['predicted_ms'] / max(1, t['predicted_n'] - 1 - t.get('draft_n_accepted', 0)):.1f}" for t in timings)
        print(f"| {total} | {first['prompt_n']} | {first['prompt_per_second']:.0f} | {writes} | {steps} |", flush=True)
        results.append({"size": size, "timings": timings})
        if args.json:
            args.json.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
        # the server has to keep the chat, else a size reads all of it again
        if first["cache_n"] < kept - 9000 or any(t["prompt_n"] > 9000 for t in timings[1:]):
            raise SystemExit(f"the server did not keep the chat: {[(t['cache_n'], t['prompt_n']) for t in timings]}")
        done, kept = size, total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--sizes", default="4096,32768,131072", help="tokens of the text in the prompt")
    parser.add_argument("--runs", default="3", help="runs per size, the three questions take turns: one number, or one for each size")
    parser.add_argument("--tokens", type=int, default=512, help="tokens of each answer")
    parser.add_argument("--json", type=Path, help="also write all timings to this file")
    parser.add_argument("--grow", action="store_true", help="one chat that grows from size to size, --runs is not used")
    args = parser.parse_args()
    if args.grow:
        grow(args, [int(s) for s in args.sizes.split(",")])
        return

    text = "\n".join((ROOT / name).read_text(encoding="utf-8") for name in FILES)
    tokens = post(args.url, "/tokenize", {"content": text})["tokens"]
    results = []
    print("| tokens read | reads, tok/s | writes, tok/s | ms per step |")
    print("|---|---|---|---|")
    sizes = [int(s) for s in args.sizes.split(",")]
    runs = [int(r) for r in args.runs.split(",")]
    if len(runs) == 1:
        runs *= len(sizes)
    if len(runs) != len(sizes) or max(sizes) > len(tokens):
        raise SystemExit(f"--runs needs one number or one for each size, and the text has only {len(tokens)} tokens")
    for size, n_runs in zip(sizes, runs, strict=True):
        code = post(args.url, "/detokenize", {"tokens": tokens[:size]})["content"]
        timings = []
        for run in range(n_runs):
            content = f"Run {run + 1} with {size} tokens.\n\n{code}\n\n{QUESTIONS[run % len(QUESTIONS)]}"
            body = {"messages": [{"role": "user", "content": content}], "max_tokens": args.tokens, "seed": run + 1, "cache_prompt": False}
            timings.append(post(args.url, "/v1/chat/completions", body)["timings"])
        results.append({"size": size, "timings": timings})
        reads = ", ".join(f"{t['prompt_per_second']:.0f}" for t in timings)
        writes = ", ".join(f"{t['predicted_per_second']:.1f}" for t in timings)
        # the first token comes with the prompt, after it a step writes one token and the drafts that were right
        steps = [t["predicted_ms"] / max(1, t["predicted_n"] - 1 - t.get("draft_n_accepted", 0)) for t in timings]
        print(f"| {timings[0]['prompt_n']} | {reads} | {writes} | {', '.join(f'{s:.1f}' for s in steps)} |", flush=True)
    if args.json:
        args.json.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
