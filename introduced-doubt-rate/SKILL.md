---
name: introduced-doubt-rate
description: Measure which quantized files of a language model are damaged, before anyone runs long agent evals. Use when someone wants to pick a quantization (GGUF or other) for their hardware, compare quantizations of one model, check whether a quantized model is broken, or calculate the introduced doubt rate (IDR).
---

# Introduced doubt rate

The introduced doubt rate (IDR) finds quantized files that are badly damaged. It looks only at the tokens where the original model gave its top choice at least 99%. IDR is the share of those tokens that lost more than half of their lead over another token:

```text
S   = positions where p(top) >= 0.99
IDR = share of S where log(q(top) / q(r)) < 1/2 * log(p(top) / p(r)) for some other token r
```

`p` is the original's probability, `q` is the quantized model's, and `top` is the original's top token. The result is the mean over five kinds of text: tool calls, code changes, JSON and SQL, logic, and search in a text.

IDR exposes damaged files. It does not certify a file as good, and it does not replace agent evals.

## You need

- `llama-server` from a recent llama.cpp, and `uv`.
- One **reference** file and one or more **candidate** files of the same model.

[`scripts/idr.py`](scripts/idr.py) feeds 20 fixed texts to a running server and saves the most likely next tokens at each of about 8,000 positions. It never generates text. Run it from this skill's directory.

## 1. Choose the files

1. Find out what fits: graphics memory, RAM, and how much context the person needs. Leave room for the context beside the weights.
2. List the files of the model that fit. Take several makers, not only several sizes. Record the exact repository and revision of each.
3. Choose the reference. The unquantized model is best, an 8-bit file is nearly as good, and a good 4-bit file is acceptable. It may run slowly, partly or fully on the CPU.
4. A fine-tuned or "uncensored" model needs a reference of that same fine-tune, not of the base model.

Tell the person the download size before you download.

## 2. Capture the reference

Check first that no other program needs the GPU or the memory. Do not stop another job or share a GPU with it.

Start the server with one slot, then capture:

```sh
llama-server -m reference.gguf -c 4096 -np 1 -ngl 99 --ctx-checkpoints 0 --swa-full --port 8080
uv run scripts/idr.py capture --server http://127.0.0.1:8080 --out reference.json.gz
```

Lower `-ngl` if the file does not fit on the GPU. `--ctx-checkpoints 0` stops backups of the server's state that this job does not need. `--swa-full` matters for models with a sliding attention window, such as Muse Glimmer: without it the server reads the whole text again for every token. Do not turn on speculative decoding. On a slow machine, `--per-kind 2` reads 10 texts instead of 20.

The reference capture keeps 5,000 tokens at each sure position and takes about 100 to 200 MB. Do not shorten that list. In damaged files the token that closes the lead often stood far down the original's list. With only 100 tokens, one damaged file read 6.0% instead of 11.4%.

## 3. Capture each candidate

Stop the server, start it with the candidate, and capture with `--like`:

```sh
uv run scripts/idr.py capture --server http://127.0.0.1:8080 --like reference.json.gz --out candidate.json.gz
```

Use the same llama.cpp build for all files. The script stops if a candidate splits the text into other tokens than the reference: then it is not the same model.

## 4. Compare

```sh
uv run scripts/idr.py compare reference.json.gz candidate-1.json.gz candidate-2.json.gz
```

Read the doubt rate like this. A file counts as damaged here when its published agent scores fell far below the others:

| Model | Healthy files | Damaged files |
| --- | ---: | ---: |
| Qwen4-35B-A3B, 22 files | 0.1 to 1.9% | 3.5 to 22% |
| Muse Glimmer 1.5 30B, 14 files | 0.03 to 1.4% | 2.7 to 29% |

- Leave out a file that stands far above the others or lies above about 2.5%. That line separated the files of both models, but look at the gap between the files first.
- Two files whose rates are less than 1.5 times apart are a tie.
- If every candidate is high, suspect the setup before the files: wrong reference, another fine-tune, or a broken chat template.
- A large difference in one kind of text is worth a mention.

## 5. Recommend

From the files that are left, choose with published agent scores if they exist. Otherwise use size and average EAR, where higher is better. Give the person:

- a table with the file, its maker, its size, the doubt rate and the average EAR
- the files you left out and why
- one recommendation for their hardware
- the reference, the number of texts and the llama.cpp build

The average EAR here counts only the 100 most likely tokens, so it is slightly low. Compare it only within one table.

## Other engines

For a model that llama.cpp cannot run, write the same capture file with another engine. At each position in `scored`, for the token ids in `ids`, it needs the log probabilities of the most likely next tokens: 5,000 for the reference where it is sure, and 100 for a candidate. `pack` in the script writes them in the file's format. Use probabilities from before temperature, top-p and penalties.

A hosted API that returns only 20 tokens per position still puts badly damaged files above healthy ones, but their doubt rates read much too low. Do not use the table or the 2.5% line for it.

## Sources

The texts in [`assets/tests.json`](assets/tests.json) come from QuantMark's test generator ([Apache-2.0](assets/LICENSE-APACHE-2.0.txt), seed 101, the first four of each kind, with the tool schemas removed). EAR comes from [Statistically-Lossless Quantization of Large Language Models](https://arxiv.org/abs/2605.02404).
