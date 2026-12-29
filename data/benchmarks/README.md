# Benchmark results

Every `.json` file here is a result the applications use when a plan is for exactly the same model, engine, GPUs, context and request sizes. `bring-me-model benchmark <folder> --command` prints the commands that make one.

- **This folder:** the project's own results. They are also behind `benchmarkedShare` in `../presets.json`, which scales every estimate.
- **`community/`:** results from users, added with `bring-me-model benchmarks add FILE --folder DEPLOYMENT` and shared by pull request. Answers that use one say a user provided it. They do not change `benchmarkedShare`; that takes a review.

A result holds the model and its commit, engine and image, GPU names, sizes and speeds. It holds no host name, address or prompt.

# The project's own results

**Setup:** Qwen2.5-7B-Instruct on one NVIDIA L40S, context 32768, SGLang v0.5.16 and vLLM v0.32.0, December 2026. Each was run once.

## Requests spread out: the figures the app uses

4000 prompt and 500 reply tokens. The target is an average of 20 tokens/s or more per request.

| Requests at once | SGLang, tokens/s | vLLM, tokens/s |
|---|---|---|
| 1 | 28.6 | 55.2 |
| 2 | 27.5 | 53.0 |
| 4 | 26.6 | 50.8 |
| 8 | 25.4 | 46.0 |
| 16 | 22.8 | 36.8 |
| 24 | **20.3** | |
| 28 | 19.3 | |
| 32 | 18.2 | 25.3 |
| 40 | | 21.1 |
| 42 | | **20.3** |
| 43 | | 19.7 |
| 48 | | 18.4 |
| 64 | | 14.4 |

No request failed. The slowest first token (99th percentile) was 1.5 seconds. SGLang was not tried at 25 to 27.

- **vLLM:** `benchmark-qwen-qwen2.5-7b-instruct-1x-l40s-vllm-32768-4000-500.json`.
- **SGLang:** `benchmark-qwen-qwen2.5-7b-instruct-1x-l40s-sglang-32768-4000-500.json`. The original file was lost, so this one was rebuilt from the printed output, rounded to 0.1.

## Requests sent all at the same instant

`qwen2.5-7b-l40s-sglang.jsonl` and `qwen2.5-7b-l40s-vllm.jsonl` have one line per load level, for `chat` (4000 + 500 tokens), `rag` (8000 + 1000) and `full` (nearly the whole context). They came from an earlier script and cannot be passed to `--benchmark`. At 20 tokens/s on average, chat reached 32 on SGLang and 53 on vLLM, but first tokens took up to 11 and 19 seconds.

## Checks of other kinds

One NVIDIA L40S, 2026-12-23, each run once, each request with its own text. These check the estimates; the applications do not use them as benchmarks.

**Memory:** tokens the cache holds.

| Model | Engine | Predicted | Engine reported |
|---|---|---|---|
| Qwen2.5-VL-3B (images) | SGLang | 881,145 | 883,616 |
| Qwen3-Embedding-0.6B | SGLang | 363,662 | 363,697 |
| Qwen3.5-4B (two kinds of layer) | SGLang | 495,978 | 500,992 |
| Qwen2.5-7B, 8-bit made by the engine | SGLang | 590,424 | 592,556 |
| Qwen2.5-7B, 8-bit made by the engine | vLLM | 621,977 | 634,288 |
| Mistral-Nemo-FP8 (Mistral's own format) | vLLM | 189,173 | 191,888 |

**Speed:** tokens a second for each request, median. In brackets: the slowest 5%.

| Model | Engine | Requests at once | Speed |
|---|---|---|---|
| Qwen2.5-VL-3B, with images, about 2400 prompt tokens | SGLang | 16 / 48 | 35.7 (34.6) / 29.7 (28.0) |
| Same, all sent at the same instant | SGLang | 70 | 21.5 (18.8); first token up to 9.5 s |
| Qwen3.5-4B, 4000 prompt tokens | SGLang | 21 | 27.6 (24.9) |
| Qwen2.5-7B, 8-bit made by the engine | SGLang | 8 / 24 | 51 / 37 (30.5) |
| Qwen2.5-7B, 8-bit made by the engine | vLLM | 8 / 32 | 66 / 37 (28.7) |
| Mistral-Nemo-FP8 | vLLM | 8 / 15 | 38 (34) / 30 (24.7) |

**Embeddings:** texts of about 500 tokens a second. These set `promptShare` in `../presets.json`.

| Model | SGLang | vLLM |
|---|---|---|
| Qwen3-Embedding-0.6B | 324 | 269 |
| BGE-M3 | 325 | 370 |

**Memory of an embedding model:** BGE-M3 on SGLang beside another model, on 2026-12-24. It held 3.1 GiB when idle and at most 4.0 GiB under load, with texts of 100 to 8000 tokens and up to 64 at once. No request failed. SGLang reads at most 16384 tokens at a time, so more requests do not take more. The app therefore keeps 1.5 GiB of working space for text encoders of this width, instead of 3.9 GiB. Other embedding models, such as Qwen3-Embedding, keep the larger figure until one is measured.

**Speech:** Whisper large v3 turbo on SGLang, recordings of 27 to 29 seconds made from one public clip. No request failed.

| Recordings at once | Wait for the text, median (95th percentile) | Recordings/s |
|---|---|---|
| 1 | 0.14 s (0.16) | 7 |
| 8 | 0.28 s (0.39) | 26 |
| 28, the expected figure | 0.65 s (1.05) | 23 |
| 64 | 1.6 s (2.5) | 27 |
| 120 | 2.9 s (5.4) | 31 |

The expected figure is cautious: more recordings at once work, but each waits longer and little is gained. Without `--chunked-prefill-size=-1` the server stopped when 3 recordings arrived together.

**Two models on one GPU:** Qwen2.5-7B with 71% and BGE-M3 with 28%, both on SGLang.

| | Alone, same settings | Both busy |
|---|---|---|
| Qwen2.5-7B, 4 requests at once | 25.3 tokens/s | 20.5 tokens/s |
| BGE-M3 | not measured at this share | 78 texts/s |
