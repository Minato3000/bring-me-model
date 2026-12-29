# Bring Me Model: project reference

> **Know if a model will run, and how well, before you deploy it.**

This is the full reference: what the project is for, every feature and where it lives, what goes in, what comes out, the defaults, and the limits. For installation, see the [README](../README.md); for the terminal, the [command-line guide](cli.md).

1. [Goal](#1-goal)
2. [Requirements](#2-requirements)
3. [How it is built](#3-how-it-is-built)
4. [Features by application](#4-features-by-application)
5. [Inputs, defaults and presets](#5-inputs-defaults-and-presets)
6. [Responses](#6-responses)
7. [Backend functions](#7-backend-functions)
8. [Connecting an application](#8-connecting-an-application)
9. [Limits](#9-limits)
10. [Planned updates](#10-planned-updates)

---

## 1. Goal

Choosing a model and a GPU is usually trial and error: download tens of GB, start a server, and find out it does not fit or cannot serve enough people. Bring Me Model answers those questions first, then writes the files to run the model.

**Main use:** given a model, a GPU and a need, decide whether it works and produce a reviewed deployment.

| Who | Question it answers |
|---|---|
| Engineer deploying a model | Does it fit, and with what settings? |
| Team lead | Can it serve 12 requests at once? How many users? |
| Planner | What would it do on a GPU we do not own yet? |

**Start from what you know.** Each question has its own command. The web page asks two of them; VS Code asks the first, for loading a model:

| You have | You ask | Web | CLI |
|---|---|---|---|
| GPU and model | What can it do? | Will it run? | `plan` |
| GPU, model and a need | Which settings? | Will it run?, under "Compare settings" | `settings` |
| Model and a need | How many GPUs and servers? | Change, then Server and access | `size` |
| Model | Which GPU is best for it? | Compare GPUs | `compare` |
| Several models | Can they share my GPUs? | — | `together` |

A **need** is either requests at the same moment, or users.

**Principles**

- A person reviews the files. Nothing starts without an explicit yes.
- Every answer shows what to expect and the hardware limit, and says whether the first was measured or estimated.
- The calculation behind a figure is shown on request, not by default.
- When something is unknown, it says so instead of guessing.

## 2. Requirements

**What the project set out to do**

| Requirement | State |
|---|---|
| Generate `compose.yaml` and `.env` for review | Done |
| SGLang, vLLM and llama.cpp baselines that can be updated by hand | Done |
| Fit check, including gated and private models | Done |
| Requests at once, users, and speed, in theory and measured | Done; measured on one model and GPU |
| Search models | Done |
| Tensor and data parallelism, GPU presets | Done; tested on two GPUs |
| CLI, web page and VS Code / Antigravity extension in one repository | Done; version 1.0.0 |
| Text, image, embedding and speech models | Done; each kind run on one L40S |
| Several models on one GPU, each with its own API key | Done; one pair run on one L40S. Amounts chosen with `--memory` or in VS Code are not checked on a GPU yet |
| Planning and scaling for future hardware | Done as estimates; not checked against other hardware |

**What you need to use it**

| To | You need |
|---|---|
| Plan and generate with the CLI | Node.js (tested with 24) and access to huggingface.co |
| Plan on the web page | A browser with access to huggingface.co |
| Run a model | Linux, NVIDIA GPU and driver, Docker with Compose, NVIDIA Container Toolkit |
| Download through the app | The `hf` command |

## 3. How it is built

The calculations exist once. The applications are thin layers over two shared libraries.

```
  CLI                    Web page               VS Code / Antigravity
  apps/cli               apps/web               apps/vscode
   │      │                 │                    │ shows the      │
   │      │                 │                    │ web screens    │
   │      └────────┐        │        ┌───────────┘                │
   │               ▼        ▼        ▼                            │
   │        packages/core: calculates, runs nothing               │
   │                        ▲                                     │
   └──────────────► packages/runner: runs docker and hf ◄─────────┘
                            │
        data/ · model-compose-standards/ · probe/probe.sh
```

- **There is no server and there are no HTTP endpoints.** "Backend" here means the functions in `core` and `runner`, which the applications import and call.
- **`core`** also works in a browser. It contacts only huggingface.co.
- **`runner`** needs Node.js on the machine that has the GPUs, so the web page cannot use it.

## 4. Features by application

✅ available · — not possible or not needed there

| # | Type | Feature | CLI | Web | VS Code |
|---|---|---|:-:|:-:|:-:|
| 1 | Machine | Probe this machine | ✅ | — ¹ | ✅ |
| 2 | Machine | Read a probe report | ✅ | ✅ | ✅ |
| 3 | Machine | GPU presets, without owning the GPU | ✅ | ✅ | ✅ |
| 4 | Machine | Custom GPU, from its memory and bandwidth | ✅ | ✅ | — |
| 5 | Model | Search Hugging Face | ✅ | ✅ | ✅ |
| 7 | Model | Gated and private models | ✅ | ✅ | ✅ |
| 8 | Input | Context length: choices for the model, or your own | ✅ | ✅ | ✅ |
| 9 | Input | Prompt-size builder (chat, RAG, agent) | ✅ | ✅ | — |
| 10 | Input | A typical request filled in, to change | ✅ | ✅ | ✅ |
| 11 | Estimate | Memory fit | ✅ | ✅ | ✅ |
| 12 | Estimate | Requests at once, speed limit, users | ✅ | ✅ | requests, from memory |
| 13 | Estimate | Tensor, data and mixed parallel modes | ✅ | ✅ | ✅ |
| 14 | Estimate | Use a benchmark result | ✅ | ✅ | — |
| 15 | Estimate | Show how each figure was calculated | ✅ | ✅ | — |
| 16 | Scale | Compare several GPUs side by side | ✅ | ✅ | — |
| 17 | Scale | GPUs and servers needed for requests or users. On the page: Change, Server and access | ✅ | ✅ | — |
| 18 | Scale | Best engine and parallel mode for a need | ✅ | ✅ | ✅ |
| 19 | Files | Generate the three deployment files | ✅ | ✅ | ✅ |
| 20 | Files | Advanced engine options ² | ✅ | — | — |
| 20a | Files | Tool-call and reasoning parsers, found for the model or chosen; same answer every time (off by default) ⁴ | ✅ | ✅ | ✅ |
| 21 | Operate | Download the model | ✅ | — | ✅ |
| 22 | Operate | Start, stop, restart, remove | ✅ | — | ✅ |
| 23 | Operate | Status and logs | ✅ | — | ✅ |
| 24 | Operate | Benchmark a running model | ✅ | — | ✅ ³ |
| 25 | Operate | Print a benchmark command for any size, in tokens or letters | ✅ | ✅ | — |
| 26 | Estimate | Use stored results, and read a new one | ✅ | ✅ | — |
| 27 | Estimate | Store a result in `data/benchmarks/community/` | ✅ | saves the file | — |
| 36 | Manage | Load a model in one step: `run`, `--model`, dry run | ✅ | — | ✅ |
| 37 | Manage | One list of deployments by name, in one folder | ✅ | — | ✅ |
| 38 | Manage | Change settings, or switch the model, going back if it fails | ✅ | — | ✅ |
| 39 | Manage | Send a prompt to a running model | ✅ | — | ✅ |
| 40 | Manage | Downloaded models: list and delete | ✅ | — | ✅ |
| 41 | Machine | GPU memory and what uses it; check the machine | ✅ | — | memory only |
| 42 | Manage | Guided mode: step by step, with models suggested as you type (`guided.ts`, `prompts.ts`) | ✅ | — | — |
| 43 | Manage | Tab completion for bash, zsh and fish (`completion.ts`) | ✅ | — | — |
| 44 | Manage | List, read, try, start and stop model servers made without the app (`servers.ts`) | ✅ | — | ✅ |
| 28 | Look | Dark and light | — | ✅ | ✅ |
| 29 | Model | Quantized weights of the model that was named: made by the engine (8-bit), or calculated (4-bit). A ready-made version is never used in its place; the CLI and VS Code list them by name (FP8, INT8, AWQ, GPTQ, INT4, AutoRound), and choosing one names that model | ✅ | ✅ | ✅ |
| 30 | Files | API key: a new one, your own, or none | ✅ | ✅ | a new one |
| 35 | Plan | Keep the inputs through a refresh and the Back button, without keys | — | ✅ | — |
| 31 | Plan | Save a plan, and pass it on as a link | — | ✅ | — |
| 32 | Model | Images and text, embeddings, speech to text | ✅ | ✅ | ✅ |
| 33 | Plan | Several models on the same GPUs | ✅ | — | — |
| 34 | Files | Change port, names, model folder, keys and engine beside the files | options | ✅ | port, engine |
| 45 | Manage | Choose the GPU memory a model takes, in GB or percent; the smallest and a suggested amount (`memory.ts`) | ✅ | — | ✅ |
| 46 | Manage | Separate folders for models and files | ✅ | — | ✅ |
| 47 | Files | `start.sh` and `stop.sh` beside the files of a loaded model | ✅ | — | ✅ |
| 48 | Manage | Address, port, model name, key and code for an application of your own (`access.ts`) | ✅ | — | ✅ |
| 49 | Manage | Change the API key of a server made here | ✅ | — | ✅ |
| 50 | Manage | Live numbers: requests running and waiting, tokens a second | ✅ | — | ✅ |
| 51 | Manage | Tell when a model stops by itself | — | — | ✅ |
| 52 | Help | Raise an issue on GitHub, or ask for a model type (`issue.ts`) | ✅ | ✅ | ✅ |
| 53 | Estimate | Regular requests, and those that each fill the context | ✅ | ✅ | ✅ |

¹ A browser cannot read the GPUs. The page offers `probe.sh`; you run it and paste the result.
² Exact `--tp` / `--dp`, a hand-entered measured speed, engine image, running and queued limits, custom model code.
³ With the three application types and default targets only. The CLI also takes your own sizes and targets.
⁴ Read from the model's chat template. The rules follow SGLang's own, with additions for models it does not recognise, such as Qwen2.5, Llama 3 and Mistral. Where none is known, none is set, and the app says so. llama.cpp does this by itself. Determinism is only for SGLang.

## 5. Inputs, defaults and presets

### Inputs

| Input | CLI | Default | Example |
|---|---|---|---|
| **Machine** | | | |
| Probe report | `--specs FILE` | CLI probes this machine | `specs.json` |
| GPU preset | `--gpu NAME` | none | `L40S` |
| Number of GPUs in the preset | `--gpu-count` | 1; `size` tries all | 1, 2, 4 or 8 |
| Custom GPU | `--gpu-memory`, `--gpu-bandwidth` | none | `192`, `6000`, named by `--gpu` |
| GPUs to size or compare | `--gpus` | all listed | `L40S,H200` |
| **Model** | | | |
| Model | argument | required | `Qwen/Qwen2.5-7B-Instruct` |
| Hugging Face token | `HF_TOKEN` | none | restricted or private models only |
| Engine | `--engine` | `sglang`. Sizing and best settings: best of both | `sglang`, `vllm`, `best`. GGUF models always use llama.cpp |
| GGUF version | `--gguf` | `Q4_K_M`, or the closest there is | Any version in the repository |
| Context length | `--context` | 32768, or the model's maximum if lower | `32k` |
| Parallel mode | `--parallel` | `auto` | `auto`, `tensor`, `data`, `both` |
| Quantization | `--weights` | as published | `16`, `8` or `4` bits for the model that was named; `quantized <model>` lists ready-made versions, to name instead |
| FP8 KV cache | `--fp8-kv` | off | vLLM only |
| **Need** | | | |
| Sample sizes and rate | `--workload` | none | `chat`, `rag`, `coding` |
| Requests at the same moment | `--requests` | none | `12` |
| Users, instead of requests | `--users` | none | `50` |
| Percent of them active at the busiest time | `--active-share` | 100 | `20` |
| Prompt and reply tokens | `--input`, `--output` | 4000 and 500; less when the context is too short | `4000`, `500` |
| Images in each request, for image models | `--images` | 1, at 1024 × 1024 | `2` |
| Seconds in each recording, for speech models | `--audio-seconds` | 30 | `60` |
| The same in letters, 4 to a token | `--input-letters`, `--output-letters` | none | `16000`, `2000` |
| Requests per user per minute | `--rate` | 1 | `1` |
| Slowest acceptable tokens/s | `--min-speed` | 20 | `20` |
| Longest wait for the first token | `--first-token` | 3 seconds | `2` |
| Benchmark result | `--benchmark FILE` | a stored result for exactly this setup, if there is one | `benchmark-4000-500.json` |
| **Files** | | | |
| Port | `--port` | 11502 | `11510` |
| Environment name | `--environment` | `prod` | `staging` |
| API key | `--api-key` | `generate` | `none`, or `env` to use `BMM_API_KEY` |
| Served model name | `--served-name` | from the model name | `qwen` |
| Model folder | `--model-path` | `./models` | `/data/models` |
| Running-request limit, per copy | `--max-running` | the planned requests | `16` |
| Queued-request limit, per copy | `--max-queued` | none: all wait (SGLang only) | `64` |
| Tool-call parser | `--tool-parser` | the one for the model | `none`, `qwen` |
| Reasoning parser | `--reasoning-parser` | the one for the model | `none`, `qwen3` |
| Same answer every time (SGLang) | `--deterministic` | off | on |

"Requests at the same moment" is not the number of users: one active user is usually idle between requests. Give users, and the app works out the requests from how long each one takes.

### Presets

**Context length:** 4K (4096), 8K, 16K, 32K, 64K, 128K, 256K, plus the model's own maximum. Lengths above that maximum are disabled. In the CLI, `contexts <model>` lists them.

The context is the longest request allowed. How many requests fit depends on their typical size, so changing only the context hardly changes the count. If every request filled the context, far fewer would fit; that figure is shown beside the main one.

**Typical request:** 4000 tokens in, 500 out, once a minute per user (`defaults` in `data/presets.json`). It is a judgement for mixed chat, document, agent and coding use.

**Typical request of the other kinds** (`kinds` in the same file), also judgements:

| Kind | One request | A minute per user |
|---|---|---|
| Images and text | 1000 tokens and 1 image in, 500 out | 1 |
| Embeddings | A text of 500 tokens | 10 |
| Speech | A recording of 30 seconds, 4 reply tokens for each second | 1 |

**Values in the drop-down lists** on the web page (`choices` in the same file): requests 1 to 128, users 10 to 1000, 10 to 100% active, 500 to 16000 tokens in, 100 to 4000 out. Any other value can be typed.

**Quantized weights.** The model that was named is always the one used. A ready-made version is a model of its own, used only when its own name is given:

| Source | 8-bit | 4-bit |
|---|---|---|
| A ready-made version on Hugging Face, by its name | ✅ | ✅ |
| Made by the engine each time it loads (`--quantization=fp8` in SGLang, `fp8_per_channel` in vLLM) | ✅ except speech and BERT types | — |
| An 8-bit copy made once on the server, for SGLang (`make-8bit.py`), when the full weights do not fit while it loads | ✅ common text and image types | — |
| Calculated from the full weights, without files to deploy | ✅ | ✅ |

**GPU memory on the web page.** Three figures for each GPU, in GiB, as if the chosen GPU had any amount of memory:

| Figure | Meaning |
|---|---|
| To load | The least for the weights, the engine and one request that fills the context |
| For your load | The least that also holds the requests asked for |
| Most that helps | From here on the GPU's speed is the limit, so more memory serves no more requests. For models that write text this is close to memory speed ÷ the slowest speed accepted: an L40S (864 GB/s) can read about 43 GB 20 times a second |

They are estimates and do not use benchmarks, because those were run on cards of one size.

**Sample sizes,** in the CLI only. These are assumptions too:

| Type | Prompt | Reply | Requests per user per minute |
|---|---|---|---|
| `chat` | 4000 | 500 | 1 |
| `rag` | 8000 | 1000 | 0.5 |
| `coding` | 8000 | 500 | 4 |

**GPUs,** at 1, 2, 4 or 8 cards:

| GPU (NVIDIA) | Memory, GB | Bandwidth, GB/s |
|---|---|---|
| L40S | 48 | 864 |
| RTX 6000 Ada | 48 | 960 |
| RTX PRO 5000 Blackwell | 48 | 1344 |
| RTX PRO 6000 Blackwell | 96 | 1597 |
| H100 | 80 | 2000 |
| H200 | 141 | 4800 |

A card sold in several editions is listed once, with the lowest figures among them: the Server edition's bandwidth for the RTX PRO 6000, and the PCIe card for the H100. Faster editions do better than shown. Describe any other GPU by its memory and bandwidth.

**Where to change them:** `data/presets.json`, `data/gpus.json` (each entry names its source), and the two baselines in `model-compose-standards/`. Rebuild afterwards.

## 6. Responses

### The answer

A real run, on an L40S preset:

```
$ bring-me-model plan Qwen/Qwen2.5-7B-Instruct --gpu L40S --engine vllm --requests 12

Yes. Qwen/Qwen2.5-7B-Instruct on 1 GPU with vLLM serves 12 requests at once.

                  Expected    Hardware limit
Requests at once  42          107
Active users      66          198

Expected is measured. The hardware limit is not reached in practice. A request is 4000 + 500 tokens; if each filled the context, 15 would fit.
Setup: vllm, 1 GPU(s) [0], context 32768
Note: Assumes 1 empty NVIDIA L40S, numbered from 0. The driver, free memory, disk and Docker of your server were not checked.
Note: Benchmark: 42 requests met the targets.
```

The first line is the short answer. It is the same in every application, and is one of three:

| Verdict | Meaning |
|---|---|
| Yes | Within the expected figure |
| Tight | Above the expected figure, not above the hardware limit. Replies may slow down |
| No | Does not fit, or above the hardware limit |

**Hardware limit** is the lowest of what memory, memory speed and processing power allow at the speed asked for. Servers do not reach it in practice. **Expected** is `measured` when a benchmark of exactly this setup exists: yours, the project's, or one a user provided. Otherwise it is `estimated`: each limit times the share of it that engine reached in our benchmark (`benchmarkedShare` in `data/presets.json`), and the lowest result counts. On one L40S with Qwen2.5-7B, vLLM reached 42 of 107 and SGLang 24 of 105 ([results](../data/benchmarks/README.md)). That is a rule of thumb from one model and one GPU.

### The plan object

`planCapacity` returns this, and `plan --json` prints it:

| Field | Meaning |
|---|---|
| `status` | `fits` or `does-not-fit` |
| `fit` | GPUs used, copies, weights, KV capacity, memory fraction, errors and warnings. `unverified` is true when the memory use of the model family is not confirmed |
| `expectedRequests` | Requests at once to plan for |
| `theoreticalRequests` | The hardware limit |
| `limitedBy` | `memory`, `speed` or `processing`: what sets the hardware limit |
| `speedBasis` | `measured` or `estimated` |
| `typicalRequests` | Requests of the typical size that fit in memory |
| `guaranteedRequests` | Requests that fit if every one uses the full context |
| `speedCeiling` | Most tokens/s each request could get, or `null` |
| `activeUsers` | Users for whom at most 1% of requests wait |
| `requirement.met` | `true` for yes, `null` for tight, `false` for no |
| `perSecond` | Embeddings only: texts a second, expected and at the hardware limit |
| `notes` | What to know. `fixes()` gives what to change: only changes that were worked out and give a yes |
| `settings` | Limits to pass to `generate` |

Each figure has a **basis**: `read`, `calculated`, `assumed` (depends on sizes or rates), `estimated` or `measured`.

### The files

| File | Contents |
|---|---|
| `compose.yaml` | Everything Docker runs, with each value written in place: engine, GPUs, port, memory, context and request limits |
| `.env` | The API key only |
| `commands.txt` | The commands to download, start, try and stop it |
| `make-8bit.py` | Only when an 8-bit copy is needed: makes it from the downloaded model, in SGLang's image, on the processor and without network. It goes to `<model>-FP8-copy` beside the original |
| `bring-me-model.json` | The application's own notes: what was planned and asked for. The app acts only on folders that have it, or that have an older `compose.yaml` with the same record |

No files are written when the model does not fit or the requirement is ruled out.

### Errors

- **Anything that goes wrong** is a `Problem` (`problem.ts`): a code such as `HF-OFFLINE`, a title, why, what to do next, technical details kept apart, and the box it is about. `problemOf` turns any other error into one.
- **Each application shows it its own way.** The website puts it in the answer or beside the box, with Details behind a link. The CLI prints it, with details after `--verbose`. The extension shows a message and keeps everything in its log.
- **Hugging Face requests** (`hub.ts`) give up after 20 seconds and say whether it was the connection, the wait limit, the site or the key.
- **A server that cannot start** is explained from its log (`diagnose.ts`): GPU memory, driver, missing files, a wrong setting, a used port. An unknown cause is said to be unknown.
- **Raising an issue** (`issue.ts`): offered for a model type that cannot run yet (`MODEL-UNSUPPORTED`) and for errors that nobody expected, not for typing mistakes or a lost connection. `issueOf` writes the text, the person can edit it, and `issueLink` gives the address that opens GitHub with it. Nothing is sent by the application. Keys, the user name, folders, the server's name and addresses are left out; a log only on request.
- **Keys** are taken out of every log and message by `hideSecrets`.
- **A model that does not fit** is a normal answer: `fit.fits` is `false`, `fit.blocked` names the kind of reason, and `answer()` puts it in words.
- **CLI exit codes:** 0 done, 1 error or declined, 2 does not fit or requirement not met.

## 7. Backend functions

### `packages/core/src`: calculates

| Function | Input | Returns | File | Used by |
|---|---|---|---|---|
| `parseSpecs` | Probe report text | Machine | `specs.ts` | All |
| `presetSpecs` | GPU table, name, count | Machine, assumed empty | `presets.ts` | All |
| `fetchModel` | Model name, token | Model details | `model.ts` | All |
| `searchModels` | Words, token, kind (all), limit (20) | Search results, each with what it is and whether it can be loaded | `search.ts` | All |
| `weightBits` | Model settings file | 16, 8 or 4 bits per weight, or unknown | `search.ts` | All |
| `findQuantized` | Model name, 8 or 4 | Ready-made versions, the publisher's own first | `search.ts` | CLI |
| `copyArguments`, `copyName` | Folders, image, model | The docker command that makes an 8-bit copy, and its name | `copy.ts` | CLI, VS Code |
| `parserFor`, `parserChoices`, `parserText` | Model, engine | The parser for tool calls or thoughts, all names an engine knows, and both in words | `parsers.ts` | Web, CLI, VS Code |
| `atBits` | A model, 8 or 4 | The same model with its weights in fewer bits | `search.ts` | All |
| `quantizations` | Model | One version of each method, and FP8 by the engine where none is published. Versions that changed the model itself are left out | `search.ts` | CLI, VS Code |
| `memoryGuide` | Model, plan, machine, tables, need | GPU memory to load, for the need, and the most that helps | `memory.ts` | Web |
| `contextChoices` | Model, presets | Lengths, each enabled or not | `plan.ts` | All |
| `promptTokens` | Chat, RAG or agent design | Number of tokens | `prompt.ts` | All |
| `withCustomGpu` | GPU table, name, memory, bandwidth | GPU table with that card | `presets.ts` | All |
| `planCapacity` | Model, machine, tables, need | Plan for one setup | `plan.ts` | All |
| `rankSettings` | Model, machine, tables, need | Every engine and parallel mode, best first | `options.ts` | All |
| `compareHardware` | Model, tables, need, GPUs, count | GPUs and servers, best first, and those rejected | `options.ts` | All |
| `answer` | Plan, model name | Verdict, headline and reason | `verdict.ts` | All |
| `capacityOf` | Plan | Expected and hardware limit, in requests and users | `verdict.ts` | All |
| `explainSteps` | Plan | The working in plain sentences | `explain.ts` | All |
| `issueOf`, `issueLink` | What the person said, the facts; the issue | Title and text; the GitHub address, and what did not fit into it | `issue.ts` | All |
| `accessText`, `sampleCode` | How a server is reached | The values, or Python code | `access.ts` | CLI, VS Code |
| `countsText` | Plan | Regular and full-context requests, in a sentence | `verdict.ts` | CLI, VS Code |
| `newApiKey` | — | A random key | `generate.ts` | All |
| `readRecord` | Text of `bring-me-model.json` | What the folder was generated for | `generate.ts` | CLI, VS Code |
| `explainPlan` | Plan, model | Formula, inputs and source per figure | `explain.ts` | All |
| `parseBenchmark` | Benchmark file text | Benchmark | `benchmark.ts` | All |
| `benchmarkCommand` | Engine, model, sizes, requests | Shell commands that run the engine's own benchmark tool | `benchmark-tool.ts` | All |
| `readBenchmark` | A result of ours or of that tool, the setup | Benchmark; refuses another engine, model or mixed sizes | `benchmark-tool.ts` | All |
| `kindOf` | Model | `text`, `image`, `embedding` or `speech` | `kind.ts` | All |
| `planTogether` | Models with their needs, machine, tables | A GPU, share and plan for each, or why they do not fit | `together.ts` | CLI |
| `filesTogether` | That result, baselines, options for each | One folder that runs them all | `together.ts` | CLI |
| `readRecords` | Text of `bring-me-model.json` | One record for each model | `generate.ts` | CLI, VS Code |
| `memoryNeeds` | Model, machine, options, requests and tokens | The smallest and the suggested GB on each GPU | `memory.ts` | CLI, VS Code |
| `deploymentFiles` | Baseline, model, plan, machine, options | The three files and warnings; refuses what `canGenerate` rules out | `generate.ts` | All |

Helpers that `planCapacity` calls for you: `checkFit` (`fit.ts`), `offeredLoad`, `waitProbability`, `maxActiveUsers` and `slotsForUsers` (`users.ts`), `benchmarkCapacity` (`benchmark.ts`). `deploymentFiles` calls `generate`.

### `packages/runner/src`: runs things (CLI and VS Code)

| Function | Input | Does | File |
|---|---|---|---|
| `runAction` | `download`, `up`, `stop`, `restart`, `down`, `ps`, `logs` or `follow`; a folder; a context | Runs that action. `restart` makes the container again, so edits to the files take effect. `up` and `restart` wait until the server answers, and name the likely cause if it stops. Returns `false` if declined | `actions.ts` |
| `runBenchmark` | Folder, sizes and targets, a context | Load test. Returns a benchmark, or `null` if declined | `loadtest.ts` |

| `openStore`, `saveConfig` | Environment, or one setting | The place for models and deployments, and your defaults | `store.ts` |
| `overviews`, `overviewOf` | Store, or one folder | State, model, GPU and port of each deployment | `overview.ts` |
| `launch` | Folder, files, a context | Writes, downloads, starts and waits | `launch.ts` |
| `replace` | Folder, new files, a context | Downloads, exchanges the files and starts; brings the old ones back on failure | `launch.ts` |
| `removeDeployment`, `storedModels`, `removeModel` | Folder or store | Deletes a deployment, lists models, deletes an unused one | `launch.ts` |
| `gpuStates`, `checkMachine` | Store, system | GPU memory and programs; what this machine lacks | `gpus.ts`, `doctor.ts` |
| `accessOf` | Store, name | Address, port, model name and key of a server | `access.ts` |
| `readLive`, `speedOf` | How it is reached; two readings | Requests running and waiting, tokens a second, from the engine's metrics page | `access.ts` |
| `changeKey` | Folder, new key, a context | Asks, writes the key and restarts the model | `access.ts` |
| `tryModel` | Folder, prompt | Streams the reply; returns the speed | `try.ts` |

A deployment made by `run` is `<folder>/deployments/<name>/`: the three files, `start.sh`, `stop.sh`, `bring-me-model.json` (what was planned and asked for, without the key) and, after a change, `previous/`. Models are shared in `<folder>/models`. `config models` and `config files` replace either folder. All of it is set in `~/.config/bring-me-model/config.json`.

The **context** is how each application plugs in its own `confirm`, `log` and `system` (how commands are run). `runAction` refuses folders without its record, projects of the same name from another folder, taken ports, and busy GPUs: those with over 500 MiB in use, or with less free than the amount the model was given.

### How the figures are calculated

| Figure | Method |
|---|---|
| KV memory per token | `2 × layers × KV heads × head size × bytes per value`. Models with a compressed cache (DeepSeek, Mistral Large 3 and Small 4): `layers × (KV rank + rotary size) × bytes per value` |
| KV capacity | Memory left after weights and engine reserves ÷ KV memory per token |
| Requests at once | `floor(KV capacity ÷ tokens per request)`, per copy |
| Local layers | Gemma 4, gpt-oss and others: some layers keep only the latest tokens. Counted apart where the engine does so (`packages/core/src/windows.ts`): vLLM keeps about one window for each request; SGLang up to two, in memory set aside with `--swa-full-tokens-ratio`, which is worked out from the request size. SGLang keeps Gemma 2 and 3 whole. Read from the engines' source, not measured |
| Processing power | GPU processing power × seconds a reply takes at the slowest speed accepted ÷ `(2 × weights × tokens per request)`. For models that write text. Weights leave out the word table, the image encoder and the experts a token does not use. Not reduced for prompts that start alike, which take less work |
| Speed ceiling | Memory bandwidth ÷ (weights + all active KV cache) |
| Requests in progress | Little's law: arrival rate × time per request |
| Users | Erlang C: the most users for whom at most 1% of requests wait |
| Requests for a number of users | The same formula, reversed |
| Expected requests | Memory or memory-speed limit × the share of it the engine reached in our benchmark, or processing-power limit × its share, whichever is lower. vLLM reached 30% of the processing power and SGLang 17% |
| Weights at 8 or 4 bits | Word tables and image encoder at 16 bits; the rest at 8, or at 4 plus 20 bits for every 128 weights. Within 3% of six published versions |
| Image tokens | `(1024 ÷ (patch size × merge size))²`, or the number the model states; added to the prompt |
| Texts a second (embeddings) | GPU processing power ÷ `(2 × weights × tokens)`. Texts at once: that × the longest wait accepted |
| Expected texts | Theoretical × the share of processing power reached: SGLang 0.39, vLLM 0.32, BERT types 0.28. Measured with one model each |
| Audio tokens | Qwen3-ASR: 13 a second. Whisper: 1504 for every recording, which is padded to 30 seconds |
| Share of a GPU | The smallest part, in steps of 5%, that meets a model's need; what is left is divided in proportion. It counts for memory and speed |
| Servers | Need ÷ what one server serves, rounded up |
| Best settings | Best verdict, then fewest GPUs, then most requests. A copy split over GPUs must promise 1.5 times as much to be preferred, because traffic between GPUs is not estimated |

**Users, in detail.** With `U` users each sending `r` requests a minute, and `W` seconds per request, the average in progress is `a = U × r × W ÷ 60` (Little's law). With `c` requests allowed at once, the share that must wait is (Erlang C):

```
B(0) = 1;  B(k) = a × B(k−1) ÷ (k + a × B(k−1))
P(wait) = c × B(c) ÷ (c − a × (1 − B(c)))
```

A simulation of 600,000 requests with `c` = 32, `W` = 25 and `r` = 1 agreed for steady traffic, but not for a busy period:

| Users | Traffic | Waited, simulated | Waited, formula |
|---|---|---|---|
| 48 | steady | 0.80% to 0.92% | 0.90% |
| 50 | steady | 1.35% to 1.57% | 1.54% |
| 50 | 1.6 times the rate for a third of the time | 42% | does not apply |

So give the rate at the **busiest** time, not the daily average.

**Prompt size**

| Type | Prompt tokens |
|---|---|
| Chat, at turn `k` | `system + (k−1) × (question + reply) + question` |
| RAG | `system + chunks × chunk size + history + question` |
| Agent, at step `k` | `system + tools + task + (k−1) × (call + result)` |

## 8. Connecting an application

**Any JavaScript or TypeScript application in this repository** follows the same steps: machine, model, plan, files. This example was run from the repository root:

```js
import { readFileSync } from "node:fs";
import { answer, canGenerate, deploymentFiles, fetchModel, planCapacity, presetSpecs } from "@bring-me-model/core";

const read = (path) => readFileSync(path, "utf8");
const gpus = JSON.parse(read("data/gpus.json"));
const presets = JSON.parse(read("data/presets.json"));

const machine = presetSpecs(gpus, "L40S", 1);               // or parseSpecs(probeReport)
const model = await fetchModel("Qwen/Qwen2.5-7B-Instruct"); // { token } for gated models
const plan = planCapacity(model, machine, gpus, presets, { engine: "sglang", requests: 12 });

console.log(answer(plan).headline);
if (canGenerate(plan)) {
  const baseline = read("model-compose-standards/compose.yaml"); // compose.vllm.yaml for vLLM
  const { files } = deploymentFiles(baseline, model, plan, machine);
  console.log(files[".env"]);
}
```

| Application | How it connects |
|---|---|
| CLI | Turns options into the calls above; confirms on the terminal |
| Web page | Builds `data/` and the baselines into the page; calls `core` in the browser |
| VS Code / Antigravity | A side panel of its own (`src/panel`). `src/host.ts` answers it with the CLI's `prepareRun` and `prepareChange`, and with `runner` |
| A script in another language | Call the CLI with `--json`: `plan`, `settings`, `size` or `compare` |
| A remote application | Not possible today; it would need an HTTP server, which is not planned |

The packages are private to this repository and are not published to npm.

**The web page.** Three columns: the question, the beam and the answer. Other views take the place of the question (`Side.tsx`) or of the answer (`Answer.tsx`, `Files.tsx`); there are no separate pages. `apps/web/src/state.ts` holds everything the page remembers in one store, and its `actions` are the only way to change it. What is shown is worked out from it. The three keys stay in memory: they are never stored, put in a link or saved with a plan.

## 9. Limits

**Accuracy**

| Area | Limit |
|---|---|
| Memory | Checked against the engines with six models on one L40S: predictions were 0 to 2% low. Margins on other GPUs are untested |
| Expected figures | Estimated until benchmarked; every estimate for text and images rests on one full benchmark. Benchmark before sizing |
| Users | Assumes steady, random arrivals |
| Typical request | Assumed size and rate |
| Estimates and hardware sizing | Scaled from one model on one GPU. Never checked on other GPUs, models, sizes or speed targets |
| GPU presets | Assume empty cards and probe nothing. Only the L40S uses readings from a real card |

Measured with Qwen2.5-7B on one L40S, chat sizes, 20 tokens/s or more: **vLLM 42 requests at once, SGLang 24.**

KV capacity on two L40S, in tokens (context 32768):

| Setup | Predicted | Engine reported |
|---|---|---|
| SGLang, data, per copy | 476,799 | 480,865 and 478,545 |
| SGLang, tensor | 1,211,301 | 1,212,965 |
| vLLM, data, per copy | 511,596 | 527,200 |
| vLLM, tensor | 1,291,459 | 1,349,968 |

**Models**

- Standard Llama, Mistral, Mixtral, Phi-3 and Qwen 2 / 3 text models use the known formula. Qwen3.5 models, which mix two kinds of layer, have their own formula; the 4B model was checked on SGLang. For any other family the figures are rough, and the answer says so.
- A model type that neither engine image knows is refused, with the reason. The lists (`known.ts`) were read from the two images. After changing an image, run `npm run refresh-models -- --write`, which reads them again. Naming another image with `--image` skips this check.
- Mixture-of-experts models are treated as reading every expert, so their speed limit is on the low side.
- Ready-made quantized models are estimated from file size. At high counts the GPU's computing power, which is not modelled, may run out first, so those estimates can be too high.
- Models need safetensors metadata on Hugging Face, or the older `pytorch_model.bin` files, whose size is used. MLX and ONNX files are refused.
- GGUF files run with llama.cpp, for models that write text and on one GPU. With an amount of memory they share it with others. Reading images, embeddings, several GPUs and `together` are not set up. What the cache needs is read from the start of the file.
- llama.cpp sets the whole context aside for each request, however short, so its default context is the shortest that holds a typical request. Its expected figures come from one hand test: Qwen3-8B Q4_K_M on one L40S. The memory of other types, such as Gemma, is calculated but not confirmed.
- Images, embeddings and speech were each run with one or two models on one L40S; see the [results](../data/benchmarks/README.md#checks-of-other-kinds). Other models may differ.
- Mistral's own format (`params.json` with `consolidated*.safetensors`) is read and runs on vLLM only. Its newest models (Mistral 5, Large 4) need an engine of Mistral's own: the app gives their size and says so.
- Embedding estimates leave out the work of the processor and the network, which can matter most for small models.
- Speech runs on SGLang only: the vLLM image cannot read audio. Whisper hears 30 seconds at a time. Reading many recordings at once also needs processor time, which is not estimated.
- Benchmarks of embedding and speech models show answers a second and the wait. Estimates do not use them.
- The engines cannot make 4-bit weights while loading in the images used here: SGLang's option calls functions its library no longer has, and vLLM's are for mixture-of-experts models or newer formats.
- 8-bit weights made by the engine were run with one model, on both engines. SGLang holds the full weights first; vLLM shrinks them layer by layer.
- Where those do not fit, SGLang gets an 8-bit copy made once on the server. The copy takes about half as much disk again. It is made for the types whose copy was compared with a published one: Llama, Mistral, Mixtral, Phi-3 and Phi-4, Qwen2, Qwen3 and Qwen3.5 (also with experts), Qwen2.5-VL, Mistral Small 3.1, Gemma 3 and Gemma 4. The names and sizes of all weights are the same there. The values were compared for Qwen3-0.6B: a rounding error of 2.64%, against 2.62% in the published version, which looks for the best scale. SGLang has not been started with such a copy yet. Models planned with `together` do not use one.
- FP8 KV cache works with vLLM only. Its effect on quality is not measured.

**Several models on one GPU**

- Each model stays on one GPU. SGLang's cache is capped to its share, but nothing stops a busy model from slowing the others. In the one pair tested, each reached about what its share predicts: Qwen2.5-7B 20.5 tokens/s against a target of 20, BGE-M3 78 texts a second against 91.
- A running model keeps what it was given: the part it does not hold yet is not offered to others. This needs a driver that lists programs, and models loaded with this application.
- They load one after another. After a restart of the server itself Docker starts them together, which has not been tested.

**Scale**

- Up to 8 GPUs in one server. Several servers are planned as independent and evenly loaded; the app does not set up the load balancing.
- Prices, power and availability are not considered when GPUs are compared.
- Untested: `both` mode, more than two GPUs, mixed GPU types, and speed in any parallel mode.
- The effect of slow links between GPUs is not modelled.

**Security**

- Generated services publish their port on all network interfaces. The API key protects the model, not the health and metrics pages, and traffic is not encrypted.
- SGLang takes its key as a start option, so anyone who can list processes on the server, or read the container's log, may see it. vLLM reads it from its environment.
- A plan link holds the plan itself, including a server's report or a benchmark if one is loaded, and never a key or token. Links are checked when opened.
- The web page is plain HTTP with no login. Do not type a Hugging Face key into it over a network you do not trust.
- Docker-published ports are not filtered by `ufw`.

**Unfinished**

- The parsers were checked without a GPU. For 39 real models, the choice was compared with SGLang's own. Calls written by each model's template were then read back by SGLang's parser: all but Mistral Small 3.1 and gpt-oss came back right, and those two need a running model. The names for vLLM come from the source of the version used here and have not been run.
- SGLang's figures were measured with determinism on, which was the default until 2026-12-29. Without it, speed should be the same or better; memory has not been measured again.
- Live numbers were checked against the names in the SGLang and llama.cpp images, not on a running model. The names for vLLM have not been checked.
- `refresh-models` was run for SGLang and llama.cpp. Its vLLM part has not been run, because that image was not on the machine.
- The printed benchmark commands ran in both engine images against a stand-in server, not yet against a real model on a GPU.
- `run`, `change`, `switch` and the return to the old model after a failed change were run on one L40S on 2026-12-24, with Qwen2.5-7B on SGLang and vLLM and Qwen3-8B as GGUF. Several GPUs have not been tested.
- A model has its GPUs to itself unless it was given an amount of memory.
- The amounts for `--memory` were checked with one model for each engine on an L40S. Of 20 GiB given, Qwen2.5-7B held 16.9 on SGLang and 18.6 on vLLM; of 11 GiB, Qwen3-8B Q4_K_M held 9.4 on llama.cpp. vLLM takes a fraction of the whole card, SGLang a fraction of what is free, with its cache capped.
- Models made with `together` are listed by their containers, but `change` does not work on them.
- Servers made without the app are found only when they run SGLang, vLLM or llama.cpp in Docker. They cannot be changed, deleted or benchmarked here.
- `change` and `switch` interrupt the service while the new server loads.
- The editor panel was checked in Chrome with its real security policy, and its other half on a server with two L40S, reading only. Loading through it was tested with a stand-in for Docker, not on a GPU, and not in Antigravity.

## 10. Planned updates

Not started; each needs approval first.

| Order | Update | Applications |
|---|---|---|
| 1 | Load two models on one GPU with chosen amounts, and compare the figures | CLI, VS Code |
| 2 | Wider GPU tests: other models and GPUs, parallel speed | — |
| 3 | HTTPS, licence, repository visibility, release | — |

Benchmarks on more models and GPUs would improve every estimate, and matter most before buying hardware.
