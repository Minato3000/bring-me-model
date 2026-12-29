![Bring Me Model](assets/brand/bring-me-model-banner.jpg)

# Bring Me Model

**Know if a model will run, and how well, before you deploy it.**

[![Test](https://github.com/Minato3000/bring-me-model/actions/workflows/test.yml/badge.svg)](https://github.com/Minato3000/bring-me-model/actions/workflows/test.yml) [![npm](https://img.shields.io/npm/v/bring-me-model)](https://www.npmjs.com/package/bring-me-model) [![Open VSX](https://img.shields.io/open-vsx/v/Minato3000/bring-me-model-vscode)](https://open-vsx.org/extension/Minato3000/bring-me-model-vscode) [![Licence: Apache 2.0](https://img.shields.io/badge/licence-Apache_2.0-blue.svg)](LICENSE)

Give it a Hugging Face model, a GPU and what you need. It tells you whether the model fits, how many requests it can serve, and which settings to use. Then it writes the Docker Compose files, and loads and manages the model with SGLang, vLLM or, for GGUF files, llama.cpp.

![The web page: a question on the left, the answer on the right](assets/screenshots/web.jpg)

```console
$ bring-me-model plan Qwen/Qwen2.5-7B-Instruct --gpu L40S --requests 12
Yes. One L40S can handle 12 requests at once with SGLang.
Plan for about 24 at once; the hardware limit is 105, set by GPU memory. Measured in our benchmark.
```

[Questions it answers](#questions-it-answers) · [Install](#install) · [Use it](#use-it) · [Applications](#what-each-application-does) · [Accuracy](#how-far-to-trust-it) · [Development](#development)

## Questions it answers

| You have | You ask | Command |
|---|---|---|
| GPU and model | What can it do? | `plan` |
| GPU, model and a need | Which settings are best? | `settings` |
| Model and a need | How many GPUs and servers? | `size` |
| Model | Which GPU is best for it? | `compare` |
| Several models | Can they share my GPUs? | `together` |

A **need** is a number of requests at once or a number of users. The GPU can be the one in your machine, one from the built-in list, or one you describe.

| Kind of model | Example | Engines |
|---|---|---|
| Text | `Qwen/Qwen2.5-7B-Instruct` | SGLang, vLLM |
| Images and text | `Qwen/Qwen2.5-VL-7B-Instruct` | SGLang, vLLM |
| Embeddings | `BAAI/bge-m3`, `Qwen/Qwen3-Embedding-0.6B` | SGLang, vLLM |
| Speech to text | `openai/whisper-large-v3-turbo`, `Qwen/Qwen3-ASR-1.7B` | SGLang |

The kind is recognised from the model. Rerankers, and models that make speech or images, are not supported.

## Install

| To | You need |
|---|---|
| Plan | Node.js 22 or later, and access to huggingface.co |
| Run a model | Linux, NVIDIA GPUs, Docker with Compose, the NVIDIA Container Toolkit |
| Download a model through the app | The `hf` command |

**The command**

```sh
npm install -g bring-me-model
```

**The extension:** in an editor that uses [Open VSX](https://open-vsx.org/extension/Minato3000/bring-me-model-vscode), search for **Bring Me Model** under Extensions. In VS Code, download `bring-me-model.vsix` from the [latest release](https://github.com/Minato3000/bring-me-model/releases/latest), use **Extensions: Install from VSIX…** and reload the window.

**From the source**, which the web page also needs:

```sh
git clone https://github.com/Minato3000/bring-me-model.git
cd bring-me-model
npm install && npm run build
npm link -w bring-me-model     # optional: adds `bring-me-model` to your PATH
```

Without `npm link`, use `node apps/cli/dist/main.js` instead of `bring-me-model`.

## Use it

### Command line

```sh
bring-me-model                                                              # asks step by step
bring-me-model run Qwen/Qwen3-8B --name chat --port 8000 --requests 12      # plan, download, start
bring-me-model try chat "Hello"
bring-me-model list                                                         # every model server here
bring-me-model change chat --context 20000
bring-me-model connect chat                                                 # address, model name and code for your app
```

`run` shows the whole plan and asks before it does anything. `doctor` checks that your machine can run models. The [command-line guide](docs/cli.md) explains the rest: sharing a GPU, several models, tool calls and thinking, your own files, and benchmarks.

### VS Code and Antigravity

![The editor panel, with example data: models by GPU, and loading a model](assets/screenshots/vscode.png)

[Install the extension](#install), then click the Bring Me Model icon in the side bar. It works on the machine your editor is connected to, and shows the same models as the command line. [More about the extension](apps/vscode/README.md).

### Web page

```sh
docker compose -f apps/web/compose.yaml up -d --build     # port 8790, or set WEB_PORT
```

It answers **Will it run?** and **Compare GPUs**, then gives you the files, the commands to run and a benchmark to check them with. It runs nothing on your machine.

- **For a server of your own**, choose **Change**, then **Server and access**, run `sh probe/probe.sh` there and paste the result. The script only reads, sends nothing, and reports no host name, user name or GPU ID.
- **To size hardware** for a number of users or requests, use the same tab.
- **Save or share** keeps a plan in the browser or makes a link that holds it, without any key.

## Security

- **Nothing starts without your yes**, and only what this application made is changed or deleted.
- **Generated servers listen on every network interface.** An API key protects the model, but not the health and metrics pages, and traffic is not encrypted.
- **The web page is plain HTTP with no login**, and `ufw` does not filter ports published by Docker. Don't type a Hugging Face key into it over a network you don't trust.
- **Your Hugging Face key is never stored.** API keys are kept only in each deployment's `.env`.

## What each application does

| | Command line | Web page | VS Code and Antigravity |
|---|:-:|:-:|:-:|
| Check whether a model fits | ✅ | ✅ | ✅ |
| Tool calls, thinking and repeatable answers: found for the model, or your choice | ✅ | ✅ | ✅ |
| Search for models | ✅ | ✅ | ✅ |
| Compare GPUs, and size for a number of users | ✅ | ✅ | — |
| Create the deployment files | ✅ | ✅ | ✅ |
| Read this machine's GPUs | ✅ | paste a report | ✅ |
| Load, start, stop, change, try and remove models | ✅ | — | ✅ |
| Download a model now, start it later | ✅ | — | ✅ |
| Choose how much GPU memory a model takes | ✅ | — | ✅ |
| Benchmark | ✅ | gives the command | ✅ |
| Address, key and code for your own app; change the key | ✅ | — | ✅ |
| Live numbers: requests running and waiting, tokens a second | ✅ | — | ✅ |
| Tell you when a model stops by itself | — | — | ✅ |
| Raise an issue, or ask for a model | ✅ | ✅ | ✅ |
| Plan several models as one deployment | ✅ | — | — |

All three use the same calculations. The [project reference](docs/overview.md) lists every feature, input and default.

## How far to trust it

Every answer has two figures. **Expected** is what to plan for, and says whether it was measured or estimated. **Hardware limit** is the most that memory, memory speed and processing power allow; servers do not reach it in practice. Estimates scale one benchmark: Qwen2.5-7B on one L40S, at 20 tokens/s or more.

| | SGLang | vLLM |
|---|---|---|
| Requests at once, hardware limit | 105 | 107 |
| Requests at once, [measured](data/benchmarks/README.md) | 24 | 42 |

- **Other GPUs are estimates.** Only the L40S was measured. Benchmark your own setup before you promise a number or buy a card.
- **Memory** has been checked on that one model and GPU type only.
- **Images, embeddings, speech, shared GPUs, Qwen3.5 and 8-bit weights made by the engine** were each tried with one or two models on one L40S. [See the results](data/benchmarks/README.md#checks-of-other-kinds).
- **GGUF models** run with llama.cpp: text only, on one GPU. Choose a version with `--gguf Q4_K_M`; `quantized` lists them. The figures were checked with one model on one L40S.
- **New model types** that the SGLang and vLLM versions used here do not know are refused, with the reason.
- **Users and hardware sizing** are estimates. Benchmark before you buy anything.
- **Generated services** listen on every network interface. The API key protects the model, but not the health and metrics pages, and traffic is not encrypted.

[All limits](docs/overview.md#9-limits)

## Project structure

```
bring-me-model/
├── apps/
│   ├── cli/                     the bring-me-model command
│   ├── web/                     web page and its container
│   └── vscode/                  VS Code and Antigravity extension
├── packages/
│   ├── core/                    all calculations and file creation; runs nothing
│   └── runner/                  downloads, containers and benchmarks
├── data/                        GPUs, presets and benchmark results
│   └── benchmarks/              measured results
├── model-compose-standards/     SGLang, vLLM and llama.cpp Compose baselines
├── probe/                       script that reports a machine's GPUs
├── assets/                      logo, banner and screenshots
├── docs/                        command-line guide and project reference
└── workspace/                   local models and test output; not in git
```

## Development

```sh
npm test                                # builds and tests everything
npm test -w @bring-me-model/core        # one package, after a build
```

| To change | Edit |
|---|---|
| GPUs or presets | `data/*.json` |
| The files it generates | [`model-compose-standards/`](model-compose-standards/README.md) |
| A calculation | `packages/core/src/` |
| The web page | `apps/web/src/` |
| The editor panel | `apps/vscode/src/panel/` |
| The engine versions | The image tags, then `npm run refresh-models`, which lists the model types they know. Add `-- --write` to save them |

Rebuild after any change.

| To make | Run |
|---|---|
| The npm package, in `apps/cli/npm/` | `npm run package -w bring-me-model` |
| The extension, `apps/vscode/bring-me-model.vsix` | `npm run package -w bring-me-model-vscode` |
| A release with both | Set the version in every `package.json`, update `docs/release-notes.md`, then push a tag such as `v1.0.0`. npm and Open VSX are separate steps: `npx npm@11 stage publish ./apps/cli/npm`, then approve it on npmjs.com, and upload the `.vsix` to Open VSX |

## Help, and sharing results

Every error says what happened, why, and what to do. To report one, or to ask for a model type, use **Raise an issue** in any of the three (`bring-me-model issue` in a terminal). You see the whole text first; keys, folders and addresses are taken out. You can also [open one here](https://github.com/Minato3000/bring-me-model/issues).

Benchmarks from other GPUs help most, because only the L40S was measured. [How to share one](docs/cli.md#benchmark-and-share-the-result).

## Licence

[Apache 2.0](LICENSE). Copyright 2026 [Minato3000](https://github.com/Minato3000). The web page includes the [Archivo](apps/web/src/assets/archivo-LICENSE.txt) font, under its own licence. Models and engines have licences of their own.
