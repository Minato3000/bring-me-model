# The command line

How to use `bring-me-model` in a terminal. To install it, see the [README](../README.md#install). `bring-me-model --help` lists every option.

[Step by step](#step-by-step) · [Load and manage](#load-a-model-and-manage-it) · [Share a GPU](#share-a-gpu) · [Ask a question](#ask-a-question) · [Tool calls and thinking](#tool-calls-thinking-and-repeatable-answers) · [Several models](#several-models-on-the-same-gpus) · [Your own folder](#deploy-step-by-step-in-a-folder-of-your-own) · [Benchmark](#benchmark-and-share-the-result) · [Rules](#rules)

## Step by step

```sh
bring-me-model
```

Without a command it shows your GPUs and what is loaded, then asks what you want: load a model, try it, change or switch it, read its log, stop or remove it. Models are suggested as you type, every question has a default, and what does not work here is shown with the reason. You see the whole plan before anything starts. Each step gets its own heading and ends with **Done**, **Failed** or **Cancelled** and a line across, and **Clear the screen** empties the terminal. Esc goes back, Ctrl+C leaves. It prints the command that does the same, for next time. Commands you type yourself also end with a line: green, red when they failed, or yellow.

## Load a model and manage it

```sh
bring-me-model run Qwen/Qwen3-8B --name chat --port 8000 --requests 12
bring-me-model --model qwen3-8b            # the same as run; a short name gives a list to choose from
bring-me-model try chat "Hello"
```

`run` checks the model against your free GPUs, shows the plan and asks once. Then it writes the files, downloads the model, starts it and waits until it is ready. Add `--dry-run` to only see the plan, or `--yes` in a script.

| Command | Does |
|---|---|
| `list` | Shows every model server on this machine and how it is doing |
| `status`, `logs`, `stop`, `up`, `restart`, `down` with a name | Acts on one |
| `change chat --context 16k` | Uses other settings for the same model |
| `switch chat <model>` | Puts another model on the same name, port and key |
| `connect chat` | Shows the address, port, model name and code for your own app. `--show-key` shows the key too |
| `stats chat --watch` | Shows requests running and waiting, and tokens a second |
| `change chat --api-key generate` | Gives it a new API key; the model restarts |
| `remove chat` | Deletes the deployment; the model stays |
| `models`, `models remove <model>` | Shows downloaded models, or deletes an unused one |
| `gpus --watch` | Shows GPU memory and what uses it |
| `doctor` | Checks that this machine can run models |
| `config folder /data/bring-me-model` | Chooses where models and deployments are kept (default `~/bring-me-model`). `config models` and `config files` set the two apart |

## Share a GPU

Without more, a model takes the memory that is free on an idle GPU. Give it an amount, in GiB or percent of each GPU, and others can use the rest:

```sh
bring-me-model run Qwen/Qwen3-8B --name chat --memory 26
bring-me-model run BAAI/bge-m3 --name search --memory 15%
```

A GPU in use is then taken when it has that much free. An amount that is too small is refused, with the least that works. The amounts are calculated, and were checked with one model for each engine on an L40S.

`list`, `status`, `logs`, `try`, `up`, `stop` and `restart` also work with SGLang, vLLM and llama.cpp servers in Docker that were made without this application. It asks before it stops or starts one, and never changes or deletes it.

A model that needs permission asks for your Hugging Face key. The key is not stored. In a script, put it in `HF_TOKEN`.

`change` and `switch` download first, then stop the old server and start the new one. If the new one cannot start, the old one is started again. Options after `--` go to the engine as they are, and are not part of the estimate. To write the files and start nothing, add `--no-start` to `run`.

## Complete with Tab

To complete commands, names and options with Tab in bash, add this line to `~/.bashrc`:

```sh
eval "$(bring-me-model completion bash)"   # or zsh; for fish: bring-me-model completion fish | source
```

## Ask a question

```sh
bring-me-model plan Qwen/Qwen2.5-7B-Instruct --requests 12
bring-me-model settings Qwen/Qwen2.5-7B-Instruct --users 50
bring-me-model size Qwen/Qwen2.5-7B-Instruct --users 500
bring-me-model compare Qwen/Qwen2.5-7B-Instruct --gpus L40S,H200
```

A typical request is taken as 4000 tokens in and 500 out; change it with `--input` and `--output`.

| Add | To |
|---|---|
| `--gpu L40S --gpu-count 2` | Plan for GPUs you don't have |
| `--weights 8` or `4` | Hold the weights of the model you named in fewer bits: the engine makes 8-bit weights while loading, and 4-bit is calculated only. Where the full weights do not fit while SGLang loads, an 8-bit copy of the model is made on your server first, once. A ready-made version is a model of its own: `quantized <model>` lists them, and you name the one you want |
| `--context 20000` | Set the longest prompt and reply together; `contexts <model>` lists common lengths |
| `--fp8-kv` | Halve the memory each request takes, with vLLM |
| `--explain` | See how the figures were worked out |

## Tool calls, thinking and repeatable answers

These work with `run`, `change` and `generate`, for models that write text:

| Add | To |
|---|---|
| `--tool-parser NAME` | Choose how tool calls are read, for agents and coding tools |
| `--reasoning-parser NAME` | Choose how thoughts are kept apart from the answer. Applications get them in a field of their own |
| `--deterministic` | Get the same answer to the same prompt more often, but slower. SGLang only; off by default |

Without the first two, the parser that suits the model is found from its chat template and written into `compose.yaml`. When none is known, none is set, and the plan says so. `none` leaves it out; any other name must be one the engine knows, and Tab lists them. llama.cpp reads both by itself.

## Several models on the same GPUs

```sh
bring-me-model together Qwen/Qwen2.5-7B-Instruct,requests=4 BAAI/bge-m3,requests=20 --gpu L40S --out deploy/both
```

Each model gets a share of one GPU, its own port and its own API key. One `compose.yaml` runs them all. Without `--out` it only answers.

## Deploy step by step, in a folder of your own

```sh
bring-me-model generate Qwen/Qwen2.5-7B-Instruct --engine vllm --out deploy/qwen
bring-me-model download deploy/qwen
bring-me-model up deploy/qwen
bring-me-model benchmark deploy/qwen
```

`generate` writes `compose.yaml` with every setting, `.env` with only the API key, and `commands.txt` with the few commands to run. Review them before you start anything. `bring-me-model.json` holds the application's own notes; leave it in the folder. The server gets a new random API key. For your own key, set `BMM_API_KEY` and add `--api-key env`; for none, `--api-key none`. Also available: `status`, `logs`, `stop`, `restart` and `down`.

`restart` also applies edits you made to `compose.yaml`. `up` and `restart` wait until the server is ready and say how far it is. If it cannot start, they name the likely cause. `logs --follow` shows the log live, without keys. Add `--verbose` to any command for the technical details of an error.

## Benchmark, and share the result

The generated `commands.txt` downloads, starts, tries and stops the model. To print a benchmark with random prompts, for sizes in tokens or letters, and keep what it measures:

```sh
bring-me-model benchmark deploy/qwen --command --input-letters 16000 --output 500 --requests 12
bring-me-model benchmarks add benchmark-4000-500.jsonl --folder deploy/qwen
bring-me-model benchmarks list
```

`add` checks the file, saves it and says where. Every plan for exactly that setup then uses it. To share it, add the file to `data/benchmarks/community/` with a pull request.

## Rules

- Every action that changes something shows its command and waits for `y`.
- Only what `run`, `generate`, `together` or the extension made is changed. `up` refuses a taken port, and a GPU without enough free memory.
- For restricted (gated) models, accept the terms on Hugging Face and set `HF_TOKEN`.
- The model you name is the one that is used. Other versions are only listed.
- `bring-me-model --help` lists every option, and `--version` prints the version.
