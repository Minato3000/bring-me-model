![Bring Me Model](https://raw.githubusercontent.com/Minato3000/bring-me-model/main/assets/brand/bring-me-model-banner.jpg)

# Bring Me Model

**Know if a model will run, and how well, before you deploy it.**

Give it a Hugging Face model, a GPU and what you need. It tells you whether the model fits, how many requests it can serve, and which settings to use. Then it writes the Docker Compose files, and loads and manages the model with SGLang, vLLM or, for GGUF files, llama.cpp.

```sh
npm install -g bring-me-model
bring-me-model          # asks step by step
```

```console
$ bring-me-model plan Qwen/Qwen2.5-7B-Instruct --gpu L40S --requests 12
Yes. One L40S can handle 12 requests at once with SGLang.
Plan for about 24 at once; the hardware limit is 105, set by GPU memory. Measured in our benchmark.
```

| Command | Does |
|---|---|
| `plan <model> --gpu L40S` | Says whether a model fits, and how much it can serve |
| `run <model> --name chat` | Plans, asks, downloads and starts it |
| `list`, `logs`, `stop`, `change`, `remove` | Manages what runs |
| `try chat "Hello"` | Sends it a prompt |
| `connect chat` | Gives the address, model name and code for your app |
| `doctor` | Checks that this machine can run models |

| To | You need |
|---|---|
| Plan | Node.js 22 or later, and access to huggingface.co |
| Run a model | Linux, NVIDIA GPUs, Docker with Compose, the NVIDIA Container Toolkit, and the `hf` command to download |

Servers it starts listen on every network interface and are protected by an API key; traffic is not encrypted. Only the L40S was measured, so figures for other GPUs are estimates.

[Command-line guide](https://github.com/Minato3000/bring-me-model/blob/main/docs/cli.md) · [VS Code and Antigravity extension, and web page](https://github.com/Minato3000/bring-me-model) · [Raise an issue](https://github.com/Minato3000/bring-me-model/issues)

Apache 2.0, by [Minato3000](https://github.com/Minato3000).
