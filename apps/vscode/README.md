![Bring Me Model](https://raw.githubusercontent.com/Minato3000/bring-me-model/HEAD/assets/brand/bring-me-model-banner.jpg)

# Bring Me Model for VS Code and Antigravity

**Know if a model will run, and how well, before you deploy it.**

Load, run and manage models on your own GPUs from the side bar, with SGLang, vLLM or, for GGUF files, llama.cpp.

## Start

1. Click the **Bring Me Model** icon in the side bar.
2. Choose two folders, once: one for models, one for the files of each deployment.
3. Press **+ Load a model** and name one from Hugging Face.

The answer changes as you type: whether the model loads, how many requests it holds, and how much GPU memory to give it. **Review files** writes the files and shows what will run. Click a file to open it in the editor; edit and save it if you want. **Start** then downloads the model, starts it and waits until it is ready. **Cancel** takes that back, but keeps what was downloaded.

## What you can do

| Page | |
|---|---|
| **Models** | Every model server on this machine, by GPU, with the memory each holds and was given, Start and Stop, and Delete for those that do not run. A message tells you when one stops by itself |
| **Another machine** | Whether a model would run on GPUs you pick, or on a machine whose report you open. It is only worked out; nothing connects there |
| **Load** | The quantization method, from those there are for the model; one GPU or several, as copies (Data) or split (Tensor); a suggested or your own amount of memory, in GB or % |
| **Model** | Log, Live numbers, Try, and Use: address, port, model name, API key and code, each to copy. Change its API key. Open and edit its files, restart to use the edits, change, benchmark or delete, with the downloaded weights if you want |
| **Settings** | The two folders, the first port, the engine, and downloaded models. **Raise an issue** writes one for GitHub; you see all of it, and send it there |

Servers in Docker that were made without Bring Me Model are listed too. You can start, stop, read and try them; they are never changed or deleted.

## Good to know

- **Whether it loads comes from memory; speed is an estimate** until you run a benchmark. It works for text, embedding and speech models.
- **More**, on the Load page, holds the name, the API key, the size of a typical request, and how replies are read: tool calls for agents, and thoughts kept apart from the answer. The parser is chosen for the model; you can pick another or none.
- **Download only** fetches a model now, also while the GPU is full. Start it later from the list.
- **Check this machine**, in Settings, looks at the driver, Docker, the download tool and the disks.
- **8-bit with SGLang** needs room for the full weights while it loads. With less memory, an 8-bit copy of the model is made first, once. It takes some minutes and more disk, but no GPU.
- **Each model gets its own API key**, kept in its `.env`. It is shown only when you press **Show**, and is never in the log or the code.
- **A model that needs permission** asks for your Hugging Face key. It is kept only until the editor closes.
- **Servers listen on every network interface**, and traffic is not encrypted.
- **Changing a model interrupts it** while the new one loads. If that one cannot start, the old one comes back.
- **Change writes new files.** Edits you made by hand are replaced; you are told first, and the old files are kept in `previous`.
- It follows your editor's colours and font. The commands are **Open**, **Load a Model**, **Settings**, **Show Log** and **Raise an Issue**.

## What it needs

It runs on the machine your editor is connected to: Linux, NVIDIA GPUs, Docker with Compose, the NVIDIA Container Toolkit and the `hf` command. It is off in untrusted workspaces.

Version 1.0.0, by Minato3000. Licence: Apache 2.0.
