The first version: know if a model will run, and how well, before you deploy it. Then load and manage it on your own NVIDIA GPUs with SGLang, vLLM or llama.cpp.

**Command line** (Node.js 22 or later)

```sh
npm install -g bring-me-model
bring-me-model
```

**VS Code and Antigravity:** find it on [Open VSX](https://open-vsx.org/extension/Minato3000/bring-me-model-vscode), or download `bring-me-model.vsix` below, use **Extensions: Install from VSIX…** and reload the window. Over SSH, install it in the window that is connected to the server.

**Web page:** see the [README](https://github.com/Minato3000/bring-me-model#web-page).

**Not proven yet.** Speeds were measured on one L40S; other GPUs are estimates. Tool-call and reasoning parsers, the 8-bit copy for SGLang, and one model over several GPUs have not been run on a GPU. [All limits](https://github.com/Minato3000/bring-me-model/blob/main/docs/overview.md#9-limits)
