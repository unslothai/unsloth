<h1 align="center" style="margin:0;">
  <a href="https://unsloth.ai/docs#gh-light-mode-only"><img alt="Unsloth logo" src="https://raw.githubusercontent.com/unslothai/unsloth/main/images/unsloth%20logo%20black%20text.png" height="76" style="max-width:100%;"></a>
  <a href="https://unsloth.ai/docs#gh-dark-mode-only"><img alt="Unsloth logo" src="https://raw.githubusercontent.com/unslothai/unsloth/main/images/unsloth%20logo%20white%20text.png" height="76" style="max-width:100%;"></a>
</h1>
<h3 align="center" style="margin: 0; margin-top: 0;">
Unsloth is the first desktop app to run and train models.
</h3>

<p align="center">
  <a href="#-features">Features</a> •
  <a href="#-get-started">Quickstart</a> •
  <a href="#-free-notebooks">Notebooks</a> •
  <a href="https://unsloth.ai/docs">Documentation</a>
</p>

<p align="center">
  <a href="https://unsloth.ai/docs/desktop">
    <img height="400" alt="unsloth desktop" src="https://unsloth.ai/cgi/asset/unsloth_promo_rounded_DLzDCbBtPDWoZ1K2U7WZx.webp" />
  </a>
</p>

## ⚡ Get started
Download the native Unsloth Desktop app for your operating system:
<table>
  <tr>
    <td><b>Platform</b></td>
    <td><b>Link</b></td>
  </tr>
  <tr>
    <td><b>Windows (x64 and ARM64)</b></td>
    <td><a href='https://github.com/unslothai/unsloth/releases/latest/download/Unsloth-Desktop-Windows.exe'>Download</a></td>
  </tr>
  <tr>
    <td><b>macOS</b></td>
    <td><a href='https://github.com/unslothai/unsloth/releases/latest/download/Unsloth-Desktop-MacOS.dmg'>Download</a></td>
  </tr>
  <tr>
    <td><b>Linux / Ubuntu (deb)</b></td>
    <td><a href='https://github.com/unslothai/unsloth/releases/latest/download/Unsloth-Desktop-Ubuntu.deb'>Download</a></td>
  </tr>
  <tr>
    <td><b>Linux / Ubuntu (ARM64) (deb)</b></td>
    <td><a href='https://github.com/unslothai/unsloth/releases/latest/download/Unsloth-Desktop-Ubuntu-ARM64.deb'>Download</a></td>
  </tr>
  <tr>
    <td><b>Linux (AppImage)</b></td>
    <td><a href='https://github.com/unslothai/unsloth/releases/latest/download/Unsloth-Desktop-Linux.AppImage'>Download</a></td>
  </tr>
</table>

Download from [Unsloth](https://unsloth.ai/download) or [GitHub Releases](https://github.com/unslothai/unsloth/releases).

Or if you prefer to install manually:

#### macOS, Linux, WSL:
```bash
curl -fsSL https://unsloth.ai/install.sh | sh
```

#### Windows:
```powershell
irm https://unsloth.ai/install.ps1 | iex
```
#### Docker:

The [Unsloth Docker image](https://hub.docker.com/r/unsloth/unsloth) `unsloth/unsloth` is available on Docker. [Read guide.](https://unsloth.ai/docs/get-started/install/docker)

#### Homebrew:
```bash
brew install --cask unsloth
```

#### Winget (Windows):
```powershell
winget install --id UnslothAI.Unsloth -e
```
If endpoint protection blocks `irm ... | iex` on a managed PC, use winget.

#### Community:

- [Discord](https://discord.gg/unsloth)
- [𝕏 (Twitter)](https://x.com/UnslothAI)
- [Reddit](https://reddit.com/r/unsloth)

## ⭐ Features
Unsloth works on **Windows, Linux, WSL** and **macOS**. We support **Multi GPU setups, NVIDIA, AMD, Intel GPUs, CPUs** and the **Vulkan** backend.

### Run & Build with AI
* Run and train LLMs, MLX, GGUF, NVFP4, FP8, diffusion, decision, embedding, video and audio models: [Qwen4](https://unsloth.ai/docs/models/qwen4), [DeepSeek-V4.1](https://unsloth.ai/docs/models/deepseek-v4.1-flash), [Muse Glimmer 1.5](https://unsloth.ai/docs/models/muse-glimmer), [Qwen3.8-Flash-Next](https://unsloth.ai/docs/models/qwen3.8-next), [Qwen3.8-27B](https://unsloth.ai/docs/models/qwen3.8), [GLM-5.3-Flash](https://unsloth.ai/docs/models/glm-5.3-flash), [Gemma 4](https://unsloth.ai/docs/models/gemma-4), [Qwen-Image-2.1](https://unsloth.ai/docs/models/qwen-image-2.1), [MiniMax-H3](https://unsloth.ai/docs/models/minimax-h3), [FLUX 3](https://unsloth.ai/docs/models/flux-3).
* **Fast inference:** Custom kernels and automatic MoE/engram offloading for ultra fast Qwen4 (400 tok/s on an RTX 5090), DeepSeek-V4.1 inference.
* **Agents & Tools:** Use local models with [Claude Code](https://unsloth.ai/docs/basics/claude-code), [Codex](https://unsloth.ai/docs/basics/codex), and [MCP](https://unsloth.ai/docs/basics/mcp), including tool calling and code execution.
* **Browser & Computer use:** Have local LLMs [edit your desktop](https://unsloth.ai/docs/basics/computer-use), [Edit files & sites](https://unsloth.ai/docs/basics/browser-use), fill out forms, read PDFs
* **Sandboxing:** [Limit file access](https://unsloth.ai/docs/new/studio/sandboxing-in-unsloth) for commands your model runs.
* **Search & RAG:** Use private and unlimited web search, deep research, auto-compaction (rolling context window) and RAG.
* **Image and video:** Run and train [image](https://unsloth.ai/docs/basics/diffusion-image) and video diffusion or multimodal models
* **Remote & LAN:** Access your local models from any device on [LAN](https://unsloth.ai/docs/basics/lan) or remotely through secure [Cloudflare](https://unsloth.ai/docs/basics/how-to-serve-local-llms-anywhere-secure-remote-access-with-cloudflare-and-unsloth) HTTPS.
* **API:** Serve models through an [OpenAI compatible API](https://unsloth.ai/docs/basics/api). Connect your ChatGPT/Codex subscription, Claude and [cloud providers](https://unsloth.ai/docs/integrations/connections)

### Train & Deploy
* **Fine-tuning:** Train LLMs, diffusion, decision, TTS, and embedding models 2× faster with 70% less VRAM with [no accuracy loss](https://unsloth.ai/blog#training)
* **Complete support:** Supports [reinforcement learning](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide), LoRA, QLoRA, full fine tuning, pretraining, RL, GRPO, DPO, and FP8.
* **Export & Deploy:** [Export](https://unsloth.ai/docs/new/studio/export) or Deploy models including [GGUF](https://unsloth.ai/docs/basics/inference-and-deployment/saving-to-gguf), NVFP4, FP8 and more formats.
* **Datasets:** Build datasets from PDFs, CSVs, DOCX files, and more with [Data Recipes](https://unsloth.ai/docs/new/studio/data-recipe).
  
## 🚀 Unsloth Start

[Unsloth Start](https://unsloth.ai/docs/integrations/unsloth-start) connects [Claude Code](https://unsloth.ai/docs/basics/claude-code), [Codex](https://unsloth.ai/docs/basics/codex) and other agents to local models with one command.

```bash
unsloth start claude --model unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS
```

Use `unsloth start claude --lean` or `unsloth start codex --lean` for routine edits on a
model with a smaller context window. Claude Code starts with Bash, Read, Edit, and Write.
Codex lean mode requires Codex 0.147.0 or newer. It uses shorter instructions and
skips optional web search, image viewing, and agent delegation tools.

| Agent | Command |
| --- | --- |
| Claude Code | `unsloth start claude` |
| OpenAI Codex | `unsloth start codex` |
| Visual Studio Code | `unsloth start vscode` |
| DeepSeek Harness | `unsloth start dsh` |
| OpenCode | `unsloth start opencode` |
| Hermes Agent | `unsloth start hermes` |
| Pi | `unsloth start pi` |
| OpenClaw | `unsloth start openclaw` |

## 📥 Install
Unsloth can be used in three ways: **[Unsloth Desktop](https://unsloth.ai/download)**, the desktop app; **[Unsloth Studio](https://unsloth.ai/docs/new/studio/)**, the web UI; or **Unsloth Core**, the code based version.

### Unsloth Desktop (recommended)

<table>
  <tr>
    <td><b>Platform</b></td>
    <td><b>Link</b></td>
  </tr>
  <tr>
    <td><b>Windows (x64 and ARM64)</b></td>
    <td><a href='https://github.com/unslothai/unsloth/releases/latest/download/Unsloth-Desktop-Windows.exe'>Download</a></td>
  </tr>
  <tr>
    <td><b>macOS</b></td>
    <td><a href='https://github.com/unslothai/unsloth/releases/latest/download/Unsloth-Desktop-MacOS.dmg'>Download</a></td>
  </tr>
  <tr>
    <td><b>Linux / Ubuntu (deb)</b></td>
    <td><a href='https://github.com/unslothai/unsloth/releases/latest/download/Unsloth-Desktop-Ubuntu.deb'>Download</a></td>
  </tr>
  <tr>
    <td><b>Linux / Ubuntu (ARM64) (deb)</b></td>
    <td><a href='https://github.com/unslothai/unsloth/releases/latest/download/Unsloth-Desktop-Ubuntu-ARM64.deb'>Download</a></td>
  </tr>
  <tr>
    <td><b>Linux (AppImage)</b></td>
    <td><a href='https://github.com/unslothai/unsloth/releases/latest/download/Unsloth-Desktop-Linux.AppImage'>Download</a></td>
  </tr>
</table>

For Desktop's local HTTP port, enter it in Settings > General > Desktop app > Server port and restart the app, or set `UNSLOTH_DESKTOP_PORT=9000` in its launch environment, which takes precedence. Empty uses `8888`. Choose `1024–65515`. If the port is busy, Desktop tries the next 20. It rejects ranges with browser-restricted ports. This covers backend restarts after updates. `unsloth studio -p` and LAN use separate ports.

### Unsloth Studio (web UI)

#### macOS, Linux, WSL:
```bash
curl -fsSL https://unsloth.ai/install.sh | sh
```

#### Windows:
```powershell
irm https://unsloth.ai/install.ps1 | iex
```

#### Homebrew:
```bash
brew install --cask unsloth
```

#### Docker
Use our [Docker image](https://hub.docker.com/r/unsloth/unsloth) ```unsloth/unsloth```. On Linux and Mac, set up GPU access once with
```bash
curl -fsSL https://raw.githubusercontent.com/unslothai/unsloth/main/docker/install_nvidia_toolkit.sh -o install_nvidia_toolkit.sh && sudo -E bash install_nvidia_toolkit.sh
```
For Windows instructions and more information, read our [Unsloth Docker Guide](https://unsloth.ai/docs/get-started/install/docker).

**Linux / WSL (Bash):**
```bash
# for a public Cloudflare HTTPS link: use  -e UNSLOTH_STUDIO_SECURE=1  instead of -p 8000:8000, and  -p 127.0.0.1:8888:8888  instead of -p 8888:8888
docker run -d --name unsloth --gpus all --ipc=host \
  -p 8000:8000 -p 8888:8888 \
  -v "$PWD":/workspace/host \
  -v unsloth-workspace:/workspace \
  -v "$HOME/.cache/huggingface":/workspace/.cache/huggingface \
  -v unsloth-studio:/opt/unsloth-studio \
  unsloth/unsloth && docker logs -f unsloth
```
See [Docker docs](https://unsloth.ai/docs/get-started/install/docker) for more information. For notebooks only, use the `unsloth/unsloth:core` tag; all tags and options are on [Docker Hub](https://hub.docker.com/r/unsloth/unsloth).<br>For **AMD** there is a separate image: [`unsloth/unsloth-rocm`](https://hub.docker.com/r/unsloth/unsloth-rocm).

---

#### Launch
```bash
unsloth studio
```

#### HTTP Secure Deployment
```bash
unsloth studio --secure
```

#### Remote HTTPS & LAN Access
Server-side tools are on by default - so **be careful**! Keep your password safe, or use `--disable-tools` when exposing Unsloth.

**Global HTTPS Access**:
Creates a free Cloudflare link that serves Unsloth - you can access the link globally (even on your phone!)
```bash
unsloth studio --secure
```
`-H 0.0.0.0` and different ports also work:
```bash
unsloth studio -H 0.0.0.0 -p 8888
```
**LAN Access (home network)**: `Settings > API keys > LAN access`

For a **reverse proxy or custom domain**, run the proxy on the same machine as Desktop (e.g., Cloudflare Named Tunnel, nginx, or Caddy). Set a comma-separated list of allowed hostnames, then quit and reopen Desktop.
```bash
export UNSLOTH_STUDIO_PROXY_HOSTS=studio.example.com            # Linux: start Unsloth Desktop from this shell
launchctl setenv UNSLOTH_STUDIO_PROXY_HOSTS studio.example.com  # macOS
setx UNSLOTH_STUDIO_PROXY_HOSTS studio.example.com              # Windows
```
Forward the allowed hostname in `Host` or `X-Forwarded-Host`. In cloudflared, leave the HTTP Host Header override unset. Sign in with the password under `Settings > Remote access > Remote password`.

For **proxy sign-in**, set `UNSLOTH_STUDIO_TRUSTED_USER_HEADER` (for example `Remote-User`) and `UNSLOTH_STUDIO_TRUSTED_PROXY_SECRET` (a long random value shared only with the proxy). After authenticating the user, the proxy must **overwrite** both the identity header and `X-Unsloth-Proxy-Secret` with the verified username and shared secret. Only use a trusted identity provider that controls username assignment, including `unsloth` and the owner's sign-in alias.

Serve Studio over HTTPS and preserve the browser's `Sec-Fetch-Site` header. Only same-origin requests can use proxy sign-in. The web login page offers **Continue as _username_** for an existing active Studio account that has finished setup. Names match without regard to case. This does not create accounts or disable password sign-in.

For HTTPS with your own certificate, set both variables before `unsloth studio` (Docker or systemd). Either `--ssl-certfile` or `--ssl-keyfile` overrides both.
```bash
UNSLOTH_STUDIO_SSL_CERTFILE=/path/to/full-chain.pem \
UNSLOTH_STUDIO_SSL_KEYFILE=/path/to/private-key.pem \
unsloth studio
```

#### Password management & headless starts
Exposing Unsloth (`--secure`, `--cloudflare`, or a non-loopback `-H`) asks once at the terminal for a new admin password. Ctrl+C there aborts the launch rather than exposing the auto-generated one; set a password non-interactively instead, or use `-H 127.0.0.1` to stay off the network.

Headless starts:
```bash
UNSLOTH_STUDIO_PASSWORD='your-strong-password' unsloth studio --secure   # via env var
```
Reset your password:
```bash
unsloth studio reset-password
```
Remove a forgotten token limit password (`Settings > Account > Token limit`):
```bash
unsloth studio reset-token-limit-password
```

#### Developer, Nightly, Uninstall
To see developer, nightly and uninstallation etc. instructions, see [advanced installation](#-advanced-installation).

### Unsloth Core (code-based)
#### Linux, WSL:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv unsloth_env --python 3.13
source unsloth_env/bin/activate
uv pip install unsloth --torch-backend=auto
```
Without an NVIDIA or AMD GPU (for example, only Intel integrated graphics), use `uv pip install -U unsloth` instead. With `--torch-backend=auto`, uv finds no recent xformers there and silently installs Unsloth 2024.8.
On ARM64 (DGX Spark, DGX Station, WSL on RTX Spark), run `uv pip install torchao` before the last command: PyTorch's CUDA indexes have no torchao for ARM64, so uv would silently install Unsloth 2025.8.
#### Windows:
```powershell
winget install -e --id Python.Python.3.13
winget install --id=astral-sh.uv  -e
uv venv unsloth_env --python 3.13
.\unsloth_env\Scripts\activate
uv pip install torchao
uv pip install unsloth --torch-backend=auto
```
Install torchao first on Windows: `--torch-backend` looks for it only on the PyTorch index, which has no recent Windows torchao, so a one-step install silently resolves an old Unsloth. On x64 without an NVIDIA or AMD GPU, use `uv pip install -U unsloth` here too. On Windows ARM64 (RTX Spark), use [Unsloth Desktop](#unsloth-desktop-recommended), the [Unsloth Studio](#unsloth-studio-web-ui) install command for Windows, or [WSL](#linux-wsl) instead: uv finds no PyTorch with CUDA there and installs Unsloth 2024.8.

#### AMD, Intel, DGX Spark, Blackwell:
See our [Blackwell guide](https://unsloth.ai/docs/blog/fine-tuning-llms-with-blackwell-rtx-50-series-and-unsloth) and [DGX Spark guide](https://unsloth.ai/docs/blog/fine-tuning-llms-with-nvidia-dgx-spark-and-unsloth). <br>
To install Unsloth on **AMD** and **Intel** GPUs, follow our [AMD Guide](https://unsloth.ai/docs/basics/amd), [NPU Guide](https://unsloth.ai/docs/get-started/install/amd/amd-npu), and [Intel Guide](https://unsloth.ai/docs/get-started/install/intel).

## 📒 Free Notebooks

Train for free with our notebooks.
Read our [guide](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide). Add dataset, run, then deploy your trained model.

| Model | Free Notebooks | Performance | Memory use |
|-----------|---------|--------|----------|
| **Unsloth Studio**      | [▶️ Start for free](https://colab.research.google.com/github/unslothai/unsloth/blob/main/studio/Unsloth_Studio_Colab.ipynb)               |  |  |
| **Decision model (Qwen3.5-4B)**      | [▶️ Start for free](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Qwen3_5_(4B)-Decision.ipynb)               | 1.5x faster | 60% less |
| **Gemma 4 (E2B)**      | [▶️ Start for free](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Gemma4_(E2B)-Vision.ipynb)               | 1.5x faster | 50% less |
| **Qwen3.5 (4B)**      | [▶️ Start for free](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Qwen3_5_(4B)_Vision.ipynb)               | 1.5x faster | 60% less |
| **gpt-oss (20B)**      | [▶️ Start for free](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/gpt-oss-(20B)-Fine-tuning.ipynb)               | 2x faster | 70% less |
| **Qwen3.5 GSPO**      | [▶️ Start for free](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Qwen3_5_(4B)_Vision_GRPO.ipynb)               | 2x faster | 70% less |
| **gpt-oss (20B): GRPO**      | [▶️ Start for free](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/gpt-oss-(20B)-GRPO.ipynb)               | 2x faster | 80% less |
| **Qwen3: Advanced GRPO**      | [▶️ Start for free](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Qwen3_(4B)-GRPO.ipynb)               | 2x faster | 70% less |
| **embeddinggemma (300M)**    | [▶️ Start for free](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/EmbeddingGemma_(300M).ipynb)               | 2x faster | 20% less |
| **Llama 3.1 (8B) Alpaca**      | [▶️ Start for free](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Llama3.1_(8B)-Alpaca.ipynb)               | 2x faster | 70% less |
| **Llama 3.2 Conversational**      | [▶️ Start for free](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Llama3.2_(1B_and_3B)-Conversational.ipynb)               | 2x faster | 70% less |
| **Orpheus-TTS (3B)**     | [▶️ Start for free](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Orpheus_(3B)-TTS.ipynb)               | 1.5x faster | 50% less |

- See all our notebooks for: [Kaggle](https://github.com/unslothai/notebooks?tab=readme-ov-file#-kaggle-notebooks), [GRPO](https://unsloth.ai/docs/get-started/unsloth-notebooks#grpo-reasoning-rl-notebooks), [TTS](https://unsloth.ai/docs/get-started/unsloth-notebooks#text-to-speech-tts-notebooks), [embedding](https://unsloth.ai/docs/new/embedding-finetuning) & [Vision](https://unsloth.ai/docs/get-started/unsloth-notebooks#vision-multimodal-notebooks)
- See [all our models](https://unsloth.ai/docs/get-started/unsloth-model-catalog) and [all our notebooks](https://unsloth.ai/docs/get-started/unsloth-notebooks)
- See detailed documentation for Unsloth [here](https://unsloth.ai/docs)

## 📥 Advanced Installation
The below advanced instructions are for Unsloth Studio. For Unsloth Core advanced installation, [view our docs](https://unsloth.ai/docs/get-started/install/pip-install#advanced-pip-installation).

#### Developer / Nightly / Experimental installs: macOS, Linux, WSL:
The developer install builds from the `main` branch, which is the latest (nightly) source.
```bash
git clone https://github.com/unslothai/unsloth
cd unsloth
./install.sh --local
unsloth studio -p 8888
```
To install into an isolated location, set `UNSLOTH_STUDIO_HOME`:
```bash
UNSLOTH_STUDIO_HOME="$PWD/.studio" ./install.sh --local
UNSLOTH_STUDIO_HOME="$PWD/.studio" unsloth studio -p 8888
```
Then to update:
```bash
cd unsloth && git pull
./install.sh --local
unsloth studio -p 8888
```

#### Developer / Nightly / Experimental installs: Windows PowerShell:
The developer install builds from the `main` branch, which is the latest (nightly) source.
```powershell
git clone https://github.com/unslothai/unsloth.git
cd unsloth
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\install.ps1 --local
unsloth studio -p 8888
```
To install into an isolated location, set `UNSLOTH_STUDIO_HOME`:
```powershell
$env:UNSLOTH_STUDIO_HOME="$PWD\.studio"; .\install.ps1 --local
$env:UNSLOTH_STUDIO_HOME="$PWD\.studio"; unsloth studio -p 8888
```
Then to update:
```powershell
cd unsloth; git pull
.\install.ps1 --local
unsloth studio -p 8888
```

#### Advanced launch options

Installer options are environment variables. Set them in front of the install command, for example to skip PyTorch:
```bash
curl -fsSL https://unsloth.ai/install.sh | UNSLOTH_NO_TORCH=1 sh
```
```powershell
$env:UNSLOTH_NO_TORCH=1; irm https://unsloth.ai/install.ps1 | iex
```
In PowerShell, quote text values, e.g. `$env:UNSLOTH_STUDIO_HOME='C:\path'`.

| Variable | Effect |
| --- | --- |
| `UNSLOTH_NO_TORCH=1` | Skip PyTorch (light install, the default of the desktop app on Windows and Linux): GGUF models, images, speech and documents, plus MLX models on Apple Silicon. Training needs the full install. |
| `UNSLOTH_LLAMA_CPP_BACKEND=vulkan` | Pick the `llama.cpp` build for GGUF chat: `vulkan`, `cpu`, `cuda`, `rocm` or `auto`. PyTorch is chosen separately. |
| `UNSLOTH_RDNA4_VULKAN=1` | Use the Vulkan `llama.cpp` build on Linux AMD RDNA 4 GPUs (Radeon AI PRO R9700, RX 9000), which otherwise get the ROCm build. `=0` keeps ROCm on hosts with several of these GPUs too. |
| `UNSLOTH_PYTHON=3.12` | Pin the Python version. |
| `UNSLOTH_STUDIO_HOME=/abs/path` | Install to a custom location (`C:\path` on Windows). |
| `UNSLOTH_SKIP_AUTOSTART=1` | Skip the post-install prompt that starts Unsloth, for automated installs: `curl -fsSL https://unsloth.ai/install.sh \| UNSLOTH_SKIP_AUTOSTART=1 sh` or `$env:UNSLOTH_SKIP_AUTOSTART=1; irm https://unsloth.ai/install.ps1 \| iex`. |

Cap Unsloth's native CPU thread pools on high-core hosts at launch: `UNSLOTH_CPU_THREADS=8 unsloth studio -p 8888`.

<details>
<summary>More installer options: PyTorch index, uv cache, rollback, npm mirror, audio.cpp</summary>

| Variable | Local flag | Effect |
| --- | --- | --- |
| `UNSLOTH_TORCH_INDEX_FAMILY=cpu` | | Set the PyTorch index family, e.g. `cpu` or `rocm7.2`. |
| `UNSLOTH_TORCH_INDEX_URL=https://...` | | Use a full PyTorch index URL instead; it takes precedence over the family. |
| `UNSLOTH_ISOLATE_UV_CACHE=1` | `--isolated-uv-cache` | Keep the package cache under the Studio directory instead of reusing an existing uv cache. Slower first download; an explicit `UV_CACHE_DIR` still wins. |
| `UNSLOTH_INSTALL_NO_ROLLBACK=1` | `--no-rollback` | Discard the previous environment immediately on reinstall. Needs disk room for one environment instead of two, but a failed install cannot be undone. |
| `UNSLOTH_NPM_REGISTRY=https://...` | | Point the frontend build at a corporate npm mirror or proxy (`./install.sh --local`). |

Local flags go after `--local`, e.g. `./install.sh --local --no-rollback` or `.\install.ps1 --local --no-rollback`.

Setup also installs [audio.cpp](https://github.com/0xShug0/audio.cpp) (prebuilt by [unslothai/audio.cpp](https://github.com/unslothai/audio.cpp)) for the speech, music and speech-to-text models on the Audio page, in Voice settings and behind `/v1/audio/*`. It is optional and never blocks setup:
- `UNSLOTH_SKIP_AUDIO_CPP_INSTALL=1` skips it.
- `UNSLOTH_AUDIO_CPP_ACCELERATOR=cpu` (or `cuda`, `vulkan`, `metal`) picks the bundle instead of auto-detecting. On a host with both NVIDIA and AMD cards, `vulkan` runs voice on the AMD card.
- `AUDIOCPP_SERVER_PATH=/path/to/audiocpp_server` uses your own build.

</details>

#### NVIDIA and AMD GPUs in one machine:

Each engine picks its own GPU:
- PyTorch (training, image, video): one install drives one vendor, and the installer picks CUDA.
- llama.cpp (GGUF chat and vision): Settings > System and Engine > GGUF inference engine > Compute backend. Vulkan sees both cards; to pin a model to one, tick it under GPUs in the model's load settings. The ROCm build brings its own runtime: on Linux your user needs access to the GPU, usually through the `render` and `video` groups, and on Windows the HIP SDK is only needed if ROCm is not offered for your card.
- audio.cpp (speech, music, speech-to-text): the CUDA build on the NVIDIA card by default. Install with `UNSLOTH_AUDIO_CPP_ACCELERATOR=vulkan` to run it on the AMD card.

To move PyTorch to the AMD card (the NVIDIA card is then not used for it):
```bash
curl -fsSL https://unsloth.ai/install.sh | UNSLOTH_FORCE_ROCM_TORCH=1 sh
```
```powershell
$env:UNSLOTH_FORCE_ROCM_TORCH=1; irm https://unsloth.ai/install.ps1 | iex
```
In Unsloth Desktop, launch it with `UNSLOTH_FORCE_ROCM_TORCH=1` set, then use Settings > General > Repair installation.

If Compute backend is on Automatic, this also moves llama.cpp to ROCm. The installer remembers `UNSLOTH_FORCE_ROCM_TORCH=1` across updates and reinstalls: to return to CUDA, run the installer or the repair again with `UNSLOTH_FORCE_ROCM_TORCH=0`.

ROCm also reads `CUDA_VISIBLE_DEVICES` when `HIP_VISIBLE_DEVICES` is unset, so `CUDA_VISIBLE_DEVICES=""` hides the AMD cards too. Pick AMD cards with `HIP_VISIBLE_DEVICES` or `ROCR_VISIBLE_DEVICES`.

#### Uninstall

**MacOS, WSL, Linux:** `curl -fsSL https://raw.githubusercontent.com/unslothai/unsloth/main/scripts/uninstall.sh | sh`

**Windows (PowerShell):** `irm https://raw.githubusercontent.com/unslothai/unsloth/main/scripts/uninstall.ps1 | iex`

For more info, [see our docs](https://unsloth.ai/docs/new/studio/install#uninstall).

#### Deleting model files

You can delete old model files either from the bin icon in model search or by removing the relevant cached model folder from the default Hugging Face cache directory. By default, HF uses:

**MacOS, Linux, WSL:** `~/.cache/huggingface/hub/`

**Windows:** `%USERPROFILE%\.cache\huggingface\hub\`

## 💚 Community and Links
| Type                                                                                                                                      | Links                                                                          |
| ----------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------ |
| <img width="16" src="https://cdn.prod.website-files.com/6257adef93867e50d84d30e2/66e3d80db9971f10a9757c99_Symbol.svg" />  **Discord**                       | [Join Discord server](https://discord.com/invite/unsloth)                          |
| <img width="15" src="https://redditinc.com/hs-fs/hubfs/Reddit%20Inc/Brand/Reddit_Logo.png" />  **r/unsloth Reddit**                       | [Join Reddit community](https://reddit.com/r/unsloth)                          |
| 📚 **Documentation & Wiki**                                                                                                               | [Read Our Docs](https://unsloth.ai/docs)                                       |
| <img width="13" src="https://upload.wikimedia.org/wikipedia/commons/0/09/X_(formerly_Twitter)_logo_late_2025.svg" />  **Twitter (aka X)** | [Follow us on X](https://twitter.com/unslothai)                                |
| 🔮 **Our Models**                                                                                                                         | [Unsloth Catalog](https://unsloth.ai/docs/get-started/unsloth-model-catalog)   |
| ✍️ **Blog**                                                                                                                               | [Read our Blogs](https://unsloth.ai/blog)                                      |

### Citation

You can cite the Unsloth repo as follows:
```bibtex
@software{unsloth,
  author = {Daniel Han, Michael Han and Unsloth team},
  title = {Unsloth},
  url = {https://github.com/unslothai/unsloth},
  year = {2023}
}
```
If you trained a model with 🦥Unsloth, you can use this cool sticker!   <img src="https://raw.githubusercontent.com/unslothai/unsloth/main/images/made%20with%20unsloth.png" width="200" align="center" />

### License
Unsloth uses a dual-licensing model of Apache 2.0 and AGPL-3.0. The core Unsloth package remains licensed under **[Apache 2.0](https://github.com/unslothai/unsloth?tab=Apache-2.0-1-ov-file)**, while Unsloth Desktop and Unsloth Studio UI are licensed under the open-source license **[AGPL-3.0](https://github.com/unslothai/unsloth?tab=AGPL-3.0-2-ov-file)**.

This structure helps support ongoing Unsloth development while keeping the project open source and enabling the broader ecosystem to continue growing.

### Thank You to
Thank you to everyone who has contributed to or used Unsloth. Also thanks to the libraries [llama.cpp](https://github.com/ggml-org/llama.cpp), [Hugging Face](https://github.com/huggingface/transformers), [TRL](https://github.com/huggingface/trl) and [diffusers](https://github.com/huggingface/diffusers), [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp), [audio.cpp](https://github.com/0xShug0/audio.cpp), [assistant-ui](https://github.com/assistant-ui/assistant-ui), the PyTorch and [Torch AO](https://github.com/unslothai/unsloth/pull/3391) teams, and NVIDIA for [NeMo DataDesigner](https://github.com/NVIDIA-NeMo/DataDesigner) and their contributions.
