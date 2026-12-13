import type { Chapter } from './types';

/** Part 0 — absolute beginners (EN), kept short on purpose. */
export const PART0_EN: Chapter[] = [
  {
    id: 'start-welcome',
    ep: '00a',
    title: 'Welcome',
    summary: 'Hand-write a modern dense LLM from scratch, then map alignment, serving, and frontier structures.',
    script: '',
    partId: 'start',
    estimatedMinutes: 5,
    markdown: `## Idea

This course follows one direct path from zero to frontier-shaped code: build the token and embedding tables, run next-token pretraining, hand-write a modern dense decoder, align it, speed up serving, and finish with MoE and MLA primers. All code lives in [github.com/chaxus/arche](https://github.com/chaxus/arche), with roughly 2,000 lines of PyTorch in \`arche/\` paired with standalone scripts in \`chapters/\`.

| Stage | What you build and verify |
| --- | --- |
| 0 Start | Set up Python and understand how LLMs, tool calling, and specialist small models fit together |
| 1 Tables, train, and trunk | Implement byte BPE, embeddings, pretraining, and every Llama 3.2 dense brick, then check logits against Hugging Face |
| 2 Align | Steer the base next-token model with SFT and DPO |
| 3 Serve faster | Add KV cache, long-context RoPE scaling, Int8 quantization, continuous batching, Paged KV, and CUDA Graphs |
| 4 Frontier | Implement Mixtral-style MoE, DeepSeek-style MLA, checkpoints, and sharded loading |

By the end you have runnable first-principles code and a clear map into production serving engines, large-scale trainers, and multimodal stacks.

## Why Llama 3.2 ~1B instead of another model

Llama 3.2 ~1B (16 layers, 2048 width, 32 query heads sharing 8 KV heads) hits the sweet spot between modern architecture, clean defaults, and laptop-friendly size (roughly 2.5 GB in FP16). It uses the standard modern dense stack: byte BPE, pre-RMSNorm, RoPE with long-context scaling, GQA, SwiGLU, and bias-free linear layers.

| Alternative | Why not as the Day-1 trunk | How arche handles it |
| --- | --- | --- |
| GPT-2 | 2019 stack missing modern RoPE, RMSNorm, GQA, and SwiGLU | Replaced by Llama 3.2 as the modern dense baseline |
| 7B / 8B and larger | 16 GB+ weights make local loading and layer alignment slow on a laptop | Keeps the same bricks at ~1B scale |
| DeepSeek / Mixtral | Adds MoE routing and MLA KV compression on Day 1, hiding the core decoder | Covered in Part 4 (\`arche/moe.py\`, \`arche/mla.py\`) after the dense trunk |
| Gemma 2 / 3 | Carries family-specific patches (soft-capping, four RMSNorms per layer, alternating sliding windows) | Kept out of the trunk so the core recipe stays general |
| Qwen 2.5 (0.5B / 1.5B) | Nearly isomorphic to Llama 3 except for QKV biases | Once you write Llama 3.2, adapting Qwen is a small diff |

## How to work through the course

The core path needs no GPU. Every conceptual script runs on CPU, and key chapters include interactive playgrounds on the right. Only the four scripts that load official Llama 3.2 weights require a Hugging Face login; everything else runs offline.

Follow the left sidebar in order, mark chapters read locally as you finish them, press \`⌘K\` or \`Ctrl K\` to jump anywhere, and use \`Alt + ←/→\` to step between chapters.

## Next

Continue to [What an LLM does](/start-llm-idea/) for the next-token loop, tool calling with MCP, and how industry models divide the work.
`,
  },
  {
    id: 'start-llm-idea',
    ep: '00b',
    title: 'What an LLM does',
    summary: 'Next-token prediction, tool calling with MCP, specialist small models, and the wider AI model map.',
    script: '',
    partId: 'start',
    estimatedMinutes: 8,
    markdown: `## Idea

Traditional programming relies on explicit rules written by hand (such as \`if age < 18: child = True\`), which breaks down on open-ended language tasks. Machine learning flips the approach: feed examples to a model, measure how far its prediction is from the answer with a **loss function**, and use **backpropagation** to nudge internal floats (weights) toward smaller loss. Teams also hold out a separate test set to verify the model learned real patterns instead of memorizing training examples (overfitting).

A neural network is built from simple units that multiply inputs by weights, sum them, and apply a smooth activation function. Predicting house prices outputs 1 number; a large language model uses the same mechanism, except its final layer scores all 128,256 candidate tokens (logits), picks one, appends it to the prompt, and repeats.

<figure style="overflow-x:auto;margin:1.25em 0">
<svg viewBox="0 0 760 124" style="width:100%;min-width:600px;height:auto;display:block" role="img" aria-label="Next-token inference loop">
  <defs>
    <marker id="arr-en-1" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--arche-teal)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family)" font-size="13" fill="var(--ran-color-text)" text-anchor="middle">
    <rect x="8" y="20" width="96" height="44" rx="8" fill="var(--arche-paper-deep)" stroke="var(--ran-color-border)" />
    <text x="56" y="47">Text</text>
    <rect x="132" y="20" width="116" height="44" rx="8" fill="var(--arche-paper-deep)" stroke="var(--ran-color-border)" />
    <text x="190" y="47">Tokens</text>
    <rect x="276" y="20" width="142" height="44" rx="8" fill="var(--arche-paper-deep)" stroke="var(--ran-color-border)" />
    <text x="347" y="47">Embeddings</text>
    <rect x="446" y="20" width="142" height="44" rx="8" fill="var(--arche-paper-deep)" stroke="var(--ran-color-border)" />
    <text x="517" y="47">Transformer</text>
    <rect x="616" y="20" width="136" height="44" rx="8" fill="color-mix(in srgb, var(--arche-teal) 14%, var(--arche-paper))" stroke="var(--arche-teal)" />
    <text x="684" y="47">Logits → Next</text>
  </g>
  <g fill="none" stroke="var(--arche-teal)" stroke-width="1.6" marker-end="url(#arr-en-1)">
    <path d="M104 42h24" />
    <path d="M248 42h24" />
    <path d="M418 42h24" />
    <path d="M588 42h24" />
    <path d="M684 64v32c0 8-6 12-14 12H70c-8 0-14-4-14-12V68" />
  </g>
  <text x="380" y="102" font-family="var(--ran-font-family)" font-size="12" fill="var(--ran-color-text-secondary)" text-anchor="middle">Append the chosen token to the prompt and run the next step</text>
</svg>
</figure>

Weights are not opaque magic files; they are floats shaped by billions of next-token updates. Right after tokenization and embeddings, [Pretrain](/pretrain/) shows that loss drop and weight update loop in real code.

## Tool calling and MCP: the host acts, the model only emits text

A common point of confusion is how a next-token model browses the web, reads files, or queries a database. **The model never runs an external action itself.** Tool calling is a two-party loop between the model and the outer host program.

<figure style="overflow-x:auto;margin:1.25em 0">
<svg viewBox="0 0 780 148" style="width:100%;min-width:620px;height:auto;display:block" role="img" aria-label="Tool calling and MCP loop">
  <defs>
    <marker id="arr-en-2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--arche-teal)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family)" font-size="13" fill="var(--ran-color-text)" text-anchor="middle">
    <rect x="8" y="24" width="164" height="52" rx="8" fill="var(--arche-paper-deep)" stroke="var(--ran-color-border)" />
    <text x="90" y="47">Language Model</text>
    <text x="90" y="64" font-size="11" fill="var(--ran-color-text-secondary)">Reads and writes tokens</text>
    <rect x="304" y="24" width="172" height="52" rx="8" fill="color-mix(in srgb, var(--arche-teal) 14%, var(--arche-paper))" stroke="var(--arche-teal)" />
    <text x="390" y="47">Host App (MCP Client)</text>
    <text x="390" y="64" font-size="11" fill="var(--ran-color-text-secondary)">Parses and runs tools</text>
    <rect x="608" y="24" width="164" height="52" rx="8" fill="var(--arche-paper-deep)" stroke="var(--ran-color-border)" />
    <text x="690" y="47">Tools (MCP Server)</text>
    <text x="690" y="64" font-size="11" fill="var(--ran-color-text-secondary)">GitHub / DB / Browser</text>
  </g>
  <g fill="none" stroke="var(--arche-teal)" stroke-width="1.6" marker-end="url(#arr-en-2)">
    <path d="M172 42h128" />
    <path d="M476 42h128" />
    <path d="M604 60h-124" />
    <path d="M300 60h-124" />
  </g>
  <g font-family="var(--ran-font-family)" font-size="11.5" fill="var(--ran-color-text-secondary)" text-anchor="middle">
    <text x="238" y="34">1. Emit tool_call</text>
    <text x="542" y="34">2. Call via MCP</text>
    <text x="542" y="78">3. Return result</text>
    <text x="238" y="78">4. Append context</text>
  </g>
  <text x="390" y="122" font-family="var(--ran-font-family)" font-size="12" fill="var(--ran-color-text-secondary)" text-anchor="middle">The model does not speak MCP; the host translates MCP schemas and results into text tokens</text>
</svg>
</figure>

Before generation starts, the host writes each tool's name, purpose, and JSON parameter schema into the system prompt. When a question needs live data, a tool-trained model emits a structured JSON call and stops. The host parses that JSON, runs the actual API or command, appends the result as text, and calls the model again so it can finish the answer.

**MCP (Model Context Protocol)** acts as a USB-C connector for tools. It standardizes how a host (MCP Client) discovers and invokes external servers (GitHub, Postgres, browsers, filesystems) so every app does not need bespoke glue code for every tool.

## Why production stacks put small specialist models in front

Calling a 70B+ LLM for every routing or safety decision is slow and expensive. Production systems place compact specialist models (tens of megabytes to 0.6B parameters, running in 5 to 30 ms on CPU) ahead of the main LLM.

| Specialist model | Job | Examples and size |
| --- | --- | --- |
| Intent router / classifier | Route queries across billing, coding, search, or chat pipelines | DeBERTa-v3, ModernBERT (80M–300M) |
| Safety guardrail | Catch prompt injection, jailbreaks, and policy violations | Llama Guard, Prompt Guard (86M–1B) |
| Retrieval embedding | Encode text into vectors for millisecond RAG recall | BGE, E5, Qwen3-Embedding (100M–600M) |
| Cross-encoder reranker | Score query-document pairs 0 to 1 with higher precision than dot products | BGE-Reranker, mxbai-rerank (270M–560M) |
| Fact check and extraction | Verify answers against sources (NLI) or extract PII and entities | DeBERTa-NLI, GLiNER (100M–400M) |

These models use the same Transformer backbone with a different head and objective. Classifiers replace the 128K-way \`lm_head\` with a tiny \`nn.Linear(D, K)\` layer; retrieval models use contrastive learning to pull relevant pairs together. In practice, teams often use **knowledge distillation**: label tens of thousands of examples with a frontier LLM, then train a 100M–0.5B student that keeps over 95% of the accuracy at a fraction of the latency and cost.

## Beyond text LLMs: the wider industry model map

Across production systems, AI models fall into six broad families, with the text decoder you build in \`arche\` sitting at the center.

| Family | Typical tasks | Representative architectures or models |
| --- | --- | --- |
| General and reasoning LLMs | Chat, writing, coding, summarization, multi-step reasoning, agent planning | Llama 3, Qwen, DeepSeek-R1, Claude, Gemini |
| Fast code completion (FIM) | Sub-100ms inline Tab completion from prefix and suffix context | 1B–7B Fill-in-the-Middle models |
| Discriminative, retrieval, reward | Routing, guardrails, RAG recall and reranking, RLHF reward models and judges | ModernBERT, BGE, Rerankers, Reward Models |
| Multimodal and speech | Vision, OCR, GUI agents; voice activity detection (VAD), ASR, and TTS | Vision encoder + LLM, Silero VAD (~2 MB), Whisper |
| Visual and audio generation | Text-to-image, editing, video generation, music and audio synthesis | Diffusion / Flow Matching (Flux, Veo, Sora) |
| RecSys, science, and robotics | Feed/ad ranking, fraud detection, protein and weather modeling, robot control (VLA) | XGBoost / two-tower RecSys, AlphaFold, VLA models |

General LLMs, code completion, specialist classifiers, multimodal models, and robotics VLA all reuse the core Transformer bricks you will write from scratch next.

## Next

Continue to [Set up your computer](/start-setup/) to prepare Python and run the setup check.
`,
  },
  {
    id: 'start-setup',
    ep: '00c',
    title: 'Set up your computer',
    summary: 'Set up an isolated Python 3.10+ environment with uv (recommended) or stdlib venv, then verify with ep00.',
    script: 'chapters/00-start/ep00_check_setup.py',
    partId: 'start',
    estimatedMinutes: 15,
    markdown: `## Idea

Every lab script runs locally in Python, and the core path only needs a regular laptop CPU with no GPU required. Setting up a clean environment once ensures later errors come from model code rather than missing packages or version conflicts.

By default, Python installs packages globally, so two projects can overwrite each other. The standard practice is to give each repository its own isolated virtual environment (\`.venv\`), paired with \`pyproject.toml\` for declared dependencies and a lockfile for exact versions; deleting \`.venv\` resets everything cleanly.

If you come from another ecosystem, the mapping is direct:

| Ecosystem | Manifest | Lockfile | Isolation / cache |
| --- | --- | --- | --- |
| Python (\`uv\`) | \`pyproject.toml\` | \`uv.lock\` | \`.venv/\` |
| JavaScript / TS | \`package.json\` | \`package-lock.json\` / \`pnpm-lock.yaml\` | \`node_modules/\` |
| Go | \`go.mod\` | \`go.sum\` | \`GOMODCACHE\` (version-isolated per module) |
| Rust | \`Cargo.toml\` | \`Cargo.lock\` | \`target/\` (plus shared Cargo source cache) |

The modern industry standard is **\`uv\`** (by Astral, written in Rust). One tool replaces \`pyenv\`, \`venv\`, and \`pip\`—it installs a matching Python version if needed, creates \`.venv\`, and installs everything declared in \`pyproject.toml\` in seconds. If you prefer not to install an extra tool, Python's built-in \`venv + pip\` works as a zero-install fallback.

This course keeps dependencies minimal with five packages:

| Package | Role in this course |
| --- | --- |
| \`torch\` | Tensors and autograd for every handwritten brick |
| \`tiktoken\` | Byte-level BPE experiments |
| \`transformers\` | Used later to load official Llama 3.2 for logits alignment |
| \`huggingface_hub\` | Downloads official tokenizer and weights when needed |
| \`pytest\` | Runs the unit test suite under \`tests/\` |

## Run

### Option 1: \`uv\` (recommended, modern standard)

Install \`uv\` once on your machine. You will not need to manage Python versions manually or remember to activate \`.venv\` in every new terminal.

macOS / Linux:

\`\`\`bash
curl -LsSf https://astral.sh/uv/install.sh | sh
\`\`\`

Windows PowerShell:

\`\`\`powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
\`\`\`

Then clone the repository, sync dependencies, and run the check (without \`git\`, download the ZIP from GitHub and open a terminal in the unzipped folder):

\`\`\`bash
# 1. Clone the repository and enter it
git clone https://github.com/chaxus/arche.git && cd arche

# 2. Provision Python 3.10+, create .venv, and install dependencies from pyproject.toml
uv sync --extra dev

# 3. Run the setup check inside the managed environment
uv run python chapters/00-start/ep00_check_setup.py
\`\`\`

### Option 2: Built-in \`venv + pip\` (zero-install fallback)

If you already have Python 3.10+ installed (\`python3 --version\`) and prefer the standard library:

\`\`\`bash
git clone https://github.com/chaxus/arche.git && cd arche
python3 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\\.venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
python chapters/00-start/ep00_check_setup.py
\`\`\`

With Option 2, re-run the activation command whenever you open a new terminal (you should see \`(.venv)\` in the prompt). With Option 1, just prefix commands with \`uv run\`.

### Verify the check output

With either option, an output ending in \`OK\` confirms your setup is ready:

\`\`\`text
arche setup check
  repo root     = .../arche
  Python        = 3.12.x (.../.venv/bin/python)
  torch import  = ok (2.x.x)

OK — continue to Part 0 on the site, then ep01_overview.py
\`\`\`

## Fix

If \`uv: command not found\` appears right after installation, open a new terminal window (or reload your shell profile with \`source ~/.zshrc\` / \`source ~/.bashrc\`).

With \`venv + pip\`, \`No module named torch\` almost always means you opened a fresh terminal without activating \`.venv\`, or \`pip install\` stopped partway through. Confirm \`(.venv)\` is shown in your prompt and re-run \`pip install -r requirements.txt\`. On Windows PowerShell, if \`Activate.ps1\` is blocked by execution policy, run \`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned\` once.

On slow networks, set \`export UV_DEFAULT_INDEX=<mirror-url>\` (or pass \`-i <mirror-url>\` to \`pip\`), and set \`HF_ENDPOINT\` later if Hugging Face downloads stall.

## Next

Continue to [Terminal basics](/start-terminal/) to review the few shell commands and traceback habits you need.
`,
  },
  {
    id: 'start-terminal',
    ep: '00d',
    title: 'Terminal basics',
    summary: 'Six everyday shell habits for beginners, reading Python tracebacks bottom-up, and running your first test.',
    script: 'chapters/00-start/ep00_check_setup.py',
    partId: 'start',
    estimatedMinutes: 8,
    markdown: `## Idea

If you already use the command line every day, skip straight to the next chapter. If this is your first time in a terminal, think of it as **typing instead of clicking folders and Run buttons**. On macOS it is called Terminal, on Windows it is PowerShell, and in VS Code or Cursor you can open the built-in terminal with \`Ctrl + \\\`\`.

Most early lab failures come from being in the wrong folder or mistyping a path, not from misunderstanding the model. Six small habits cover almost everything you need in this course:

| Goal | Command or key | What it does |
| --- | --- | --- |
| Check where you are | \`pwd\` | Prints the current path (confirm it ends with \`arche\`) |
| List files here | \`ls\` | Shows files and folders in the current directory |
| Enter a folder | \`cd arche\` | Moves into the \`arche\` directory |
| Go up one folder | \`cd ..\` | Steps back one level if you entered the wrong folder |
| Autocomplete a path | Press \`Tab\` | Type \`chapters/01\` then press \`Tab\` to avoid typos |
| Stop a running command | Press \`Ctrl + C\` | Safely cancels a stuck or noisy script |

## How to read a Python traceback

A wall of red error text looks intimidating at first, but Python tracebacks follow one simple rule: **read from the bottom up**. Here is a common example:

\`\`\`text
Traceback (most recent call last):
  File ".../arche/chapters/01-inference/ep01_overview.py", line 12, in <module>
    from arche.config import llama32_1b
ModuleNotFoundError: No module named 'torch'
\`\`\`

Read it in three steps:

1. **Start at the last line:** \`ModuleNotFoundError: No module named 'torch'\` is the actual cause (usually forgetting \`uv run\` or leaving \`.venv\` inactive).
2. **Check the file and line right above it:** \`ep01_overview.py, line 12\` points to the exact file and line that failed.
3. **If the message is unfamiliar:** copy the last 3 to 5 lines when searching or asking for help, not just "it errored."

## Run

Practice the three commands you will use throughout the course: verify your folder, run a chapter script, and run a unit test.

\`\`\`bash
# 1. Confirm you are in the arche root (ls should show arche, chapters, tests)
pwd
ls

# 2. Run Chapter 1 to print the Llama 3.2 ~1B config
uv run python chapters/01-inference/ep01_overview.py

# 3. Run your first unit test and look for "passed"
uv run pytest tests/test_config.py -q
\`\`\`

If you chose Option 2 (\`venv + pip\`) in the previous chapter, activate \`.venv\` first and omit the \`uv run \` prefix. Throughout the course, \`pytest\` is how you confirm each handwritten module matches the expected behavior.

## Fix

If you see \`can't open file ... No such file or directory\`, your terminal is not inside the \`arche\` root folder. Run \`pwd\` and \`ls\` to check whether \`chapters\` is visible, and \`cd\` into \`arche\` if not.

Avoid typing long paths by hand: type the first few letters and press \`Tab\` to complete them. Press the \`↑\` (Up arrow) key to recall and edit your previous command instead of retyping it.

## Next

Continue to [How to read a chapter script](/start-reading-code/) to see how \`arche/\` library code and \`chapters/\` lab scripts fit together.
`,
  },
  {
    id: 'start-reading-code',
    ep: '00e',
    title: 'How to read a chapter script',
    summary: 'Tell arche/ from chapters/, skim any script with five landmarks, and read tensor shapes.',
    script: 'chapters/00-start/ep00_check_setup.py',
    partId: 'start',
    estimatedMinutes: 6,
    markdown: `## Idea

On day one you learn by **running scripts, watching outputs, and locating key lines**, not by memorizing Python syntax.

Only three folders matter day to day: \`arche/\` holds the reusable model bricks (such as \`norms.py\` and \`rope.py\`), \`chapters/\` holds the standalone lab scripts you run, and \`tests/\` holds automated checks. In the **Code** panel on the right, the **Library** tab shows \`arche/\` and **Lab script** shows \`chapters/\`.

## Five landmarks to skim any script

Open any chapter script (such as \`ep00_check_setup.py\` on the right). Instead of reading every line in detail, scan five landmarks in order:

| Landmark | In the code on the right | What it tells you |
| --- | --- | --- |
| Top \`"""..."""\` | Lines 1–8 | What the script demonstrates and the exact command to run it |
| \`import ...\` | Lines 10–13 | Which external libraries or \`arche/\` bricks it pulls in |
| \`def main():\` | Line 18 | The main experiment logic where tensors actually flow |
| \`print(...)\` | Lines 19–37 | The shapes, numbers, or pass messages printed to your terminal |
| \`if __name__ == "__main__":\` | Lines 40–41 | Standard Python entry point: runs \`main()\` only when executed directly |

## Meet the most common output: tensor shape

Starting in Part 1, almost every script prints a 3-number tuple such as \`(2, 8, 2048)\`. That is a **tensor shape**, and in a language model the three axes usually mean: how many examples run together (\`batch\`), how many tokens are in each sequence (\`seq\`), and how many floats represent each token (\`dim\`).

Whenever a piece of code feels dense, check how the shape changes from input to output before worrying about the math.

## Next

Continue to [Map of the journey](/start-map/) for the full five-stage path and when official weights are needed.
`,
  },
  {
    id: 'start-map',
    ep: '00f',
    title: 'Map of the journey',
    summary: 'The five-stage path on one page, why pretraining comes early, and when Hugging Face login is needed.',
    script: '',
    partId: 'start',
    estimatedMinutes: 5,
    markdown: `## Idea

Keep this five-stage map in mind before diving into Part 1:

<figure style="overflow-x:auto;margin:1.25em 0">
<svg viewBox="0 0 760 88" style="width:100%;min-width:600px;height:auto;display:block" role="img" aria-label="Five stages of arche">
  <defs>
    <marker id="arr-map-en" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--arche-teal)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family)" font-size="13" fill="var(--ran-color-text)" text-anchor="middle">
    <rect x="8" y="20" width="104" height="46" rx="8" fill="var(--arche-paper-deep)" stroke="var(--ran-color-border)" />
    <text x="60" y="48">0 Start</text>
    <rect x="140" y="20" width="152" height="46" rx="8" fill="color-mix(in srgb, var(--arche-teal) 14%, var(--arche-paper))" stroke="var(--arche-teal)" />
    <text x="216" y="48">1 Tables &amp; Trunk</text>
    <rect x="320" y="20" width="116" height="46" rx="8" fill="var(--arche-paper-deep)" stroke="var(--ran-color-border)" />
    <text x="378" y="48">2 Align</text>
    <rect x="464" y="20" width="124" height="46" rx="8" fill="var(--arche-paper-deep)" stroke="var(--ran-color-border)" />
    <text x="526" y="48">3 Serve Faster</text>
    <rect x="616" y="20" width="136" height="46" rx="8" fill="var(--arche-paper-deep)" stroke="var(--ran-color-border)" />
    <text x="684" y="48">4 MoE &amp; MLA</text>
  </g>
  <g fill="none" stroke="var(--arche-teal)" stroke-width="1.6" marker-end="url(#arr-map-en)">
    <path d="M112 43h24" />
    <path d="M292 43h24" />
    <path d="M436 43h24" />
    <path d="M588 43h24" />
  </g>
</svg>
</figure>

This course introduces **pretraining** early in Part 1, right after tokenization and embeddings. Seeing how next-token errors rewrite weights first makes every later brick (RMSNorm, RoPE, GQA, SwiGLU, and the full Llama 3.2 ~1B stack) fit into a clear picture.

## How a modern LLM is trained end to end

Zooming out across industry, turning raw text into a helpful chat or reasoning assistant follows three major phases and seven core steps:

<figure style="overflow-x:auto;margin:1.25em 0">
<svg viewBox="0 0 760 140" style="width:100%;min-width:600px;height:auto;display:block" role="img" aria-label="Modern LLM training pipeline">
  <defs>
    <marker id="arr-train-en" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--arche-teal)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family)" font-size="12.5" fill="var(--ran-color-text)" text-anchor="middle">
    <rect x="8" y="16" width="224" height="84" rx="10" fill="var(--arche-paper-deep)" stroke="var(--ran-color-border)" />
    <text x="120" y="38" font-weight="600">Phase 1: Pre-training</text>
    <text x="120" y="59" font-size="11.5" fill="var(--ran-color-text-secondary)">1. Clean data &amp; Byte BPE</text>
    <text x="120" y="76" font-size="11.5" fill="var(--ran-color-text-secondary)">2. Next-token · 3. Mid-train &amp; RoPE</text>
    <text x="120" y="118" font-size="11.5" fill="var(--ran-color-text-secondary)">Base Model (90%+ of compute)</text>
    <rect x="268" y="16" width="244" height="84" rx="10" fill="color-mix(in srgb, var(--arche-teal) 14%, var(--arche-paper))" stroke="var(--arche-teal)" />
    <text x="390" y="38" font-weight="600">Phase 2: Post-training</text>
    <text x="390" y="59" font-size="11.5" fill="var(--ran-color-text-secondary)">4. SFT chat &amp; tool calling</text>
    <text x="390" y="76" font-size="11.5" fill="var(--ran-color-text-secondary)">5. DPO/RLHF · 6. RLVR/GRPO</text>
    <text x="390" y="118" font-size="11.5" fill="var(--ran-color-text-secondary)">Chat / Reasoning Assistant</text>
    <rect x="548" y="16" width="204" height="84" rx="10" fill="var(--arche-paper-deep)" stroke="var(--ran-color-border)" />
    <text x="650" y="38" font-weight="600">Phase 3: Compress &amp; Serve</text>
    <text x="650" y="59" font-size="11.5" fill="var(--ran-color-text-secondary)">7. Distillation &amp; Quantization</text>
    <text x="650" y="76" font-size="11.5" fill="var(--ran-color-text-secondary)">KV Cache / PagedAttention</text>
    <text x="650" y="118" font-size="11.5" fill="var(--ran-color-text-secondary)">Fast, low-cost deployment</text>
  </g>
  <g fill="none" stroke="var(--arche-teal)" stroke-width="1.6" marker-end="url(#arr-train-en)">
    <path d="M232 58h32" />
    <path d="M512 58h32" />
  </g>
</svg>
</figure>

| Training step | Core goal | Where it lives in arche |
| --- | --- | --- |
| Data &amp; tokenizer | Deduplicate and filter corpora; train byte BPE | Part 1 (Tokenizer &amp; Pretrain data) |
| Main pre-training | Predict next token via cross-entropy to pack knowledge into weights | Part 1 (Pretrain &amp; Dense trunk) |
| Mid-training &amp; long context | Anneal LR on high-quality math/code; extend context via RoPE scaling | Parts 1 &amp; 3 (Pretrain scale &amp; RoPE scaling) |
| Supervised fine-tuning (SFT) | Teach chat structure, instruction following, and \`tool_call\` syntax | Part 2 (SFT / DPO) |
| Preference alignment (DPO / RLHF) | Contrast chosen vs rejected answers for safety and helpfulness | Part 2 (SFT / DPO) |
| Verifiable RL (RLVR / GRPO) | Reward objective pass/fail on math and code tests to unlock deep reasoning | Parts 2 &amp; 4 frontier map |
| Distillation &amp; quantization | Distill big models into small ones; FP8/INT8 + KV cache &amp; paging | Part 3 (Serve faster) |

## Offline scripts vs official Hugging Face weights

You do not need an account or large downloads to get started. Out of 25 chapter scripts, 21 run completely offline on CPU:

| Scope | Scripts | Hugging Face login needed? | Notes |
| --- | --- | --- | --- |
| Core bricks, training, serving, MoE/MLA | 21 | No | Runs offline on CPU, including teach-BPE and all handwritten modules |
| Official Llama 3.2 loading and alignment | 4 | Yes (accept Meta license) | \`ep02_tokenizer\`, \`ep10_load_weights\`, \`ep11_generate\`, \`ep21_hf_align\` (~2.5 GB download) |

If you prefer to skip downloading official weights for now, you can still run every conceptual script and the full non-integration test suite.

## Next

You are ready to start Part 1: [Overview](/overview/).
`,
  },
];
