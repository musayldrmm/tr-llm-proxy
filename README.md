# tr-llm-proxy

**English** · [Türkçe](README.tr.md)

A tiny local proxy that lets you talk to a local LLM **in Turkish** while the model
actually works **in English** — which many smaller open models do noticeably better.

```
your coding agent  ──►  tr-llm-proxy (:8090)  ──►  your model server (:8080, OpenAI API)
                        TR → EN on the way in
                        EN → TR on the way out (code kept verbatim)
```

- You write Turkish. Your prompt is translated to English before the model sees it.
- The model answers in English. The answer is translated back to Turkish before your
  agent shows it — but **code blocks, inline code, commands, flags, file paths, URLs,
  numbers and `CONSTANTS` are left exactly as the model wrote them**, so nothing in your
  project gets mangled by translation.
- Translation runs on the **CPU** (CTranslate2 + NLLB-200). It does not touch your GPU
  or your model's VRAM, speed, or context length.

It speaks two API front-ends, so almost any agent works unchanged:

| Front-end | Endpoint | Works with |
| --- | --- | --- |
| OpenAI | `POST /v1/chat/completions` | Goose, OpenCode, Cline, aider, Continue, … |
| Anthropic | `POST /v1/messages` | Claude Code |

Your model server only needs to speak the **OpenAI** API (llama.cpp's `llama-server`,
vLLM, LM Studio, Ollama, …). For Claude Code, the proxy converts Anthropic ⇄ OpenAI
for you.

> **Direction:** this build is Turkish ⇄ English only. The language pair is set by
> `SRC_LANG` / `TGT_LANG` (NLLB codes); Turkish detection in `mt.py` is tuned for Turkish.

## Install

Needs Python 3.9+ and about 2.5 GB of disk for the translation model.

```bash
git clone https://github.com/USER/tr-llm-proxy.git
cd tr-llm-proxy
./scripts/setup.sh          # venv + deps + downloads the NLLB-600M model into ./models
```

## Run

Point `UPSTREAM` at your running OpenAI-compatible model server, then start the proxy:

```bash
UPSTREAM=http://127.0.0.1:8080 PROXY_PORT=8090 ./scripts/start.sh
```

On startup it loads the model and prints `translation proxy ready`.

## Point your agent at it

**Goose / OpenCode / Cline / aider / Continue** — set the model's *base URL* to the proxy:

```
http://127.0.0.1:8090/v1
```

**Claude Code** — point it at the proxy as its Anthropic endpoint:

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8090
export ANTHROPIC_API_KEY=dummy        # any non-empty value; your local server ignores it
claude
```

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `UPSTREAM` | `http://127.0.0.1:8080` | OpenAI-compatible base URL of your model server |
| `PROXY_PORT` | `8090` | port the proxy listens on |
| `NLLB_DIR` | `./models/nllb-600M-ct2` | CTranslate2 translation-model folder |
| `SRC_LANG` | `tur_Latn` | your language (NLLB code) |
| `TGT_LANG` | `eng_Latn` | the model's language (NLLB code) |
| `NLLB_THREADS` | `6` | CPU threads for translation |

## How code is protected

On the way back (EN → TR) the proxy never translates:

- fenced code blocks (```` ``` ````) and inline `` `code` ``
- shell flags (`--verbose`, `-rf`), file paths (`/home/...`, `./src/x`), filenames
  (`stats.py`, `config.json`), URLs, and `ALL_CAPS` constants
- numbers and version strings

Each protected span is masked out, the surrounding prose is translated one sentence at a
time, then the spans are restored verbatim. English or code typed on the way *in* is
detected and passed through untranslated.

## Limitations

- **Reasoning models + `max_tokens`.** With a "thinking" model, a too-small `max_tokens`
  can be spent entirely on reasoning, leaving an empty answer. Give it a realistic budget
  (Claude Code already does). Not a translation issue.
- **Tool calling (Claude Code).** Anthropic ⇄ OpenAI conversion covers text, system
  prompts, streaming and tool calls; tool *arguments* are passed through untranslated
  (as they must be). Very exotic content-block shapes are best-effort.
- **Niche jargon.** NLLB is a general translator; rare technical terms (e.g. certificate
  "pinning") may translate loosely. Code is never affected, only prose.
- Translation adds latency on the CPU — a few seconds for a long answer.

## License

Code: **MIT** (see [LICENSE](LICENSE)).

The translation model is **not** included and **not** redistributed by this repo —
`scripts/download-model.sh` fetches [NLLB-200 distilled 600M](https://huggingface.co/facebook/nllb-200-distilled-600M)
from its original host. **NLLB-200 is licensed CC-BY-NC 4.0 (non-commercial).** Using
this proxy with that model is fine for personal and research use; for commercial use,
swap in a translation model whose license permits it (set `NLLB_DIR` / `SRC_LANG` /
`TGT_LANG` accordingly).
