# AutoGen Multi-Agent Patterns — Course Demos

Hands-on, **live-demo-ready** examples of [Microsoft **AutoGen**](https://microsoft.github.io/autogen/)
for the AI Agents course (frameworks section).

This is the **AutoGen** companion to the CrewAI demos. Where the CrewAI repo
shows *pipeline shapes* (sequential, parallel, hierarchical), these examples lean
into what **AutoGen** is especially good at: **conversational teams with
data-driven control flow** — agents that take turns, a model that decides who
speaks next, first-class tool use, and a human who drops into the team like any
other agent.

Each pattern lives in its own numbered folder and is a small, runnable program
you can read top-to-bottom. We use **AutoGen v0.4+** (the modern `agentchat`
API) and **OpenAI** for inference. A local
**[Ollama](https://ollama.com)** fallback is also supported (`LLM_PROVIDER=ollama`).

## Patterns

| #  | Pattern        | Folder            | The AutoGen idea it shows                                         |
|----|----------------|-------------------|-------------------------------------------------------------------|
| 01 | **Round-Robin** | [`01_round_robin`](01_round_robin) | Two agents take turns (writer ⇄ critic) until a **termination condition** is met — a reflection loop whose length is data-driven, not hard-coded. |
| 02 | **Selector**   | [`02_selector`](02_selector) | A **selector model picks who speaks next** each turn, routing by each agent's `description`. Dynamic control flow with no hand-written routing. |
| 03 | **Tools**      | [`03_tools`](03_tools) | An `AssistantAgent` calls **Python functions as tools**, plans its own call sequence, and answers grounded in the results. |
| 04 | **Human-in-the-Loop** | [`04_human_in_the_loop`](04_human_in_the_loop) | A **`UserProxyAgent`** puts a person in the team — the run pauses for your input and *you* decide when it's done. |

Together they tell one story: in AutoGen everything is a **team** running the
same `team.run_stream(...)` loop — what changes is *who the participants are* and
*what stops the loop*.

---

## Setup (do this once)

1. **Install Python dependencies** (this repo uses [uv](https://docs.astral.sh/uv/)):
   ```bash
   uv sync
   ```
2. **Add your OpenAI credentials.** Copy the template and drop in your key — the
   demos load `.env` automatically:
   ```bash
   cp .env.example .env
   # then edit .env:
   #   OPENAI_API_KEY=<your-openai-key>
   ```
   (Prefer not to use a file? `export OPENAI_API_KEY=...` in your shell works
   too — real environment variables take precedence over `.env`.)

   The demos default to `gpt-4o-mini` — a fast, inexpensive model that handles
   tool-calling and speaker-selection well. Pick a different one with
   `OPENAI_MODEL=...` (e.g. `gpt-4o`).

> **Quick check before a live demo:** `echo $OPENAI_API_KEY` should print your key.
> Do one warm-up run before class so the first response isn't waiting on a cold
> start.

### Offline / local fallback (optional)

Prefer a local model with no network? Set `LLM_PROVIDER=ollama`:

```bash
# one-time: install Ollama (https://ollama.com) and pull a model
ollama pull llama3.2

# then run any demo against it
LLM_PROVIDER=ollama uv run python 01_round_robin/reflection_team.py
```

Override the local model/host with `OLLAMA_MODEL` / `OLLAMA_BASE_URL`. Note:
examples 02-04 rely on **tool/function calling** — use a local model that
supports it (e.g. `llama3.2`).

---

## Running the demos (live)

**Always run from the repo root.** Each demo prints labelled, colour-coded
banners, and AutoGen's `Console` streams every agent message as it's produced —
so an audience can follow the conversation turn by turn.

```bash
# 01 — Round-robin reflection loop (writer ⇄ critic until APPROVE)
uv run python 01_round_robin/reflection_team.py
uv run python 01_round_robin/reflection_team.py "Why remote teams need async communication"

# 02 — Selector: an LLM routes a support request across specialists
uv run python 02_selector/support_desk.py
uv run python 02_selector/support_desk.py "The upgrade button does nothing and I was overcharged"

# 03 — Tools: an analyst agent calls functions, then answers
uv run python 03_tools/research_agent.py
uv run python 03_tools/research_agent.py "Is NVDA more expensive than GOOGL, and by how much?"

# 04 — Human-in-the-loop: you review a tagline (AUTO=1 for a hands-off dry run)
uv run python 04_human_in_the_loop/approval_team.py
AUTO=1 uv run python 04_human_in_the_loop/approval_team.py
```

Each folder's `README.md` has the full walkthrough, the "point at this line"
talking points, and a contrast with the other patterns.

### Knobs (environment variables)

| Variable          | Default                                  | Effect                                                       |
|-------------------|------------------------------------------|--------------------------------------------------------------|
| `OPENAI_MODEL`    | `gpt-4o-mini`                            | Swap the model for every demo.                               |
| `LLM_PROVIDER`    | `openai`                                 | Set to `ollama` for the local fallback.                      |
| `AUTO=1`          | off                                      | (04 only) replay scripted human replies instead of prompting.|

---

## Repo layout

```
autogen-example/
├── README.md                 # you are here
├── shared/
│   ├── llm.py                # OpenAI model client (Ollama fallback), reused by every demo
│   └── banners.py            # terminal banner helpers (presentation only)
├── 01_round_robin/           # Round-robin reflection loop
│   ├── README.md             # pattern explanation + demo script
│   └── reflection_team.py
├── 02_selector/              # Selector (an LLM picks the next speaker)
│   ├── README.md
│   └── support_desk.py
├── 03_tools/                 # Tool-using agent
│   ├── README.md
│   └── research_agent.py
└── 04_human_in_the_loop/     # Human-in-the-loop (UserProxyAgent)
    ├── README.md
    └── approval_team.py
```

## How AutoGen is structured (one slide's worth)

AutoGen v0.4+ is layered. These demos use the top layer:

- **`autogen-agentchat`** — the conversational layer: `AssistantAgent`,
  `UserProxyAgent`, teams (`RoundRobinGroupChat`, `SelectorGroupChat`),
  termination conditions, and the `Console` UI. *(This is what you import here.)*
- **`autogen-ext`** — integrations: model clients like
  `OpenAIChatCompletionClient` (which talks to OpenAI), tools, code executors.
- **`autogen-core`** — the low-level async message-passing runtime underneath.

## Troubleshooting

- **`OPENAI_API_KEY must be set`:** export it (see Setup),
  or switch to the local fallback with `LLM_PROVIDER=ollama`.
- **`401` / auth error:** your `OPENAI_API_KEY` is wrong or expired.
- **A tool/selector demo misbehaves on a small model:** function-calling quality
  varies by model. Stick with the default `gpt-4o-mini`, or try `OPENAI_MODEL=gpt-4o`.
- **Ollama fallback — `Connection refused`:** Ollama isn't running. Start it
  (`ollama serve`) and confirm with `curl http://localhost:11434/api/tags`.
- **Ollama fallback — tools don't fire:** pick a tool-calling model (e.g.
  `OLLAMA_MODEL=llama3.2`).
