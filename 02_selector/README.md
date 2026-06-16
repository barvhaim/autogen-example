# 02 — Selector (an LLM picks the next speaker)

> No fixed turn order. Before every turn, a **selector model** reads the whole
> conversation and each agent's description, and decides who should speak next.

```
                     ┌─────────────────────────────┐
request ─▶ [ Selector LLM ] ──picks who speaks next──┤
                     │                               │
                     ▼      ▼        ▼        ▼       │
                [Triage][Billing][Technical][Manager]│
                     └──────── all share one chat ◀──┘
```

## The demo: a support desk that routes itself

One customer message — often with **several issues mixed together** — is handled
by a team of specialists. We write **no routing logic**. The selector reads each
agent's `description` and sends the conversation where it needs to go:

| Agent     | `description` the selector routes on                    |
|-----------|---------------------------------------------------------|
| Triage    | Classifies the request, names which specialists it needs |
| Billing   | Charges, double-charges, refunds (up to $50), plans      |
| Technical | Bugs, crashes, errors, broken features                   |
| Manager   | Approves escalations / refunds over policy               |

The default request is deliberately a *combo* — "I was charged twice **and** the
app crashes" — so you can watch it route to Billing, then Technical, then
escalate a refund to the Manager, and back. **A different request takes a
different route**, with no code change.

---

## ▶️ Run the live demo

> One-time setup (`uv sync` + OpenAI key) is in the [top-level README](../README.md).

```bash
uv run python 02_selector/support_desk.py
```

**Use a request from the audience:**

```bash
uv run python 02_selector/support_desk.py "I want to upgrade to the annual plan but the upgrade button does nothing"
```

Each `---------- TextMessage (X) ----------` banner names the agent the selector
**just chose** for that turn. Run the combo request and a single-issue request
back to back — the routes differ.

---

## Where the "routing" actually lives

Three things make this a selector team — point at them while presenting:

1. **`SelectorGroupChat(agents, model_client=…)`** — a model chooses the next
   speaker each turn, instead of a fixed rotation.
2. **Each agent's `description=…`** — *this is what the selector reads to route.*
   In a `RoundRobinGroupChat` the description is cosmetic; here it's load-bearing.
   Write descriptions like routing hints.
3. **`selector_prompt`** — the instructions the selector model follows when it
   picks. We keep it lean (overloading it makes routing worse).

```python
team = SelectorGroupChat(
    agents,
    model_client=model_client,         # the model that picks the next speaker
    termination_condition=termination,
    selector_prompt=selector_prompt,   # how to pick
    selector_func=open_with_triage,    # optional hard override (see below)
)
```

### LLM routing *and* hard rules, together

The selector model is probabilistic — sometimes it skips Triage and jumps to a
specialist. When you need determinism, a **`selector_func`** runs first and can
force a speaker (return a name) or defer to the model (return `None`):

```python
def open_with_triage(messages):
    if len(messages) <= 1:   # only the user's message so far → turn one
        return "Triage"      # force Triage to open
    return None              # every later turn: let the selector model decide
```

This is the best of both: deterministic where it matters, LLM-driven everywhere
else.

## 🆚 The contrast to teach: 01 Round-Robin vs 02 Selector

| | **01 Round-Robin** | **02 Selector** |
|---|---|---|
| Turn order | fixed rotation we set | chosen by a model, each turn |
| Who decides | **you**, in the participant list | the **selector model** |
| Agent `description` | cosmetic | **load-bearing** (routing key) |
| Good for | a known back-and-forth (writer⇄critic) | dispatch when the path depends on input |

## Talking points for class

- **Routing is the decision, and it's an LLM's.** Same idea as CrewAI's
  hierarchical manager, but here it's a dedicated *selector* model whose only job
  is "who speaks next" — separate from the agents doing the work.
- **Descriptions are an API.** The selector only knows an agent by its
  `description`. Vague descriptions → bad routing. This is a real prompt-design
  lever, not boilerplate.
- **Determinism on tap.** `selector_func` lets you pin the turns you care about
  and leave the rest to the model — you don't have to choose all-LLM or all-rules.
- **Failure mode: misroute & ping-pong.** A model can route to the wrong agent or
  bounce two agents back and forth. That's why we keep a `MaxMessageTermination`
  cap. (Segue: candidate filtering, better descriptions, structured handoffs.)
