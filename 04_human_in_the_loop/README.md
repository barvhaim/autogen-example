# 04 — Human-in-the-Loop (you are one of the agents)

> Sometimes *you* should decide when the work is done. AutoGen's
> `UserProxyAgent` is an agent backed by a human: on its turn, the team pauses
> and asks you for input.

```
task ─▶ [Writer] ─▶ [You] ─▶ [Writer] ─▶ [You] ─▶ … ─▶ you say APPROVE
                      ▲                                     │
                      └──── you type feedback each turn ─────┘
```

## The demo: approve a tagline

Same shape as **01's reflection loop** — Writer drafts, a reviewer reacts, the
Writer revises — except here **the reviewer is you**:

| Agent  | Backed by | Does                                            |
|--------|-----------|-------------------------------------------------|
| Writer | the model | Drafts/revises a one-line marketing tagline      |
| You    | a human   | Type feedback each turn — or `APPROVE` to ship   |

The Writer never decides it's finished. **You** do, by typing a line containing
`APPROVE`.

---

## ▶️ Run the live demo

> One-time setup (`uv sync` + OpenAI key) is in the [top-level README](../README.md).

```bash
uv run python 04_human_in_the_loop/approval_team.py
```

When it's your turn the run **pauses** and prompts you:

```
your feedback (or 'APPROVE' to ship) ▶ punchier, mention the outdoors
```

Type feedback and press Enter; the Writer revises. Type `APPROVE` when you're
happy. **Bring your own brief:**

```bash
uv run python 04_human_in_the_loop/approval_team.py "Slogan for a budget productivity app"
```

### Demo knobs

| Variable | Default | Effect                                                        |
|----------|---------|---------------------------------------------------------------|
| `AUTO=1` | off     | Don't prompt — replay scripted replies (hands-off dry run/CI). |

```bash
# Hands-off run that needs no typing (good for a rehearsal or a sanity check):
AUTO=1 uv run python 04_human_in_the_loop/approval_team.py
```

---

## Where the "human" actually lives

Two things make this human-in-the-loop — point at them while presenting:

1. **`UserProxyAgent("You", input_func=…)`** — an agent whose response comes from
   a human. The `input_func` is how it collects your reply; by default that's
   the console `input()`. (Swap in a web-socket or Slack reader and the same team
   runs behind a UI.)
2. **It's in the participant list like any other agent.** The team blocks on your
   turn until you respond — no special control flow:

   ```python
   you = UserProxyAgent("You", input_func=ask)
   team = RoundRobinGroupChat([writer, you], termination_condition=...)
   ```

## 🆚 The contrast to teach: 01 vs 04

| | **01 Round-Robin** | **04 Human-in-the-Loop** |
|---|---|---|
| Reviewer | a Critic **agent** | **you**, a human |
| Who says "done" | the Critic's `APPROVE` | **your** `APPROVE` |
| Loop wiring | `RoundRobinGroupChat([writer, critic])` | `RoundRobinGroupChat([writer, you])` |

Swapping a human in is a **one-line change** — replace the critic agent with a
`UserProxyAgent`. That's the lesson: a person is just another participant.

## Talking points for class

- **Oversight where it matters.** High-stakes or subjective output (brand voice,
  legal, money) often shouldn't be auto-approved. HITL puts a person on the
  critical path without rebuilding the system.
- **`input_func` is the integration seam.** Console today, a chat UI or approval
  queue tomorrow — the team code doesn't change.
- **Failure mode: blocking.** A human turn halts the run and can't be saved/
  resumed mid-wait — fine for short interactions, not for long-running jobs.
  (Segue: `max_turns` to pause-and-resume between runs, async approval queues.)
- **Tie it back:** 01 (agent critic), 02 (model router), 03 (tools), 04 (human) —
  all the same `team.run_stream(...)` loop with different participants and stop
  conditions. That uniformity *is* AutoGen's design.
