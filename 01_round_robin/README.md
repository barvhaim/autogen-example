# 01 — Round-Robin (a reflection loop)

> Two agents share one conversation and take strict turns, refining the work
> each round — until a **quality bar** is met, not a fixed number of steps.

```
task ─▶ [Writer] ─▶ [Critic] ─▶ [Writer] ─▶ [Critic] ─▶ … ─▶ APPROVE
          ▲___________________________________________│
                   they alternate until good enough
```

## The demo: a writer ⇄ critic reflection loop

We turn a one-line **topic** into a polished **LinkedIn post** — but instead of
a one-shot draft, a Critic reviews each draft and the Writer revises, round
after round, until the Critic approves:

| Agent  | Does                                                            |
|--------|-----------------------------------------------------------------|
| Writer | Drafts the post; on feedback, outputs a full revised version    |
| Critic | Gives 2-4 concrete fixes — or replies just `APPROVE` when done   |

The number of rounds is **not** in our code. The loop runs until the Critic is
satisfied (or a safety cap trips).

---

## ▶️ Run the live demo

> One-time setup (`uv sync` + OpenAI key) is in the [top-level README](../README.md).

**Run from the repo root.** AutoGen's `Console` streams every message as it's
produced, so the room watches the draft → critique → revise loop happen live.

```bash
uv run python 01_round_robin/reflection_team.py
```

**Use a topic from the audience:**

```bash
uv run python 01_round_robin/reflection_team.py "Why remote teams need async communication"
```

---

## Where the "loop" actually lives

Two things make this a round-robin reflection loop — point at these lines:

1. **`RoundRobinGroupChat([writer, critic])`** — the two agents alternate turns
   and **share the same conversation history**, so the Writer literally sees the
   Critic's feedback as the next message and revises against it.
2. **The termination condition** — this is the heart of the pattern:

   ```python
   termination = TextMentionTermination("APPROVE") | MaxMessageTermination(8)
   ```

   The loop ends when the Critic says **`APPROVE`** (success) **or** the message
   cap trips (a seatbelt). The `|` means *whichever fires first*. When the run
   ends, `result.stop_reason` tells you which one it was.

## What makes this an *AutoGen* strength

- **Data-driven control flow.** The loop length depends on the *content*, not a
  hard-coded step count. A fixed pipeline can't say "keep going until it's good."
- **Termination conditions are composable objects.** `TextMentionTermination`,
  `MaxMessageTermination`, `TextMentionTermination(...) | ...` — you build the
  stopping rule from small pieces and combine them with `|` (or) and `&` (and).
- **Streaming-first.** `Console(team.run_stream(...))` shows every turn as it
  happens — ideal for a live demo, and the same stream is what a UI would consume.

## Talking points for class

- **Reflection beats one-shot.** A critic loop catches weak hooks, bloat, and
  missing takeaways that a single generation misses — at the cost of more calls.
- **The stop condition is a design decision.** Stop on a keyword? A score? A max
  cost? AutoGen makes that an explicit, swappable object rather than a `for` loop.
- **Failure mode: the critic never approves.** Without the `MaxMessageTermination`
  seatbelt, a hard-to-please critic loops forever (and burns tokens). Always pair
  a content-based stop with a hard cap. (Segue: budgets, max-turns, cost control.)
