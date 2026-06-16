# 03 — Tools (an agent that calls functions)

> Give an agent ordinary Python functions as **tools**. The model decides which
> to call and with what arguments; AutoGen runs them and feeds results back.

```
task ─▶ [Agent] ──"I need data"──▶ calls get_stock_price("AAPL")
            ▲                              │
            └──── tool result ─────────────┘
          …the model may call several tools, then writes the answer
```

## The demo: a financial-analyst agent

One agent, three tools. Ask it to compare two stocks and it plans its own
sequence of calls — no script from us:

| Tool                  | Does                                              |
|-----------------------|---------------------------------------------------|
| `get_stock_price(t)`  | current price for a ticker                         |
| `get_company_news(t)` | one recent headline for a ticker                   |
| `calculate(expr)`     | arithmetic the model shouldn't eyeball             |

For the default question it calls `get_stock_price("AAPL")`, then
`get_stock_price("MSFT")`, then `calculate("(438.10-224.50)/224.50*100")`, then
news for each — and only then writes the answer.

> The data is **faked** so the demo runs offline with no API keys. In real code,
> the tool bodies would hit a real API — the AutoGen wiring is identical.

---

## ▶️ Run the live demo

> One-time setup (`uv sync` + OpenAI key) is in the [top-level README](../README.md).

```bash
uv run python 03_tools/research_agent.py
```

**Ask your own question:**

```bash
uv run python 03_tools/research_agent.py "Is NVDA more expensive than GOOGL, and by how much?"
```

You'll see the run stream as **`ToolCallRequestEvent`** (the model asking to call
a tool, with the arguments it chose) → **`ToolCallExecutionEvent`** (the result)
→ a final **`TextMessage`** (the answer). That request/execution pair is the
whole pattern, on screen.

---

## Where the "tool use" actually lives

Three things make this the tools pattern — point at them while presenting:

1. **`tools=[get_stock_price, get_company_news, calculate]`** — you hand the
   functions to the agent. Their **name, type hints, and docstring** are what the
   model sees to decide when to call each and what arguments to pass. Those
   docstrings are effectively the tool's prompt — write them well.
2. **`max_tool_iterations=6`** — lets the agent call tools *repeatedly* in one
   run (price, price, calculate, news…) before answering. The default is `1`,
   which stops after a single tool round — too few for a multi-step question.
3. **`reflect_on_tool_use=True`** — after the tools finish, the agent makes one
   more model call to turn raw tool output into a written, grounded answer.

```python
agent = AssistantAgent(
    name="Analyst",
    model_client=model_client,
    tools=[get_stock_price, get_company_news, calculate],
    max_tool_iterations=6,      # loop tools until the question is answered
    reflect_on_tool_use=True,   # then summarise the results in prose
    system_message="... base every number on a tool result ...",
)
```

## What makes this an *AutoGen* strength

- **Tools are just functions.** No schema boilerplate — AutoGen reads the
  signature and docstring and builds the tool spec for you.
- **The model plans the calls.** You don't write "first price, then calculate."
  The model sequences the calls from the task, and you can watch it via the
  streamed tool events.
- **Grounding via reflection.** `reflect_on_tool_use` keeps the final answer tied
  to real tool output instead of the model's guesses.

## Talking points for class

- **This is what makes an "agent" agentic.** A plain LLM can only talk; tools let
  it *act* — fetch data, run code, call APIs — and then reason over what it got.
- **Docstrings are prompts.** The model picks tools by their description. Sloppy
  docstrings cause wrong-tool / wrong-argument calls.
- **`max_tool_iterations` is a budget.** Too low and the agent can't finish a
  multi-step task; unbounded and a confused model can loop. It's the tool-calling
  cousin of example 01's message cap.
- **Failure mode: bad arguments / hallucinated tools.** A model may call a tool
  with wrong args, or "describe" a call as text instead of making it (more common
  on smaller models). Validate inside the tool and return a helpful error string —
  the agent can read it and retry. (Our `calculate` rejects non-math input.)
