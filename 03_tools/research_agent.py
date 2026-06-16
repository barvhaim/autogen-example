"""Tools pattern — an agent that calls functions, not just talks.

    task ─▶ [Agent] ──"I need data"──▶ calls get_stock_price("AAPL")
                ▲                              │
                └──── tool result ────────────┘
              …agent may call several tools, then writes the answer

An `AssistantAgent` becomes far more useful when you give it **tools** — plain
Python functions it can call. The model doesn't run the function; it decides
*which* tool to call and *with what arguments*, AutoGen runs it, feeds the result
back, and the model continues. With `reflect_on_tool_use=True`, the agent then
writes a natural-language answer grounded in what the tools returned.

Here a financial-analyst agent has three tools:

    • get_stock_price(ticker)        — current price
    • get_company_news(ticker)       — recent headlines
    • calculate(expression)          — arithmetic the model shouldn't eyeball

Ask it "Compare Apple and Microsoft and tell me which dipped more this week" and
it will call get_stock_price twice, maybe get_company_news, maybe calculate the
percentage drop — then summarise. WE never script that sequence; the model plans
its own tool calls from the task.

Two things make this the tools pattern — point at them in class:

    1. tools=[get_stock_price, get_company_news, calculate]  -> the functions
       are handed to the agent; their signatures + docstrings tell the model
       what each does and what arguments it takes.
    2. reflect_on_tool_use=True  -> after the tools return, the agent makes one
       more model call to turn raw tool output into a written answer.

Run it (see 03_tools/README.md for full instructions):

    uv run python 03_tools/research_agent.py
    uv run python 03_tools/research_agent.py "Your own question here"
"""

import asyncio
import sys
from pathlib import Path

# Make the repo root importable so `shared` resolves no matter where you run from.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.base import TaskResult
from autogen_agentchat.messages import (
    BaseChatMessage,
    ToolCallExecutionEvent,
    ToolCallRequestEvent,
)

from shared.banners import BLUE, BOLD, CYAN, DIM, GREEN, MAGENTA, RESET, YELLOW, banner
from shared.llm import get_model_client

DEFAULT_QUESTION = (
    "Compare Apple and Microsoft stock right now. Which is more expensive, "
    "and by what percentage? Mention one recent headline for each."
)

# ── The tools ─────────────────────────────────────────────────────────────
# These are ordinary Python functions. The agent reads each one's NAME, type
# HINTS, and DOCSTRING to decide when to call it and how — so write those
# carefully; they are effectively the tool's prompt. (The data here is faked so
# the demo runs offline with no API keys; swap in a real API in your own code.)

# A tiny fake "market" so the demo is deterministic and needs no network.
_PRICES = {"AAPL": 224.50, "MSFT": 438.10, "GOOGL": 178.30, "NVDA": 126.40}
_NEWS = {
    "AAPL": "Apple unveils on-device AI features at its developer conference.",
    "MSFT": "Microsoft expands Copilot across its enterprise product line.",
    "GOOGL": "Google reports strong cloud growth in its latest quarter.",
    "NVDA": "Nvidia announces its next-generation data-center GPU.",
}


def get_stock_price(ticker: str) -> str:
    """Return the current share price (USD) for a stock ticker, e.g. 'AAPL'."""
    ticker = ticker.upper()
    if ticker not in _PRICES:
        return f"Unknown ticker '{ticker}'. Known: {', '.join(_PRICES)}."
    return f"{ticker} is trading at ${_PRICES[ticker]:.2f}."


def get_company_news(ticker: str) -> str:
    """Return one recent headline for a stock ticker, e.g. 'MSFT'."""
    ticker = ticker.upper()
    if ticker not in _NEWS:
        return f"No news for '{ticker}'. Known: {', '.join(_NEWS)}."
    return f"{ticker} headline: {_NEWS[ticker]}"


def calculate(expression: str) -> str:
    """Evaluate a simple arithmetic expression, e.g. '(438.10-224.50)/224.50*100'.

    Use this for any percentage or ratio rather than computing it yourself.
    """
    allowed = set("0123456789.+-*/() ")
    if not set(expression) <= allowed:
        return "Refusing to evaluate: only numbers and + - * / ( ) are allowed."
    try:
        return f"{expression} = {eval(expression):.4g}"  # noqa: S307 — input is filtered above
    except Exception as exc:  # noqa: BLE001 — surface any math error to the model
        return f"Could not evaluate '{expression}': {exc}"


def build_agent(model_client) -> AssistantAgent:
    return AssistantAgent(
        name="Analyst",
        model_client=model_client,
        tools=[get_stock_price, get_company_news, calculate],
        # Let the agent call tools repeatedly in one run — fetch AAPL, then MSFT,
        # then calculate the gap, then news — before it answers. The default is
        # 1, which stops after a single tool round; this question needs several.
        max_tool_iterations=6,
        # After the tools are done, make one more model call so the agent answers
        # in prose grounded in the tool results — not just raw tool output.
        reflect_on_tool_use=True,
        system_message=(
            "You are a concise financial analyst. Use your tools to fetch live "
            "prices and news rather than guessing, and use the calculate tool "
            "for any arithmetic. Base every number in your answer on a tool "
            "result. Finish with a one-line bottom line."
        ),
    )


async def run_colorized(agent: AssistantAgent, task: str) -> TaskResult:
    """Stream the run like Console() does, but colour each item by its kind.

    A drop-in replacement for `await Console(agent.run_stream(...))`. With a
    single agent, colouring by speaker isn't interesting — the story here is the
    tool-call lifecycle, so we tint by item type instead: the model's tool
    REQUEST in yellow, the tool RESULT in blue, and the final prose answer in
    cyan, so the audience can watch request → execution → answer happen live.
    """
    result: TaskResult | None = None
    async for item in agent.run_stream(task=task):
        if isinstance(item, TaskResult):
            result = item
            continue
        if isinstance(item, ToolCallRequestEvent):
            color, label = YELLOW, f"{item.source} → tool call"
        elif isinstance(item, ToolCallExecutionEvent):
            color, label = BLUE, f"{item.source} ← tool result"
        elif isinstance(item, BaseChatMessage):
            color, label = CYAN, item.source
        else:
            color, label = DIM, item.source
        print(f"\n{color}{BOLD}---------- {label} ----------{RESET}")
        print(f"{color}{item.to_text()}{RESET}")
    assert result is not None, "stream ended without a TaskResult"
    return result


async def main() -> None:
    question = " ".join(sys.argv[1:]).strip() or DEFAULT_QUESTION

    banner("  TOOL-USING AGENT  (the model calls functions, then answers)", MAGENTA)
    print(f"  Pattern : give an agent Python functions as tools; the model")
    print(f"            decides which to call, with what args, and when")
    print(f"  Tools   : {BOLD}get_stock_price · get_company_news · calculate{RESET}")
    print(f"  {DIM}We don't script the calls. The model plans them from the "
          f"question.{RESET}")
    print(f"  Question: {BOLD}{question}{RESET}")

    model_client = get_model_client()
    agent = build_agent(model_client)

    # run_colorized streams the run: you'll see the ToolCallRequestEvent (the
    # model asking to call a tool, in yellow), the ToolCallExecutionEvent (the
    # result, in blue), then the final TextMessage (the reflected answer, in
    # cyan) — each tinted so the tool-call lifecycle is easy to follow live.
    await run_colorized(agent, task=question)

    banner("  🟩 DONE — the agent fetched real data via tools, then answered",
           GREEN)
    print(f"  {DIM}Notice the ToolCallRequest / ToolCallExecution events above: "
          f"the model chose the tools and arguments itself, AutoGen ran them, "
          f"and reflect_on_tool_use=True turned the results into the prose "
          f"answer.{RESET}\n")

    await model_client.close()


if __name__ == "__main__":
    asyncio.run(main())
