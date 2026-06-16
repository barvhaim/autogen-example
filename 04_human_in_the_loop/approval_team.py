"""Human-in-the-loop pattern — a person is one of the agents.

    task ─▶ [Writer] ─▶ [You] ─▶ [Writer] ─▶ [You] ─▶ … ─▶ you say APPROVE
                          ▲                                     │
                          └──── you type feedback each turn ────┘

Sometimes you don't want the agents deciding when the work is done — you do.
AutoGen ships a `UserProxyAgent`: an agent whose "model" is a human. When it's
its turn, the team pauses and asks YOU for input; whatever you type becomes that
agent's message and the conversation continues.

Here it's a round-robin of two "agents": a Writer and *you*.

    1. Writer  drafts a marketing tagline from the brief.
    2. You     type feedback ("punchier", "too long", …) — or "APPROVE".
    3. (repeat) the Writer revises against your feedback until you approve.

This is the same shape as 01's reflection loop — except the critic is a human.
That's the point: in AutoGen a person drops into the team like any other agent.

Two things make this human-in-the-loop — point at them in class:

    1. UserProxyAgent("You", input_func=…)  -> an agent backed by a human. The
       input_func is how it collects your reply (console input() by default).
    2. it sits in the team's participant list like any other agent; the team
       blocks on your turn until you respond.

Run it (see 04_human_in_the_loop/README.md for full instructions):

    uv run python 04_human_in_the_loop/approval_team.py
    uv run python 04_human_in_the_loop/approval_team.py "Launch tagline for an eco water bottle"

Demo knobs (environment variables):
    AUTO=1   don't prompt — feed scripted replies (for a hands-off dry run / CI)
"""

import asyncio
import os
import sys
from pathlib import Path

# Make the repo root importable so `shared` resolves no matter where you run from.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from autogen_agentchat.agents import AssistantAgent, UserProxyAgent
from autogen_agentchat.base import TaskResult
from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
from autogen_agentchat.messages import BaseChatMessage
from autogen_agentchat.teams import RoundRobinGroupChat

from shared.banners import BOLD, CYAN, DIM, GREEN, MAGENTA, RESET, YELLOW, banner
from shared.llm import get_model_client

# One colour per speaker so the draft ⇄ human-feedback loop is easy to follow on
# a projector. The Writer is an LLM; "You" is the human. Unknown sources (e.g.
# the initial task) fall back to DIM.
SPEAKER_COLORS = {
    "Writer": CYAN,
    "You": YELLOW,
}

DEFAULT_BRIEF = "A launch tagline for a reusable eco-friendly water bottle for hikers"

# Safety cap so an indecisive human (or a scripted run) can't loop forever.
MAX_MESSAGES = 10

# When AUTO=1, we don't block on real input — we replay these canned human
# replies in order, so the demo can run hands-off (e.g. in CI or a dry run).
AUTO = os.environ.get("AUTO", "0") == "1"
_SCRIPTED_REPLIES = iter([
    "Punchier, and mention the outdoors. Keep it under 6 words.",
    "I like it. APPROVE",
])


def make_input_func():
    """Return the function the UserProxyAgent calls to get the human's reply.

    Real demo: console input(). AUTO=1: replay scripted replies so the run is
    hands-off. AutoGen's input_func may be sync or async; sync is fine here.
    """
    if AUTO:
        def scripted(prompt: str) -> str:
            reply = next(_SCRIPTED_REPLIES, "APPROVE")
            print(f"{CYAN}{BOLD}[AUTO] you ▶ {reply}{RESET}")
            return reply
        return scripted

    def ask(prompt: str) -> str:
        # The prompt arg is AutoGen's request-for-input; we add our own cue.
        return input(f"\n{CYAN}{BOLD}your feedback (or 'APPROVE' to ship) ▶ {RESET}")
    return ask


def build_team(model_client) -> RoundRobinGroupChat:
    writer = AssistantAgent(
        name="Writer",
        model_client=model_client,
        system_message=(
            "You are a punchy brand copywriter. Given a brief — or human "
            "feedback on your last attempt — produce ONE tagline (a single short "
            "line). When given feedback, revise and output the full new tagline. "
            "Keep it tight; no preamble, just the tagline."
        ),
    )

    # The human, as an agent. On its turn the team pauses and calls input_func.
    you = UserProxyAgent("You", input_func=make_input_func())

    # The loop ends when YOU type APPROVE — or the seatbelt trips. The human is
    # the one who decides "done", which is the whole point of the pattern.
    termination = TextMentionTermination("APPROVE") | MaxMessageTermination(MAX_MESSAGES)

    # Writer and You alternate, exactly like 01 — but one participant is a person.
    return RoundRobinGroupChat([writer, you], termination_condition=termination)


async def run_colorized(team: RoundRobinGroupChat, task: str) -> TaskResult:
    """Stream the run like Console() does, but colour each message by speaker.

    A drop-in replacement for `await Console(team.run_stream(...))`: it consumes
    the same async stream (so the UserProxyAgent still prompts you on your turn),
    prints each chat message under a coloured header keyed off the speaker's
    name, and returns the final TaskResult.
    """
    result: TaskResult | None = None
    async for item in team.run_stream(task=task):
        if isinstance(item, TaskResult):
            result = item
            continue
        # Only chat messages have a `source` (speaker) and printable content.
        if isinstance(item, BaseChatMessage):
            color = SPEAKER_COLORS.get(item.source, DIM)
            print(f"\n{color}{BOLD}---------- {item.source} ----------{RESET}")
            print(f"{color}{item.to_text()}{RESET}")
    assert result is not None, "stream ended without a TaskResult"
    return result


async def main() -> None:
    brief = " ".join(sys.argv[1:]).strip() or DEFAULT_BRIEF

    banner("  HUMAN-IN-THE-LOOP TEAM  (you are one of the agents)", MAGENTA)
    print(f"  Pattern : a person sits in the agent team; the run pauses and")
    print(f"            asks YOU for input on your turn")
    print(f"  Flow    : {BOLD}Writer ⇄ You … until you type APPROVE{RESET}")
    print(f"  Brief   : {BOLD}{brief}{RESET}")
    if AUTO:
        print(f"  {DIM}AUTO=1 — replaying scripted replies instead of "
              f"prompting.{RESET}")
    else:
        print(f"  {DIM}When it's your turn, type feedback and press Enter. Type "
              f"a line containing APPROVE to ship it.{RESET}")

    model_client = get_model_client()
    team = build_team(model_client)

    result = await run_colorized(team, task=f"Write a tagline for: {brief}")

    banner("  🟩 DONE — you approved the result", GREEN)
    print(f"  Stop reason: {BOLD}{result.stop_reason}{RESET}")
    print(f"  {DIM}The Writer never decided it was finished — you did. A "
          f"UserProxyAgent is just an agent whose responses come from a "
          f"human.{RESET}\n")

    await model_client.close()


if __name__ == "__main__":
    asyncio.run(main())
