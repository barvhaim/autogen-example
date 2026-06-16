"""Round-robin pattern — a reflection loop (writer ↔ critic).

    task ─▶ [Writer] ─▶ [Critic] ─▶ [Writer] ─▶ [Critic] ─▶ … ─▶ APPROVE
              ▲___________________________________________│
                       they take turns until good enough

Two agents share one conversation and take strict turns. The Writer drafts; the
Critic reviews. The Writer revises based on the critique; the Critic reviews
again — round and round — until the Critic is satisfied and says "APPROVE".

This is AutoGen's simplest *team*: a `RoundRobinGroupChat`. The thing to notice
is that nobody hard-codes "do exactly 3 rounds." The loop runs as long as it
needs to and stops on a **termination condition** — here, the moment the word
"APPROVE" appears, or a safety cap of N messages, whichever comes first.

    1. Writer   drafts a short LinkedIn post from the task.
    2. Critic   reviews it: either concrete fixes, or just "APPROVE".
    3. (repeat) Writer revises; Critic re-reviews — until APPROVE or the cap.

Two things make this a round-robin reflection loop — point at them in class:

    1. RoundRobinGroupChat([writer, critic])  -> the two agents alternate turns,
       sharing the same conversation history (the Writer sees the critique).
    2. termination_condition = TextMentionTermination("APPROVE")
                               | MaxMessageTermination(N)
       -> the loop is data-driven: it ends when the Critic approves, not after
          a fixed number of steps. The MaxMessage cap is just a seatbelt.

Run it (see 01_round_robin/README.md for full instructions):

    uv run python 01_round_robin/reflection_team.py
    uv run python 01_round_robin/reflection_team.py "Your own topic here"
"""

import asyncio
import os
import sys
from pathlib import Path

# Make the repo root importable so `shared` resolves no matter where you run from.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.base import TaskResult
from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
from autogen_agentchat.messages import BaseChatMessage
from autogen_agentchat.teams import RoundRobinGroupChat

from shared.banners import BOLD, CYAN, DIM, GREEN, MAGENTA, RESET, YELLOW, banner
from shared.llm import get_model_client

# Give each speaker its own colour so the draft ⇄ critique loop is easy to follow
# on a projector. Unknown sources (e.g. the initial "user" task) fall back to DIM.
SPEAKER_COLORS = {
    "Writer": CYAN,
    "Critic": YELLOW,
}

# The default input to the team. Override it by passing a topic on the command
# line — handy for taking a suggestion from the room, live.
DEFAULT_TOPIC = "Why small teams should adopt AI agents before their competitors do"

# Safety cap on total messages so a stubborn critic can't loop forever. Each
# round is ~2 messages (writer + critic), so 8 ≈ up to ~4 review rounds.
MAX_MESSAGES = 8


def build_team(model_client) -> RoundRobinGroupChat:
    # ---- The two agents that take turns --------------------------------------
    writer = AssistantAgent(
        name="Writer",
        model_client=model_client,
        system_message=(
            "You are a punchy LinkedIn ghostwriter for tech founders. Given a "
            "topic — or a critique of your last draft — produce ONE short post "
            "(~120-160 words): a strong hook, short scannable lines, a closing "
            "takeaway, and 3-5 hashtags. When you receive feedback, revise the "
            "post and output the full revised version, not just the changes."
        ),
    )

    critic = AssistantAgent(
        name="Critic",
        model_client=model_client,
        system_message=(
            "You are a sharp editor. Review the latest post for hook strength, "
            "clarity, length, and whether the takeaway lands. If it needs work, "
            "give 2-4 specific, actionable fixes — do NOT rewrite it yourself. "
            "When the post is genuinely good enough to publish, reply with the "
            "single word APPROVE and nothing else."
        ),
    )

    # ---- The termination condition: this is the heart of the pattern ---------
    # The loop ends when EITHER the Critic says "APPROVE" (success) OR we hit the
    # message cap (seatbelt). The `|` combines them — whichever fires first wins.
    termination = TextMentionTermination("APPROVE") | MaxMessageTermination(MAX_MESSAGES)

    # ---- The team: two agents, alternating, sharing one conversation ---------
    return RoundRobinGroupChat([writer, critic], termination_condition=termination)


async def run_colorized(team: RoundRobinGroupChat, task: str) -> TaskResult:
    """Stream the run like Console() does, but colour each message by speaker.

    This is a drop-in replacement for `await Console(team.run_stream(...))`: it
    consumes the same async stream, prints each chat message under a coloured
    header keyed off the speaker's name, and returns the final TaskResult.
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
    topic = " ".join(sys.argv[1:]).strip() or DEFAULT_TOPIC

    banner("  ROUND-ROBIN MULTI-AGENT TEAM  (a reflection loop)", MAGENTA)
    print(f"  Pattern : two agents take turns, refining the work each round,")
    print(f"            until a quality bar is met (not a fixed step count)")
    print(f"  Flow    : {BOLD}Writer ⇄ Critic … until the Critic says APPROVE{RESET}")
    print(f"  Topic   : {BOLD}{topic}{RESET}")
    print(f"  {DIM}Loop ends on TextMentionTermination('APPROVE'), capped at "
          f"{MAX_MESSAGES} messages.{RESET}")

    model_client = get_model_client()
    team = build_team(model_client)

    # run_colorized() streams every message to the terminal as it's produced —
    # like AutoGen's Console(), but it tints each message by speaker so the
    # audience can watch the draft-critique-revise loop happen live in colour.
    # The final streamed item is a TaskResult carrying `stop_reason`.
    result = await run_colorized(team, task=f"Write a LinkedIn post about: {topic}")

    banner("  🟩 DONE — the loop stopped on its own", GREEN)
    print(f"  Stop reason: {BOLD}{result.stop_reason}{RESET}")
    print(f"  {DIM}Notice we never said 'do 3 rounds'. The Critic decided when "
          f"the post was good enough; the message cap was just a seatbelt.{RESET}\n")

    await model_client.close()  # tidy up the shared client


if __name__ == "__main__":
    asyncio.run(main())
