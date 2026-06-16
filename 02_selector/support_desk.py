"""Selector pattern — an LLM picks the next speaker at run time.

                         ┌─────────────────────────────┐
    request ─▶ [ Selector LLM ] ──picks who speaks next──┤
                         │                               │
                         ▼        ▼        ▼        ▼     │
                    [Triage] [Billing] [Technical] [Manager]
                         └──────── all share one chat ◀───┘

A `SelectorGroupChat` is a team with NO fixed turn order. Before each turn, a
**selector model** reads the whole conversation plus every agent's name and
`description`, and decides who should speak next. The agents don't route to each
other — the selector routes, fresh, every turn, based on what's been said.

This is the headline contrast with a hard-wired pipeline: in a sequential or
round-robin team WE decide the order in code. Here we describe each specialist
and hand the routing decision to an LLM. A billing question goes to Billing; a
crash report goes to Technical; a refund over policy escalates to the Manager —
and we never wrote a single `if`.

    • Triage     — greets, classifies the issue, pulls in the right specialist.
    • Billing    — handles charges, refunds, plan changes.
    • Technical  — handles bugs, errors, "it won't load".
    • Manager    — approves exceptions / anything the others escalate.

Two things make this a selector team — point at them in class:

    1. SelectorGroupChat(participants, model_client=…)  -> a model chooses the
       next speaker each turn (vs RoundRobinGroupChat's fixed rotation).
    2. each agent's `description=…`  -> THIS is what the selector reads to route.
       In a round-robin the description is cosmetic; here it's load-bearing.

Run it (see 02_selector/README.md for full instructions):

    uv run python 02_selector/support_desk.py
    uv run python 02_selector/support_desk.py "Your own support request here"
"""

import asyncio
import sys
from pathlib import Path

# Make the repo root importable so `shared` resolves no matter where you run from.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.base import TaskResult
from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
from autogen_agentchat.messages import BaseChatMessage
from autogen_agentchat.teams import SelectorGroupChat

from shared.banners import BLUE, BOLD, CYAN, DIM, GREEN, MAGENTA, RESET, YELLOW, banner
from shared.llm import get_model_client

# Give each specialist its own colour so you can watch the selector route the
# conversation across the team. Unknown sources (e.g. the "user" request) fall
# back to DIM.
SPEAKER_COLORS = {
    "Triage": CYAN,
    "Billing": YELLOW,
    "Technical": BLUE,
    "Manager": MAGENTA,
}

# The default input to the team. Override it on the command line — handy for
# taking a support request from the room, live.
DEFAULT_REQUEST = (
    "I was charged twice for my subscription this month AND the app crashes "
    "every time I open the billing page. Can I get a refund for the double "
    "charge?"
)

# Safety cap so the selected agents can't ping-pong forever. Set a little
# higher than the conversation usually needs, so most runs converge on HANDLED
# and only a genuinely stuck route trips the seatbelt.
MAX_MESSAGES = 12

# Each specialist is (name, description, instructions). The `description` is the
# important field: it's what the selector model reads to decide who speaks next.
SPECIALISTS = [
    (
        "Triage",
        "First responder. Greets the customer, classifies the issue, and "
        "hands off to the right specialist. Speaks first.",
        "You are the support triage agent. Briefly acknowledge the customer and "
        "list EVERY distinct issue in their message (e.g. a billing problem AND "
        "a technical problem are two issues). Name which specialist each one "
        "needs, then let them take over. Do not solve anything yourself.",
    ),
    (
        "Billing",
        "Handles money: charges, double-charges, refunds, plan changes, "
        "invoices.",
        "You are the billing specialist. Handle ONLY the billing part of the "
        "request. A refund of $50 OR LESS is within your authority — approve it. "
        "A refund OVER $50, or any policy exception, you must NOT approve "
        "yourself; explicitly escalate it to the Manager. Do not touch technical "
        "problems — leave those for Technical.",
    ),
    (
        "Technical",
        "Handles software problems: bugs, crashes, errors, pages that won't "
        "load, broken features.",
        "You are the technical-support specialist. Handle ONLY the technical "
        "part of the request: diagnose it and give concrete troubleshooting "
        "steps or a workaround. Do not touch billing or refunds.",
    ),
    (
        "Manager",
        "Approves exceptions and anything escalated: refunds over policy, "
        "goodwill credits, edge cases.",
        "You are the support manager. Approve or deny escalations and "
        "exceptions, and explain the decision in a sentence.",
    ),
]


def build_team(model_client) -> SelectorGroupChat:
    # ---- The specialists -----------------------------------------------------
    # NOTE the `description` on each agent. In a round-robin team that field is
    # decorative; in a SelectorGroupChat it's how the selector model knows what
    # each agent is for. Write descriptions like routing instructions.
    # A shared closing rule. Only the LAST specialist to act should close the
    # ticket — and only once EVERY issue Triage listed has been addressed. This
    # keeps any single agent from ending the conversation prematurely, so the
    # selector actually gets to route across several specialists.
    closing_rule = (
        " Only say the single word HANDLED (on its own line, at the very end) "
        "if EVERY issue the customer raised has now been addressed by the team. "
        "If anything is still outstanding, do NOT say it — leave the turn open "
        "for the next specialist."
    )

    agents = [
        AssistantAgent(
            name=name,
            model_client=model_client,
            description=description,
            system_message=instructions + closing_rule,
        )
        for name, description, instructions in SPECIALISTS
    ]

    # ---- The stop condition --------------------------------------------------
    termination = TextMentionTermination("HANDLED") | MaxMessageTermination(MAX_MESSAGES)

    # ---- The selector prompt -------------------------------------------------
    # The selector model fills in {roles} (names+descriptions), {history}, and
    # {participants}, then picks ONE name. Keep it lean — overloading it with
    # instructions makes routing worse, per AutoGen's docs.
    selector_prompt = (
        "You are routing a customer-support conversation.\n\n"
        "{roles}\n\n"
        "Conversation so far:\n{history}\n\n"
        "Pick the single best agent from {participants} for the next step:\n"
        "- If the conversation has just started, pick Triage to classify it.\n"
        "- Route billing matters to Billing, technical matters to Technical.\n"
        "- Pick Manager only when someone has explicitly escalated to it; once "
        "the Manager has ruled, do NOT pick it again.\n"
        "- Prefer an agent that has not spoken yet over repeating one.\n"
        "Reply with only the agent's name."
    )

    # ---- An optional override: force Triage to open -------------------------
    # The selector model is probabilistic — sometimes it routes straight to a
    # specialist. A `selector_func` lets us inject deterministic rules: return
    # an agent name to force that speaker, or None to defer to the model. Here
    # we pin only the FIRST turn to Triage and let the model route everything
    # after. (Great teaching point: LLM routing where you want it, hard rules
    # where you need them.)
    def open_with_triage(messages):
        # messages holds the conversation so far. On turn one only the user's
        # message is present — force Triage. Afterwards, defer to the selector.
        if len(messages) <= 1:
            return "Triage"
        return None

    # ---- The team: a model decides who speaks next, every turn ---------------
    return SelectorGroupChat(
        agents,
        model_client=model_client,
        termination_condition=termination,
        selector_prompt=selector_prompt,
        selector_func=open_with_triage,
    )


async def run_colorized(team: SelectorGroupChat, task: str) -> TaskResult:
    """Stream the run like Console() does, but colour each message by speaker.

    This is a drop-in replacement for `await Console(team.run_stream(...))`: it
    consumes the same async stream, prints each chat message under a coloured
    header keyed off the speaker's name, and returns the final TaskResult. With
    one colour per specialist, the selector's routing is easy to follow live.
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
    request = " ".join(sys.argv[1:]).strip() or DEFAULT_REQUEST

    banner("  SELECTOR MULTI-AGENT TEAM  (an LLM routes each turn)", MAGENTA)
    print(f"  Pattern : no fixed order — a selector model reads the chat and")
    print(f"            picks who speaks next, every single turn")
    print(f"  Roster  : {BOLD}Triage · Billing · Technical · Manager{RESET}")
    print(f"  {DIM}We wrote NO routing logic. The selector reads each agent's "
          f"description and decides.{RESET}")
    print(f"  Request : {BOLD}{request}{RESET}")

    model_client = get_model_client()
    team = build_team(model_client)

    # Watch the selector route: each coloured "---------- X ----------" header
    # names the agent the selector model just chose for that turn.
    result = await run_colorized(team, task=request)

    banner("  🟩 DONE — the selector coordinated the right specialists", GREEN)
    print(f"  Stop reason: {BOLD}{result.stop_reason}{RESET}")
    print(f"  {DIM}Who spoke, and in what order, was decided at run time by the "
          f"selector model — not wired by us. Change the request and the route "
          f"changes.{RESET}\n")

    await model_client.close()


if __name__ == "__main__":
    asyncio.run(main())
