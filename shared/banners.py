"""Tiny terminal-banner helpers, shared by every demo.

These exist purely for the *live demo*: full-width, colour-coded banners so an
audience watching a projector can follow which phase of the run they're in.
None of this is AutoGen — it's just presentation. Import what you need:

    from shared.banners import banner, BOLD, DIM, RESET, BLUE, GREEN
"""

# A little terminal colour so stage banners pop on a projector.
BLUE, GREEN, YELLOW, MAGENTA, CYAN, RED = (
    "\033[94m", "\033[92m", "\033[93m", "\033[95m", "\033[96m", "\033[91m",
)
DIM, BOLD, RESET = "\033[2m", "\033[1m", "\033[0m"


def banner(text: str, color: str = BLUE) -> None:
    """Print a full-width labelled banner so each phase is unmissable."""
    line = "━" * 72
    print(f"\n{color}{BOLD}{line}\n{text}\n{line}{RESET}\n")
