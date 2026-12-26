# File for printing things in color.
# Nice guide for this https://jakob-bagterp.github.io/colorist-for-python/ansi-escape-codes/
# Improvement from one of my earlier junior compiler project: https://github.com/rompoggi/bxc_project/blob/main/bxc/bxlib/bxerrors.py
# I broke my rule of not using AI for this project, but for the sake of time I decided to use LLM to assist me with this color class, making it more complete and efficient, since it doesn't matter for what I care about in this project.

from enum import StrEnum
import os
import sys


class Colors(StrEnum):
    # Reset
    RESET = "\x1b[0m"

    # Text styles (SGR)
    BOLD = "\x1b[1m"
    DIM = "\x1b[2m"
    ITALIC = "\x1b[3m"
    UNDER = "\x1b[4m"
    BLINK = "\x1b[5m"
    REVERSE = "\x1b[7m"
    HIDDEN = "\x1b[8m"
    STRIKE = "\x1b[9m"
    DOUBLE_UNDER = "\x1b[21m"

    # Standard foreground colors
    BLACK = "\x1b[30m"
    RED = "\x1b[31m"
    GREEN = "\x1b[32m"
    YELLOW = "\x1b[33m"
    BLUE = "\x1b[34m"
    MAGENTA = "\x1b[35m"
    CYAN = "\x1b[36m"
    WHITE = "\x1b[37m"
    ORANGE = "\x1b[38;5;208m"  # or "\x1b[38;2;255;165;0m" for truecolor

    # Bright foreground colors
    BRIGHT_BLACK = "\x1b[90m"
    BRIGHT_RED = "\x1b[91m"
    BRIGHT_GREEN = "\x1b[92m"
    BRIGHT_YELLOW = "\x1b[93m"
    BRIGHT_BLUE = "\x1b[94m"
    BRIGHT_MAGENTA = "\x1b[95m"
    BRIGHT_CYAN = "\x1b[96m"
    BRIGHT_WHITE = "\x1b[97m"

    # Standard background colors
    BG_BLACK = "\x1b[40m"
    BG_RED = "\x1b[41m"
    BG_GREEN = "\x1b[42m"
    BG_YELLOW = "\x1b[43m"
    BG_BLUE = "\x1b[44m"
    BG_MAGENTA = "\x1b[45m"
    BG_CYAN = "\x1b[46m"
    BG_WHITE = "\x1b[47m"

    # Bright background colors
    BG_BRIGHT_BLACK = "\x1b[100m"
    BG_BRIGHT_RED = "\x1b[101m"
    BG_BRIGHT_GREEN = "\x1b[102m"
    BG_BRIGHT_YELLOW = "\x1b[103m"
    BG_BRIGHT_BLUE = "\x1b[104m"
    BG_BRIGHT_MAGENTA = "\x1b[105m"
    BG_BRIGHT_CYAN = "\x1b[106m"
    BG_BRIGHT_WHITE = "\x1b[107m"

    @classmethod
    def help(cls) -> None:
        samples = [ f"{member}Colors.{member.name}{cls.RESET}" for member in cls if member.name != "RESET"]
        print(f"Usage: {cls.YELLOW}{cls.BOLD}Colors.<STYLE>{cls.RESET}")
        print("Available styles:", ", ".join(samples))
        print('Example: color("hi", Colors.RED, Colors.BOLD)')

    @classmethod
    def fg_256(cls, n: int) -> str:
        """256-color foreground code for n in 0..255."""
        return f"\x1b[38;5;{n}m"

    @classmethod
    def bg_256(cls, n: int) -> str:
        """256-color background code for n in 0..255."""
        return f"\x1b[48;5;{n}m"

    @classmethod
    def rgb(cls, r: int, g: int, b: int) -> str:
        """24-bit truecolor foreground code for r, g, b in 0..255."""
        return f"\x1b[38;2;{r};{g};{b}m"

    @classmethod
    def bg_rgb(cls, r: int, g: int, b: int) -> str:
        """24-bit truecolor background code for r, g, b in 0..255."""
        return f"\x1b[48;2;{r};{g};{b}m"


def color(text: object, *styles: str, force: bool | None = None) -> str:
    """Wrap text in ANSI styles when stderr supports it (or force=True/False)."""
    if force is None:
        enabled = sys.stderr.isatty() and not os.environ.get("NO_COLOR")
    else:
        enabled = force
    if not enabled or not styles:
        return str(text)
    return f"{''.join(styles)}{text}{Colors.RESET}"
