"""CLI step/progress reporting."""

import shutil
import sys
import time


def step(msg: str) -> None:
    print(f"==> {msg}", flush=True)


def done(msg: str) -> None:
    print(f"    {msg}", flush=True)


class Progress:
    """Inline progress bar (tty) or periodic lines (piped output).

    total=None renders MB + rate instead of a percentage bar.
    """

    def __init__(self, total: float | None, label: str = "",
                 every_s: float = 2.0):
        self.total = total
        self.label = label
        self.every_s = every_s
        self.start = time.time()
        self.last = 0.0
        self.tty = sys.stdout.isatty() and shutil.which("tput") is not None
        self._last_drawn = -1

    def update(self, i: int) -> None:
        now = time.time()
        due = self.tty or (now - self.last) >= self.every_s
        if not due or i == self._last_drawn:
            return
        self._last_drawn = i
        self.last = now
        elapsed = now - self.start
        if self.total is not None:
            frac = min(i / self.total, 1.0)
            eta = elapsed / frac - elapsed if frac > 0 else 0.0
            width = 28
            filled = int(width * frac)
            bar = "#" * filled + "-" * (width - filled)
            line = (
                f"    {self.label} [{bar}] {frac*100:5.1f}%"
                f"  elapsed {elapsed:5.0f}s  eta {eta:5.0f}s"
            )
        else:
            mb = i / 1e6
            rate = mb / elapsed if elapsed > 0 else 0.0
            line = (
                f"    {self.label} {mb:7.1f} MB"
                f"  {rate:5.1f} MB/s  elapsed {elapsed:4.0f}s"
            )
        if self.tty:
            sys.stdout.write("\r" + line[: shutil.get_terminal_size().columns - 1])
            sys.stdout.flush()
        else:
            print(line, flush=True)

    def finish(self) -> None:
        if self.total is not None:
            self.update(int(self.total))
        if self.tty:
            sys.stdout.write("\n")
            sys.stdout.flush()
