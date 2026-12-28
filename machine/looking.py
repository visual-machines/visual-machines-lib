"""What only the machines that look back can do: train_on for them, and look. Machine gets these from here."""

import math, operator
from typing import Dict, Optional

from .errors import MachineError, whole as _whole
from .parts.maths import softmax
from .parts.table import grid_times


def _a(kind: str) -> str:
    return ("an " if kind[0] in "aeiou" else "a ") + kind


class Looking:
    """The part of Machine for the attention and transformer kinds.

    An attention machine learns the answer at the last place of each clue with train_on:

            ```python
            machine = Machine(Kinds.ATTENTION, letters=["ann", "sam", "taco", "curry"], lookback=5, step=0.5)
            stories = [("ann taco sam curry ann", "taco"), ("ann taco sam curry sam", "curry")]
            before = machine.average_loss(stories)
            machine.train_on(stories, rounds=20)
            machine.average_loss(stories) < before    # → True
            ```
    """

    def _train_on_look(self, questions, rounds, until, changes, guess_from, restart, show) -> Optional[float]:
        """train_on for the machines that look back."""
        if until is not None:
            raise MachineError("%s machine has no until=. Use rounds= or changes=." % _a(self.kind).capitalize())
        if rounds is not None and changes is not None:
            raise MachineError("Give rounds= or changes=, not both.")
        times = changes if changes is not None else 1 if rounds is None else rounds
        _whole("changes" if changes is not None else "rounds", times, 0 if changes is None else 1)
        if guess_from is None:
            questions = self._check_questions(questions)
        else:
            _whole("guess_from", guess_from, 1)
            if isinstance(questions, str) or not questions or not all(isinstance(t, str) for t in questions):
                raise MachineError("With guess_from, give a list of texts.")
        before = self._remember()
        try:
            if guess_from is None:
                cut = [(self.split(clue)[-self.lookback:], self.split(answer)[0]) for clue, answer in questions]
                whole = [clue + [answer] for clue, answer in cut]
                guessing = [[len(clue) - 1] for clue, _ in cut]
            else:
                whole = [self.split(t) for t in questions]
                for symbols in whole:
                    if not guess_from < len(symbols) <= self.lookback + 1:
                        raise MachineError("Each text needs %d to %d symbols, not %d: %r"
                                           % (guess_from + 1, self.lookback + 1, len(symbols), self.join(symbols)))
                guessing = [list(range(guess_from - 1, len(symbols) - 1)) for symbols in whole]
            if any(len(symbols) < 2 for symbols in whole):
                raise MachineError("A question needs a clue and an answer.")
            self.add_letters([s for symbols in whole for s in symbols])
            place = {s: i for i, s in enumerate(self.letters)}
            pieces = [([place[s] for s in symbols[:-1]], {i: place[symbols[i + 1]] for i in at})
                      for symbols, at in zip(whole, guessing)]
            def say(done: int, total: int, loss: float) -> None:
                if not math.isfinite(loss):
                    raise MachineError("The numbers grew too large. Try a smaller step.")
                if show and (done == 1 or done == total or done % max(1, total // 10) == 0):
                    print("  change %4d of %d: loss %.3f" % (done, total, loss), flush=True)
            loss = self.brain.train_on(pieces, times, changes is not None, restart, say)
            self._check_numbers([])
        except MachineError:
            self._go_back(before)
            raise
        except (OverflowError, ValueError):
            self._go_back(before)
            raise MachineError("The numbers grew too large, so nothing was changed. Try a smaller step.") from None
        return loss if changes is not None else None

    # --- the look ---
    def look(self, clue: str, block: int = 1, head: int = 1) -> Dict[str, list]:
        """One look at one clue, as numbers. (attention and transformer)

        Args:
            clue: some letters, or words for a word machine
            block: which block, from 1
            head: which head, from 1

        Returns:
            "letters": the clue's symbols; "asks", "labels", "contents": one list of numbers for each symbol;
            "scores" and "shares": for each symbol that asks, one number for each symbol it may look at

        Example:
            ```python
            machine = Machine(Kinds.ATTENTION, letters="abc", numbers_per_card=2, heads=1)
            seen = machine.look("abc")
            [len(row) for row in seen["shares"]]    # → [1, 2, 3]
            round(sum(seen["shares"][-1]), 6)    # → 1.0
            ```
        """
        if self.kind not in ("attention", "transformer"):
            raise MachineError("look works on the attention and transformer machines, not on the %s machine." % self.kind)
        self.check_clue(clue)
        _whole("block", block, 1)
        _whole("head", head, 1)
        if block > self.blocks or head > self.heads:
            raise MachineError("This machine has %d block(s) and %d head(s)." % (self.blocks, self.heads))
        ids = self.brain.ids(clue)
        x, holder = self.brain.look_input(self.brain.inputs([self.brain.cards.v[i] for i in ids]), block)
        small = self.numbers_per_card // self.heads
        a, b = (head - 1) * small, head * small
        asks, labels, contents = [[row[a:b] for row in grid_times(x, grid)[0]] for grid in holder.grids]
        root = math.sqrt(small) if self.divide else 1.0
        scores = [[sum(map(operator.mul, asks[i], labels[j])) / root for j in range(i + 1 if self.mask else len(x))]
                  for i in range(len(x))]
        return {"letters": [self.letters[i] for i in ids], "asks": asks, "labels": labels, "contents": contents,
                "scores": scores, "shares": [softmax(row) for row in scores]}

    def show_look(self, clue: str, block: int = 1, head: int = 1) -> None:
        """Print one look: what the last symbol asks, and the label, content, score and share of each it looks at.

        Args:
            clue: some letters, or words for a word machine
            block: which block, from 1
            head: which head, from 1

        Example:
            ```python
            Machine(Kinds.ATTENTION, letters="ab", numbers_per_card=2, heads=1).show_look("ab")
            ```
        """
        seen = self.look(clue, block, head)
        numbers = lambda xs: " ".join("%7.3f" % (round(x, 3) + 0.0) for x in xs)
        print("the last one, %r, asks: %s" % (seen["letters"][-1], numbers(seen["asks"][-1])))
        for j, (score, share) in enumerate(zip(seen["scores"][-1], seen["shares"][-1])):
            print("  %-8r label %s   content %s   score %7.3f   share %5.1f%%"
                  % (seen["letters"][j], numbers(seen["labels"][j]), numbers(seen["contents"][j]), score, 100 * share))
