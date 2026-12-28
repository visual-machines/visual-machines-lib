"""What only the machines that look back can do: train_on for them, and look. Machine gets these from here."""

import math, operator
from typing import Callable, Dict, List, Optional, Sequence

from .errors import MachineError, whole as _whole
from .learn import change_cards
from .parts import maths
from .parts.maths import add, dot, mix, score_all, softmax, times
from .parts.table import grid_times
from .shapes import Grid, Vector

GRIDS = ("ask", "label", "content")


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
    multiplications: List[int] = []         # how many the last write needed, one count for each letter it added
    kept = 0                                # how many numbers the last write with keep=True was keeping at the end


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
            for ids, _ in pieces[:32]:      # finite, but too big to work with, would break the next guess
                if not all(map(math.isfinite, score_all(self.brain.answers.v, self.brain.forward(ids)[0][-1]))):
                    raise OverflowError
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
            block: which block, from 1. With uses=2 the second time through counts on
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
        if block > self.blocks * self.uses or head > self.heads:
            again = ", used %d times," % self.uses if self.uses > 1 else ""
            raise MachineError("This machine has %d block(s)%s and %d head(s)." % (self.blocks, again, self.heads))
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

    # --- the blame ---
    def _blame_look(self, questions) -> "LookBlame":
        """find_blame and add_up_blame for the machines that look back. No number is changed."""
        questions = self._check_questions(questions)
        for clue, answer in questions:
            self.check_clue(clue, guessing=False)
            self.check_clue(answer, guessing=False)
        brain = self.brain
        self._no_blame()
        for clue, answer in questions:
            ids = brain.ids(clue)
            brain.add_blame_at(ids, {len(ids) - 1: self.letters.index(answer)})
        at = {id(t): n for n, t in enumerate(brain.tables)}
        grids = [[at[id(g)] for g in holder.grids] for holder in brain.holders()]
        found = LookBlame(list(self.letters), [t.b for t in brain.tables], grids, len(questions))
        self._no_blame()
        return found

    def _no_blame(self) -> None:
        for t in self.brain.tables:
            t.b = [[0.0] * len(row) for row in t.v]

    def _change_look(self, blame: "LookBlame") -> None:
        """change_cards for the machines that look back: old - step x average blame, for every number."""
        shape = lambda tables: [(len(t), len(t[0])) for t in tables]
        if not isinstance(blame, LookBlame) or shape(blame.tables) != shape([t.v for t in self.brain.tables]):
            raise MachineError("This blame is from another machine. Get it with find_blame or add_up_blame.")
        for t, pile in zip(self.brain.tables, blame.tables):
            change_cards(t.v, pile, self.step, blame.count)
        self.brain.changes += 1

    def _grid_row(self, grid: str, block: int, row: int) -> Vector:
        """One row of one grid, for try_change."""
        _whole("block", block, 1)
        _whole("row", row, 1)
        if grid not in GRIDS:
            raise MachineError('grid is "ask", "label" or "content", not %r.' % (grid,))
        if block > self.blocks or row > self.numbers_per_card:
            raise MachineError("This machine has %d block(s), and its grids have %d rows." % (self.blocks, self.numbers_per_card))
        return self.brain.holders()[block - 1].grids[GRIDS.index(grid)].v[row - 1]

    def look_blame(self, clue: str, answer: str, block: int = 1, head: int = 1) -> Dict[str, list]:
        """How the blame of one wrong guess goes back through one look, step by step, as numbers.

        It goes with look, which gives the numbers on the way forward. Nothing is changed.

        Args:
            clue: some letters, or words for a word machine
            answer: the right next one
            block: which block, from 1. With uses=2 the second time through counts on
            head: which head, from 1

        Returns:
            "letters": the clue's symbols; "pools": the blame on what each symbol took from the look;
            "pulls": for each symbol that asks, content · pool blame of each symbol it looks at;
            "averages": the average pull of each symbol that asks, by its shares;
            "scores": the blame of each look score, share x (pull - average pull);
            "asks", "labels", "contents": the blame of each symbol's ask, label and content

        Example:
            ```python
            machine = Machine(Kinds.ATTENTION, letters="abc", numbers_per_card=2, heads=1)
            seen = machine.look_blame("abc", "a")
            [len(row) for row in seen["pulls"]]    # → [1, 2, 3]
            abs(sum(seen["scores"][-1])) < 1e-9    # → True
            ```
        """
        seen = self.look(clue, block, head)
        self._blame_look([(clue, answer)])
        small = self.numbers_per_card // self.heads
        a, b = (head - 1) * small, head * small
        pools = [row[a:b] for row in self.brain.looks(self.brain.sent)[block - 1].given]
        root = math.sqrt(small) if self.divide else 1.0
        pulls = [score_all(seen["contents"][:len(shares)], pool) for shares, pool in zip(seen["shares"], pools)]
        averages = [dot(shares, pull) for shares, pull in zip(seen["shares"], pulls)]
        scores = [[s * (p - average) for s, p in zip(shares, pull)]
                  for shares, pull, average in zip(seen["shares"], pulls, averages)]
        asks = [times(mix(row, seen["labels"][:len(row)]), 1 / root) for row in scores]
        labels, contents = [[[0.0] * small for _ in pools] for _ in range(2)]
        for i, row in enumerate(scores):
            for j, score in enumerate(row):
                labels[j] = add(labels[j], times(seen["asks"][i], score / root))
                contents[j] = add(contents[j], times(pools[i], seen["shares"][i][j]))
        return {"letters": seen["letters"], "pools": pools, "pulls": pulls, "averages": averages, "scores": scores,
                "asks": asks, "labels": labels, "contents": contents}

    # --- writing ---
    def _scorer(self, keep: bool) -> Callable[[List[str]], Vector]:
        """What write asks for its scores. It counts the multiplications of each letter; with keep, it reads
        only the letters that it has not read yet."""
        if keep and not self.mask:
            raise MachineError("With mask=False every letter looks at the new one too, so nothing can be kept.")
        brain, work = self.brain, []
        self.multiplications, self.kept = [], 0

        def scores(symbols: List[str]) -> Vector:
            nonlocal work
            before = maths.multiplications
            if not keep:
                found = brain.scores(symbols)
            else:
                if not work or len(symbols) > self.lookback:     # past lookback every letter has a new place
                    work = brain.nothing_kept()
                ids = brain.ids(symbols)
                for place in range(len(work[0][0]), len(ids)):
                    pool = brain.read_one(ids[place], place, work)
                found = score_all(brain.answers.v, pool)
                self.kept = sum(len(row) for pair in work for rows in pair for row in rows)
            self.multiplications.append(maths.multiplications - before)
            return found
        return scores


class LookBlame:
    """The blame of every number of a machine that looks back, as find_blame gives it.

    Example:
        ```python
        machine = Machine(Kinds.ATTENTION, letters="abc", numbers_per_card=2, heads=1)
        blame = machine.find_blame("ab", "c")
        [[round(x, 3) + 0.0 for x in row] for row in blame.grid("content")]    # → [[-0.064, -0.021], [-0.02, -0.007]]
        ```
    """
    def __init__(self, letters: List[str], tables: Sequence[Grid], grids: List[List[int]], count: int) -> None:
        """Keep the blame of every table, and how many questions it came from.

        Args:
            letters: the machine's letters
            tables: the blame, in the order of machine.brain.tables
            grids: for each block, where its ask, label and content grids are in that list
            count: how many questions
        """
        self.letters, self.tables, self.grids, self.count = letters, list(tables), grids, count

    def __repr__(self) -> str:
        return "<blame for %d letters and %d grids, from %d questions. Ask .of(letter) or .grid(name)>" % (
            len(self.letters), 3 * len(self.grids), self.count)

    def grid(self, name: str, block: int = 1) -> Grid:
        """The average blame of one grid.

        With uses=2 a block is used twice, and this is the blame of both times added up.

        Args:
            name: "ask", "label" or "content"
            block: which block, from 1

        Returns:
            a grid of the same size: one row for each number of a card

        Example:
            ```python
            machine = Machine(Kinds.ATTENTION, letters="abc", numbers_per_card=2, heads=1)
            blame = machine.find_blame("ab", "c").grid("ask")
            moved = machine.try_change([("ab", "c")], 1, 2, 0.0001, grid="ask")
            abs(moved - 0.0001 * blame[0][1]) < 1e-8    # → True
            ```
        """
        if name not in GRIDS:
            raise MachineError('grid is "ask", "label" or "content", not %r.' % (name,))
        _whole("block", block, 1)
        if block > len(self.grids):
            raise MachineError("This machine has %d block(s)." % len(self.grids))
        return [self._average(row) for row in self.tables[self.grids[block - 1][GRIDS.index(name)]]]

    def of(self, letter: str) -> Vector:
        """The average blame of one letter's clue card.

        Args:
            letter: one letter

        Returns:
            a list of numbers
        """
        return self._average(self.tables[0][self._row(letter)])

    def of_answer(self, letter: str) -> Vector:
        """The average blame of one letter's answer card.

        Args:
            letter: one letter

        Returns:
            a list of numbers
        """
        return self._average(self.tables[2][self._row(letter)])

    def of_place(self, place: int) -> Vector:
        """The average blame of one place card. With places=False it is all 0.

        Args:
            place: 1 is the first letter of the clue

        Returns:
            a list of numbers
        """
        _whole("place", place, 1)
        if place > len(self.tables[1]):
            raise MachineError("This machine has %d places." % len(self.tables[1]))
        return self._average(self.tables[1][place - 1])

    def show(self) -> None:
        """Print the average blame of the three grids of every block, row by row.

        Example:
            ```python
            Machine(Kinds.ATTENTION, letters="abc", numbers_per_card=2, heads=1).find_blame("ab", "c").show()
            ```
        """
        for block in range(1, len(self.grids) + 1):
            for name in GRIDS:
                print("block %d, %s grid" % (block, name))
                for row in self.grid(name, block):
                    print("  " + " ".join("%7.3f" % (round(x, 3) + 0.0) for x in row))

    def _row(self, letter: str) -> int:
        if letter not in self.letters:
            raise MachineError("There is no blame for %r: the machine has no card for it." % (letter,))
        return self.letters.index(letter)

    def _average(self, row: Vector) -> Vector:
        return [g / self.count for g in row]
