"""The attention machine."""

from typing import Callable, Dict, List, Sequence, Tuple
import random
from ..shapes import Grid, Kept, LookBack, RunBack, SavedMachine, Say, Vector
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..machine import Machine

from ..blame import how_wrong
from ..cards import new_card_random
from ..errors import MachineError
from ..parts.maths import add, times, score_all, mix, softmax, biggest
from ..parts.table import Table, random_table
from ..parts.look import look, look_one
from ..parts.adam import adam
from ..learn import change_cards

BATCH = 32                              # windows of text for one change

class Brain:
    """The attention machine. Every letter has a card and every place has a card; each letter then
    chooses how much to take from the letters before it. You reach it as machine.brain.

    Example:
        ```python
        m = Machine(Kinds.ATTENTION, letters=COURSE_LETTERS)
        len(m.brain.cards.v), len(m.brain.places.v)    # → (24, 8)
        ```
    """
    DEFAULTS = {"lookback": 8, "numbers_per_card": 16, "heads": 4, "blocks": 1, "step": 0.01, "seed": 1}
    TRAIN_WORD = "changes"
    SWITCHES = ("places", "mask", "divide")

    def __init__(self, m: "Machine") -> None:
        """Make the tables of numbers: letter cards, place cards, answer cards and three grids.

        Args:
            m: the Machine they belong to

        Example:
            ```python
            m = Machine(Kinds.ATTENTION, lookback=4, numbers_per_card=8, heads=2, letters="abc")
            [(len(t.v), len(t.v[0])) for t in m.brain.tables]
            # → [(3, 8), (4, 8), (3, 8), (8, 8), (8, 8), (8, 8)]
            ```
        """
        self.m, D = m, m.numbers_per_card
        if D % m.heads:
            raise MachineError("%d numbers cannot be shared equally by %d heads. Try %s."
                               % (D, m.heads, ", ".join(str(h) for h in range(1, D + 1) if D % h == 0)))
        r, letters = m.random, len(m.letters)
        self.cards = random_table(r, letters, D, 0.5)           # the draws happen in this order
        self.places = random_table(r, m.lookback, D, 0.5)
        self.answers = random_table(r, letters, D, 0.5)
        self.build(r, D)
        self.changes = 0
        self.steps = 0                          # Adam's own count: 0 again if its memory is not saved
        self.picker = type(r)(m.seed + 100)                     # picks the windows of text
        self.sent = None                        # the way back of the last blame, for machine.look_blame

    def build(self, r: random.Random, D: int) -> None:
        """Make the layers that come after the cards: here, the three grids of one look.

        Args:
            r: a random number maker
            D: how many numbers per card

        Example:
            ```python
            m = Machine(Kinds.ATTENTION, letters="abc")
            len(m.brain.grids), len(m.brain.grids[0].v)    # → (3, 16)
            ```
        """
        self.grids = [random_table(r, D, D, 0.3) for _ in range(3)]     # ask, label, content
        self.tables = [self.cards, self.places, self.answers] + self.grids

    def run(self, x: Grid) -> Tuple[Grid, RunBack]:
        """Send a row of words (lists of numbers) through the look.

        Args:
            x: one list of numbers for each letter

        Returns:
            the new lists, and a function that sends blame back

        Example:
            ```python
            m = Machine(Kinds.ATTENTION, numbers_per_card=4, heads=2, letters="abc")
            out, back = m.brain.run([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
            len(out), len(out[0])             # → (2, 4)
            ```
        """
        return look(x, self.grids, self.m.heads, self.m.mask, self.m.divide)

    def inputs(self, cards: Grid) -> Grid:
        """Each card with its place card added. With places=False the cards stay as they are.

        Args:
            cards: the clue's cards

        Returns:
            one list of numbers for each letter
        """
        if not self.m.places:
            return [list(card) for card in cards]
        return [add(card, place) for card, place in zip(cards, self.places.v)]

    def look_input(self, x: Grid, block: int) -> Tuple[Grid, "Brain"]:
        """The words as the look reads them, and what holds its grids. machine.look uses this.

        Args:
            x: the cards of the clue, with their place cards
            block: 1: an attention machine has one look

        Returns:
            the words going into the look, and the holder of the grids
        """
        return x, self

    def holders(self) -> list:
        """What holds the three grids of each block: here only this one.

        Returns:
            a list of things with .grids
        """
        return [self]

    def looks(self, back: RunBack) -> List[LookBack]:
        """The look's own way back, one for each look. machine.look_blame uses this.

        Args:
            back: what forward() gave last

        Returns:
            a list with one function for each look
        """
        return [back]

    def nothing_kept(self) -> List[Kept]:
        """Room for the labels and contents to keep while writing, one pair for each look.

        Returns:
            a list of (labels, contents), all empty
        """
        return [([], []) for _ in range(self.m.blocks * self.m.uses)]

    def read_one(self, i: int, place: int, kept: List[Kept]) -> Vector:
        """Read ONE new letter. The labels and contents of the letters before it are in kept.

        Args:
            i: the place of the letter's card
            place: which letter of the clue it is, from 0
            kept: from nothing_kept, filled by the letters before

        Returns:
            the finished list of this letter, the same as pool gives for the whole clue

        Example:
            ```python
            m = Machine(Kinds.TRANSFORMER, letters="abc")
            kept = m.brain.nothing_kept()
            pools = [m.brain.read_one(i, place, kept) for place, i in enumerate(m.brain.ids("abc"))]
            pools[-1] == m.brain.pool("abc")    # → True
            ```
        """
        card = self.cards.v[i]
        return self.run_one([add(card, self.places.v[place]) if self.m.places else list(card)], kept)[0]

    def run_one(self, word: Grid, kept: List[Kept]) -> Grid:
        """One new word through the look, with what was kept.

        Args:
            word: the new word, as a row of one word
            kept: one pair of labels and contents for each look

        Returns:
            the new list for this word, as a row of one word
        """
        return look_one(word, self.grids, self.m.heads, self.m.divide, kept[0])

    def trained(self) -> bool:
        """Has it learned anything yet?

        Returns:
            True after at least one change

        Example:
            ```python
            m = Machine(Kinds.ATTENTION)
            m.brain.trained()                 # → False
            loss = m.train("the cat sat on the mat. " * 3, changes=1, show=False)
            m.brain.trained()                 # → True
            ```
        """
        return self.changes > 0

    def add_letters(self, new: Sequence[str]) -> None:
        """Give each new letter a letter card and an answer card.

        Args:
            new: a list of letters

        Example:
            ```python
            m = Machine(Kinds.ATTENTION, letters="ab")
            m.brain.add_letters(["c"])
            "".join(m.letters), len(m.brain.cards.v), len(m.brain.answers.v)    # → ('abc', 3, 3)
            ```
        """
        r = new_card_random(self.m.seed, len(self.m.letters))
        for ch in new:                                  # one more letter card and answer card each
            self.m.letters.append(ch)
            for table in (self.cards, self.answers):
                table.v.append([r.uniform(-0.5, 0.5) for _ in range(self.m.numbers_per_card)])
                for memory in (table.b, table.m, table.s):
                    memory.append([0.0] * self.m.numbers_per_card)

    def ids(self, clue: str) -> List[int]:
        """The places of the clue's last letters in the list of letters.

        Args:
            clue: some letters

        Returns:
            a number for each letter

        Example:
            ```python
            m = Machine(Kinds.ATTENTION, lookback=4, letters="abcdefgh")
            m.brain.ids("abcdefgh")           # → [4, 5, 6, 7]
            ```
        """
        return [self.m.letters.index(ch) for ch in self.m.split(clue)[-self.m.lookback:]]

    def forward(self, ids: Sequence[int]) -> Tuple[Grid, Callable[[Grid], None], RunBack]:
        """Go from card places to the finished lists: add each letter's card to its place's card, then look.

        Args:
            ids: card places

        Returns:
            the lists, a function that sends blame back to the cards, and the look's own

        Example:
            ```python
            m = Machine(Kinds.ATTENTION, letters="abc")
            pools, back, _ = m.brain.forward([0, 1, 2])
            len(pools), len(pools[0])         # → (3, 16)
            ```
        """
        x = self.inputs([self.cards.v[i] for i in ids])
        pools, back = self.run(x)
        def back_all(pool_blames: Grid) -> None:
            for k, (i, blame) in enumerate(zip(ids, back(pool_blames))):    # word card and place card
                self.cards.b[i] = add(self.cards.b[i], blame)
                if self.m.places:
                    self.places.b[k] = add(self.places.b[k], blame)
        return pools, back_all, back

    def make_pool(self, picked: Grid) -> Vector:
        """The finished list of the last card, from the clue's cards.

        Args:
            picked: the clue's cards

        Returns:
            a list of numbers
        """
        return self.run(self.inputs(picked))[0][-1]

    def pool(self, clue: str) -> Vector:
        """The finished list of the last letter: what the answer is guessed from.

        Args:
            clue: some letters

        Returns:
            a list of numbers

        Example:
            ```python
            m = Machine(Kinds.ATTENTION, letters="abc")
            len(m.brain.pool("abc"))          # → 16
            ```
        """
        return self.forward(self.ids(clue))[0][-1]

    def scores(self, clue: str) -> Vector:
        """A score for every letter after this clue.

        Args:
            clue: some letters

        Returns:
            one score for each letter

        Example:
            ```python
            m = Machine(Kinds.ATTENTION, letters="abc")
            [round(s, 3) for s in m.brain.scores("ab")]    # → [-0.326, 0.138, 0.127]
            ```
        """
        return score_all(self.answers.v, self.pool(clue))

    def shares(self, clue: str) -> Vector:
        """The scores turned into shares that add up to 1.

        Args:
            clue: some letters

        Returns:
            one share for each letter

        Example:
            ```python
            m = Machine(Kinds.ATTENTION, letters="abc")
            [round(s, 3) for s in m.brain.shares("ab")]    # → [0.24, 0.382, 0.378]
            ```
        """
        return softmax(self.scores(clue))

    def guess(self, clue: str) -> str:
        """The letter with the biggest score.

        Args:
            clue: some letters

        Returns:
            one letter

        Example:
            ```python
            m = Machine(Kinds.ATTENTION, letters="abc")
            m.brain.guess("ab")               # → 'b'
            ```
        """
        return self.m.letters[biggest(self.scores(clue))]

    def add_blame(self, window: Sequence[int], answers: Sequence[int]) -> float:
        """Guess the next letter at every place of one piece of text, and add up the blame.

        Args:
            window: card places of the piece
            answers: the right next letter's place, for each of them

        Returns:
            the loss, added over the piece

        Example:
            ```python
            m = Machine(Kinds.ATTENTION, letters="abc")
            round(m.brain.add_blame([0, 1, 2], [1, 2, 0]), 3)    # → 3.559
            ```
        """
        return self.add_blame_at(window, dict(enumerate(answers)))

    def add_blame_at(self, window: Sequence[int], answers: Dict[int, int]) -> float:
        """Guess the next letter only at the places you say, and add up the blame.

        Args:
            window: card places of the piece
            answers: for each place that guesses (from 0), the right next letter's place

        Returns:
            the loss, added over those places

        Example:
            ```python
            m = Machine(Kinds.ATTENTION, letters="abc")
            round(m.brain.add_blame_at([0, 1, 2], {2: 0}), 3)    # → 1.323
            ```
        """
        pools, back, self.sent = self.forward(window)      # sent: machine.look_blame reads it afterwards
        pool_blames, loss = [], 0.0
        for place, pool in enumerate(pools):
            if place not in answers:
                pool_blames.append([0.0] * len(pool))
                continue
            answer = answers[place]
            shares = softmax(score_all(self.answers.v, pool))
            loss += how_wrong(shares, answer)
            shares[answer] -= 1                                  # blame on each letter
            pool_blames.append(mix(shares, self.answers.v))
            for j, b in enumerate(shares):                       # Way 1: the answer cards
                self.answers.b[j] = add(self.answers.b[j], times(pool, b))
        back(pool_blames)                                        # Way 2: back through every step
        return loss

    def train(self, text: str, changes: int, say: Say) -> float:
        """Change the numbers many times, each from 32 pieces of text picked by chance. machine.train calls this.

        Args:
            text: longer than lookback
            changes: how many changes
            say: called after each with (change, changes, loss)

        Returns:
            the loss, averaged over the last 100 changes

        Example:
            ```python
            m = Machine(Kinds.ATTENTION, letters="abc")
            loss = m.brain.train("abcabcabcabc", 2, lambda n, total, loss: print(n, "of", total, round(loss, 3)))
            # → 1 of 2 1.12
            # → 2 of 2 1.076
            round(loss, 3)                    # → 1.098
            ```
        """
        place = {ch: i for i, ch in enumerate(self.m.letters)}
        numbers = [place[ch] for ch in self.m.split(text)]
        window, losses = self.m.lookback, []
        for t in self.tables:                   # a stopped training leaves no blame behind
            t.b = [[0.0] * len(row) for row in t.v]
        for n in range(1, changes + 1):
            loss = 0.0
            for _ in range(BATCH):
                s = self.picker.randrange(len(numbers) - window)
                loss += self.add_blame(numbers[s:s + window], numbers[s + 1:s + window + 1])
            self.changes += 1
            self.steps += 1
            adam(self.tables, self.steps, BATCH * window, self.m.step)
            losses.append(loss / (BATCH * window))
            say(n, changes, losses[-1])
        last = losses[-100:]
        return sum(last) / len(last)        # the loss, average of the last 100 changes

    def train_on(self, pieces: List[Tuple[List[int], Dict[int, int]]], times: int, chance: bool,
                 restart: bool, say: Say) -> float:
        """Learn from pieces you chose. machine.train_on calls this.

        Args:
            pieces: (card places, the right answer at each place that guesses)
            times: how many changes
            chance: True: each change takes 32 pieces picked by chance and steps with Adam (as train does).
                False: every change reads every piece and takes a plain step, old - step x average blame
            restart: forget Adam's memory and start the picking dice again
            say: called after each change with (change, changes, loss)

        Returns:
            the loss, averaged over the last 100 changes (0 when there were none)
        """
        for t in self.tables:
            t.b = [[0.0] * len(row) for row in t.v]
            if restart:
                t.m, t.s = [[0.0] * len(row) for row in t.v], [[0.0] * len(row) for row in t.v]
        if restart:
            self.steps = 0
            self.picker = type(self.picker)(self.m.seed + 100)
        losses = []
        for n in range(1, times + 1):
            batch = self.picker.sample(pieces, min(BATCH, len(pieces))) if chance else pieces
            loss, guesses = 0.0, 0
            for window, answers in batch:
                loss += self.add_blame_at(window, answers)
                guesses += len(answers)
            self.changes += 1
            if chance:
                self.steps += 1
                adam(self.tables, self.steps, guesses, self.m.step)
            else:
                for t in self.tables:
                    change_cards(t.v, t.b, self.m.step, guesses)
                    t.b = [[0.0] * len(row) for row in t.v]
            losses.append(loss / guesses)
            say(n, times, losses[-1])
        last = losses[-100:]
        return sum(last) / len(last) if last else 0.0

    def size(self) -> int:
        """How many numbers the machine has to learn.

        Returns:
            a count

        Example:
            ```python
            Machine(Kinds.ATTENTION, letters=COURSE_LETTERS).brain.size()    # → 1664
            ```
        """
        unused = [] if self.m.places else [self.places]
        return sum(len(row) for t in self.tables if t not in unused for row in t.v)

    def explain(self, clue: str) -> None:
        """Print how much the last letter takes from each letter, for every head.

        Args:
            clue: some letters

        Example:
            ```python
            m = Machine(Kinds.ATTENTION, lookback=4, numbers_per_card=4, heads=2, letters="abc")
            m.brain.explain("abc")
            # → clue: 'abc'
            # →   block 1, head 1, the last letter looks at: 'a' 34% 'b' 34% 'c' 32%
            # →   block 1, head 2, the last letter looks at: 'a' 33% 'b' 34% 'c' 33%
            ```
        """
        used = self.m.split(clue)[-self.m.lookback:]
        _, _, back = self.forward(self.ids(clue))
        print("clue:", repr(self.m.join(used)))
        for number, shares in enumerate(self.look_shares(back), 1):
            for head, rows in enumerate(shares, 1):
                print("  block %d, head %d, the last letter looks at:" % (number, head),
                      " ".join("%r %.0f%%" % (ch, 100 * s) for ch, s in zip(used, rows[-1])))

    def look_shares(self, back: RunBack) -> List[List[Grid]]:
        """The shares of the last look, one set for each block.

        Args:
            back: what forward() gave

        Returns:
            block, then head, then letter, then the shares over earlier letters

        Example:
            ```python
            m = Machine(Kinds.ATTENTION, numbers_per_card=4, heads=2, letters="abc")
            _, _, back = m.brain.forward([0, 1])
            shares = m.brain.look_shares(back)
            len(shares), len(shares[0])       # → (1, 2)
            [[round(s, 2) for s in row] for row in shares[0][0]]    # → [[1.0], [0.5, 0.5]]
            ```
        """
        return [back.shares]                # one look

    # --- saving ---
    def state(self, memory: bool = True) -> SavedMachine:
        """Everything needed to save the machine.

        Args:
            memory: also keep what is needed to carry on training exactly

        Returns:
            a dictionary

        Example:
            ```python
            m = Machine(Kinds.ATTENTION, letters="abc")
            data = m.brain.state(memory=False)
            data["kind"], data["heads"], data["changes"]    # → ('attention', 4, 0)
            "memory" in data, "memory" in m.brain.state()    # → (False, True)
            ```
        """
        data = {"kind": self.NAME, "context": self.m.lookback, "size": self.m.numbers_per_card,
                "heads": self.m.heads, "blocks": self.m.blocks, "step": self.m.step, "seed": self.m.seed,
                "changes": self.changes, "tables": [t.v for t in self.tables]}
        off = {name: False for name in self.SWITCHES if not getattr(self.m, name)}
        if off:                             # only what was switched off, so usual files stay as they were
            data["switches"] = off
        if self.m.uses != 1:
            data["uses"] = self.m.uses
        if memory:                          # Adam's memory and the picker: to carry on exactly
            state = self.picker.getstate()[1]
            data["memory"] = {"m": [t.m for t in self.tables], "s": [t.s for t in self.tables],
                              "picker": list(state), "steps": self.steps}
        return data

    def restore(self, data: SavedMachine) -> None:
        """Put saved numbers back.

        Args:
            data: what state() gave

        Example:
            ```python
            first = Machine(Kinds.ATTENTION, letters="abc", seed=1)
            second = Machine(Kinds.ATTENTION, letters="abc", seed=2)
            second.brain.restore(first.brain.state())
            second.brain.scores("ab") == first.brain.scores("ab")    # → True
            ```
        """
        for t, v in zip(self.tables, data["tables"]):
            t.v = [list(map(float, row)) for row in v]
        self.changes = data["changes"]
        memory = data.get("memory")
        self.steps = memory.get("steps", self.changes) if memory else 0
        for t in self.tables:                   # no blame left over
            t.b = [[0.0] * len(row) for row in t.v]
            if not memory:
                t.m, t.s = [[0.0] * len(row) for row in t.v], [[0.0] * len(row) for row in t.v]
        if memory:
            for t, m, s in zip(self.tables, memory["m"], memory["s"]):
                t.m, t.s = [list(map(float, row)) for row in m], [list(map(float, row)) for row in s]
            self.picker.setstate((3, tuple(memory["picker"]), None))

    NAME = "attention"
