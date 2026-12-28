"""What the average and joined machines share."""

from typing import List, Optional, Sequence, Tuple
from ..shapes import Grid, Group, Question, SavedMachine, Say, Vector
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..machine import Machine

from collections import Counter
from ..blame import add_up_blame, empty_pile, how_wrong
from ..cards import make_cards, new_card_random, score_all
from ..errors import MachineError
from ..layers import go_through, make_layers
from ..learn import change_cards
from ..shares import turn_into_shares, biggest

class CardBrain:
    """The inside of the two card machines, average and joined. Each letter has a card of numbers;
    the cards of the clue are boiled down to one pool; every letter is scored against the pool.
    You reach it as machine.brain.

    Example:
        ```python
        m = Machine(Kinds.AVERAGE, letters=COURSE_LETTERS)
        len(m.brain.cards), len(m.brain.cards[0])    # → (24, 2)
        ```
    """
    TRAIN_WORD = "rounds"

    def __init__(self, m: "Machine") -> None:
        """Make the cards, with random numbers. A one-card machine uses the same cards for clues and answers.

        Args:
            m: the Machine they belong to

        Example:
            ```python
            one = Machine(Kinds.AVERAGE, letters=COURSE_LETTERS)
            one.brain.answers is one.brain.cards    # → True
            two = Machine(Kinds.AVERAGE, cards_per_letter=2, letters=COURSE_LETTERS)
            two.brain.answers is two.brain.cards    # → False
            ```
        """
        self.m = m
        self.rounds_done = 0
        self.cards = make_cards(m.random, len(m.letters), m.numbers_per_card)
        if m.cards_per_letter == 2:
            self.answers = make_cards(m.random, len(m.letters), self.width())
        elif self.width() == m.numbers_per_card:
            self.answers = self.cards                   # one card does both jobs
        else:
            raise MachineError("A joined machine needs two cards for every letter: cards_per_letter=2.")
        self.layers = make_layers(m.random, m.layers, self.width())     # made last, so the cards are the same without them
        self.bias: Optional[Vector] = [0.0] * len(m.letters) if m.bias else None

    def trained(self) -> bool:
        """Has it learned anything yet?

        Returns:
            True after at least one round

        Example:
            ```python
            m = Machine()
            m.train("the cat sat.", rounds=1, show=False)
            m.brain.trained()                 # → True
            Machine().brain.trained()         # → False
            ```
        """
        return self.rounds_done > 0

    def add_letters(self, new: Sequence[str]) -> None:
        """Give each new letter a new card of random numbers.

        Args:
            new: a list of letters that have no card

        Example:
            ```python
            m = Machine(Kinds.AVERAGE, letters="ab")
            m.brain.add_letters(["c"])
            "".join(m.letters), len(m.brain.cards)    # → ('abc', 3)
            ```
        """
        one = self.answers is self.cards
        r = new_card_random(self.m.seed, len(self.m.letters))
        for ch in new:
            self.m.letters.append(ch)
            self.cards += make_cards(r, 1, self.m.numbers_per_card)
            if not one:
                self.answers += make_cards(r, 1, self.width())
            if self.bias is not None:
                self.bias.append(0.0)

    def ids(self, clue: str) -> List[int]:
        """The places of the clue's letters in the list of letters.

        Args:
            clue: some letters

        Returns:
            a number for each letter the machine reads

        Example:
            ```python
            m = Machine(Kinds.AVERAGE, letters="abcdefgh")
            m.brain.ids("cab")                # → [2, 0, 1]
            m.brain.ids("hhhhcab")            # → [7, 2, 0, 1]
            ```
        """
        return [self.m.letters.index(ch) for ch in self.fit(clue)]

    def pool(self, clue: str) -> Vector:
        """Boil the clue's cards down to one list of numbers: averaged, or joined end to end.

        Args:
            clue: some letters

        Returns:
            the pool

        Example:
            ```python
            m = Machine(Kinds.AVERAGE, letters=COURSE_LETTERS)
            [round(x, 3) for x in m.brain.pool("the ")]    # → [0.272, -0.494]
            ```
        """
        return self.make_pool([self.cards[i] for i in self.ids(clue)])

    def scores(self, clue: str) -> Vector:
        """A score for every letter after this clue. Bigger means more likely.

        Args:
            clue: some letters

        Returns:
            one score for each letter

        Example:
            ```python
            m = Machine.load("sankofa-8")
            scores = m.brain.scores("the ")
            len(scores), round(max(scores), 3)    # → (24, 7.447)
            ```
        """
        return self.score_pool(self.pool(clue))

    def score_pool(self, pool: Vector) -> Vector:
        """A score for every letter against this pool: through the layers, against the answer cards, plus the bias.

        Args:
            pool: from pool or make_pool

        Returns:
            one score for each letter

        Example:
            ```python
            m = Machine(Kinds.JOINED, layers=1, bias=True, letters=COURSE_LETTERS)
            m.brain.score_pool(m.brain.pool("the ")) == m.brain.scores("the ")    # → True
            ```
        """
        return self.add_bias(score_all(self.answers, go_through(self.layers, pool)[-1]))

    def add_bias(self, scores: Vector) -> Vector:
        """Add each letter's bias to its score. Without bias, the scores stay as they are.

        Args:
            scores: one for each letter

        Returns:
            the scores

        Example:
            ```python
            m = Machine(Kinds.AVERAGE, letters="ab", bias=True)
            m.brain.bias = [0.5, -1.0]
            m.brain.add_bias([2.0, 2.0])      # → [2.5, 1.0]
            ```
        """
        return scores if self.bias is None else [s + b for s, b in zip(scores, self.bias)]

    def shares(self, clue: str) -> Vector:
        """The scores turned into shares that add up to 1.

        Args:
            clue: some letters

        Returns:
            one share for each letter

        Example:
            ```python
            m = Machine.load("sankofa-8")
            shares = m.brain.shares("the ")
            round(max(shares), 3), round(sum(shares), 3)    # → (0.293, 1.0)
            ```
        """
        return turn_into_shares(self.scores(clue))

    def guess(self, clue: str) -> str:
        """The letter with the biggest share.

        Args:
            clue: some letters

        Returns:
            one letter

        Example:
            ```python
            Machine.load("sankofa-8").brain.guess("the ")    # → 'c'
            ```
        """
        return self.m.letters[biggest(self.shares(clue))]

    def groups(self, questions: List[Question]) -> List[Group]:
        """Put together the questions that look the same to the machine, and count their answers,
        so the work is done once for each. An average machine cannot see order: "ab" and "ba" are one group.

        Args:
            questions: (clue, answer) pairs

        Returns:
            a list of (card places, counts of answers)

        Example:
            ```python
            m = Machine(Kinds.AVERAGE, lookback=2, letters="abc")
            m.brain.groups([("ab", "c"), ("ba", "c"), ("ab", "a")])    # → [((0, 1), Counter({2: 2, 0: 1}))]
            ```
        """
        groups = {}
        for clue, answer in questions:
            key = self.key(self.ids(clue))
            groups.setdefault(key, Counter())[self.m.letters.index(answer)] += 1
        return list(groups.items())

    def empty_piles(self) -> Tuple[List[Grid], Optional[Vector]]:
        """Zeros to add the blame of the layers and the bias into.

        Returns:
            a pile for each layer, and a list for the bias (None without bias)

        Example:
            ```python
            m = Machine(Kinds.JOINED, letters="ab", layers=1, bias=True)
            layer_piles, bias_pile = m.brain.empty_piles()
            len(layer_piles), len(layer_piles[0]), bias_pile    # → (1, 32, [0.0, 0.0])
            Machine(Kinds.JOINED, letters="ab").brain.empty_piles()    # → ([], None)
            ```
        """
        return [empty_pile(layer) for layer in self.layers], None if self.bias is None else [0.0] * len(self.bias)

    def find_blame(self, groups: List[Group], layer_piles: Optional[List[Grid]] = None,
                   bias_pile: Optional[Vector] = None) -> Tuple[Grid, Grid, float, int]:
        """The blame for every card, over all the groups.

        Args:
            groups: what groups() gives
            layer_piles, bias_pile: from empty_piles, to add the blame of the layers and the bias into

        Returns:
            blame for the clue cards, blame for the answer cards, total loss, number right

        Example:
            ```python
            m = Machine(letters=COURSE_LETTERS)
            questions = m.generate_questions("the cat sat.")
            clue_pile, answer_pile, loss, right = m.brain.find_blame(m.brain.groups(questions))
            round(loss / len(questions), 3), right    # → (3.149, 0)
            ```
        """
        return add_up_blame(self, self.cards, self.answers, groups, layer_piles, bias_pile)

    def change(self, clue_pile: Grid, answer_pile: Grid, count: int, layer_piles: Sequence[Grid] = (),
               bias_pile: Optional[Vector] = None) -> None:
        """Move every number one step against its blame.

        Args:
            clue_pile: blame for the clue cards
            answer_pile: blame for the answer cards
            count: how many questions the blame was added over
            layer_piles, bias_pile: blame for the layers and the bias, if it has them

        Example:
            ```python
            m = Machine(letters=COURSE_LETTERS)
            groups = m.brain.groups([("the ", "c")])
            clue_pile, answer_pile, before, _ = m.brain.find_blame(groups)
            m.brain.change(clue_pile, answer_pile, 1)
            after = m.brain.find_blame(groups)[2]
            round(before, 3), round(after, 3)    # → (2.926, 2.732)
            ```
        """
        one = self.answers is self.cards
        change_cards(self.cards, clue_pile, self.m.step, count)
        if not one:
            change_cards(self.answers, answer_pile, self.m.step, count)
        for layer, pile in zip(self.layers, layer_piles):
            change_cards(layer, pile, self.m.step, count)
        if self.bias is not None and bias_pile is not None:
            row = [self.bias]                       # one row of numbers, changed like a card
            change_cards(row, [bias_pile], self.m.step, count)
            self.bias = row[0]

    def train(self, questions: List[Question], rounds: int, say: Say) -> None:
        """Do many rounds of: find the blame, change the cards. machine.train calls this.

        Args:
            questions: (clue, answer) pairs
            rounds: how many times
            say: called each round with (round, rounds, loss)

        Example:
            ```python
            m = Machine(letters=COURSE_LETTERS)
            questions = m.generate_questions("the cat sat.")
            m.brain.train(questions, 3, lambda r, rounds, loss: print(r, "of", rounds, round(loss, 3)))
            # → 1 of 3 3.149
            # → 2 of 3 3.118
            # → 3 of 3 3.083
            ```
        """
        groups = self.groups(questions)
        for r in range(1, rounds + 1):
            layer_piles, bias_pile = self.empty_piles()
            clue_pile, answer_pile, loss, _ = self.find_blame(groups, layer_piles, bias_pile)
            say(r, rounds, loss / len(questions))
            self.change(clue_pile, answer_pile, len(questions), layer_piles, bias_pile)
            self.rounds_done += 1

    def size(self) -> int:
        """How many numbers the machine has to learn.

        Returns:
            a count

        Example:
            ```python
            Machine(Kinds.AVERAGE, letters=COURSE_LETTERS).brain.size()    # → 48
            Machine(Kinds.JOINED, letters=COURSE_LETTERS).brain.size()    # → 960
            Machine(Kinds.JOINED, letters=COURSE_LETTERS, layers=1, bias=True).brain.size()    # → 2008
            ```
        """
        tables = [self.cards] + ([] if self.answers is self.cards else [self.answers]) + self.layers
        return sum(len(card) for table in tables for card in table) + len(self.bias or [])

    def explain(self, clue: str) -> None:
        """Print the cards of the clue, the pool they make, and what comes out of each layer.

        Args:
            clue: some letters

        Example:
            ```python
            m = Machine(letters=COURSE_LETTERS)
            m.brain.explain("the ")
            # → clue: 'the '
            # →   card of 't': [-0.450, -0.554]
            # →   card of 'h': [0.473, 0.353]
            # →   card of 'e': [0.784, -0.826]
            # →   card of ' ': [0.279, -0.950]
            # → pool (the average of the cards): [0.272, -0.494]
            ```
        """
        used = self.fit(clue)
        numbers = lambda xs: "[" + ", ".join("%.3f" % x for x in xs) + "]"
        print("clue:", repr(self.m.join(used)))
        for ch, i in zip(used, self.ids(clue)):
            print("  card of %r: %s" % (ch, numbers(self.cards[i])))
        pool = self.pool(clue)
        print("pool (%s):" % self.POOLED, numbers(pool))
        for n, out in enumerate(go_through(self.layers, pool)[1:], 1):
            print("layer %d (%d scores, %d of them below 0 and turned into 0):" % (n, len(out), sum(not x for x in out)), numbers(out))

    def state(self) -> SavedMachine:
        """Everything needed to save the machine.

        Returns:
            a dictionary

        Example:
            ```python
            m = Machine(Kinds.AVERAGE, letters="ab")
            data = m.brain.state()
            sorted(data)                      # → ['answer', 'clue', 'context', 'pooling', 'rounds', 'seed', 'step']
            data["pooling"], data["rounds"]    # → ('average', 0)
            ```
        """
        data = {"context": self.m.lookback, "pooling": self.POOLING, "step": self.m.step,
                "clue": self.cards, "answer": None if self.answers is self.cards else self.answers,
                "rounds": self.rounds_done, "seed": self.m.seed}
        if self.layers:                         # only when it has them, so that other files stay as they were
            data["layers"] = self.layers
        if self.bias is not None:
            data["bias"] = self.bias
        return data

    def restore(self, data: SavedMachine) -> None:
        """Put saved numbers back into the cards.

        Args:
            data: what state() gave

        Example:
            ```python
            first = Machine(letters="abc", seed=1)
            second = Machine(letters="abc", seed=2)
            second.brain.cards == first.brain.cards    # → False
            second.brain.restore(first.brain.state())
            second.brain.cards == first.brain.cards    # → True
            ```
        """
        self.cards = [list(map(float, row)) for row in data["clue"]]
        self.answers = self.cards if data["answer"] is None else [list(map(float, row)) for row in data["answer"]]
        self.layers = [[list(map(float, card)) for card in layer] for layer in data.get("layers", [])]
        self.bias = list(map(float, data["bias"])) if "bias" in data else None
        self.rounds_done = data.get("rounds", 1)
