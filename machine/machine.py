"""The Machine: everything is reached from here. Each kind of machine has its own file in kinds/."""

from .shapes import BrainKind, Grid

import math, random
from pathlib import Path
import functools
import os
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

from .kind_names import Kinds
from . import files
from .blame import how_wrong
from .cards import COURSE_LETTERS
from .errors import MachineError
from .kinds import KINDS, load_kind
from .shares import turn_into_shares, biggest
from .text import read_text, generate_questions, check_text, split_letters

Questions = List[Tuple[str, str]]        # (clue, answer) pairs

if TYPE_CHECKING:
    _on_machine_or_class = staticmethod          # what editors should see: both ways take just a name
else:
    class _on_machine_or_class:
        """Lets load work both ways: Machine.load(name) makes a machine, machine.load(name) fills this one."""

        def __init__(self, function):
            self.function = function

        def __get__(self, machine, cls):
            @functools.wraps(self.function)
            def load(name=None):
                return cls._load(machine, name)
            return load


class Machine:
    """A small language model: it reads text and learns to guess the next letter.

    Everything in this library is reached from a Machine. There are five kinds:
      "counting"     counts which letter came after each clue
      "average"      a card for every letter, the clue's cards averaged
      "joined"       the clue's cards put side by side, so order counts
      "attention"    every letter chooses how much to take from the letters before it
      "transformer"  blocks that look, think, add and normalise

    How you use one:
      1. make it          machine = Machine(Kinds.AVERAGE)
      2. give it text     machine.train(text)
      3. ask it           machine.guess("the ")  or  machine.write("the ")

    A new machine knows nothing: its cards hold random numbers. Training changes the numbers so that
    the loss (how wrong it is) goes down. You can save a trained machine and load it later, or start
    from a ready-made one and skip the training.

    It learns whatever letters your text has: any language, capitals, digits and emojis. The course
    articles use their own 24 letters in a fixed order: pass letters=COURSE_LETTERS for their exact numbers.

    Args:
        kind: which of the five machines
        lookback: how many letters it looks back at
        numbers_per_card: how many numbers are on each card
        cards_per_letter: 1, or 2 (a clue card and an answer card)
        heads: attention kinds: how many looks side by side
        blocks: transformer: how many blocks
        step: how big each change of the numbers is
        seed: a number that fixes this machine's random starting cards (42, or 1 for attention and
            transformer). Same seed, settings and text: the same machine every time, with the same loss.
            Change it to start from different cards and see how much of a result was luck.
        letters: the letters it has cards for

    Example:
        >>> from machine import Machine, Models, COURSE_LETTERS, Kinds
        >>> m = Machine(Kinds.AVERAGE, lookback=4, numbers_per_card=2, letters=COURSE_LETTERS)
        >>> text = m.read_text("data.txt")
        >>> m.train(text, rounds=100, show=False)
        >>> m.count_right(m.generate_questions(text))
        84

        Any text works, emojis included. The machine takes its letters from it:

        >>> fun = Machine(Kinds.COUNTING)
        >>> fun.train("🐱🐶🎉🐱🐶🎉")
        >>> fun.guess("🐶")
        '🎉'

    About the seed: a new machine's cards are filled with random numbers, and seed fixes which ones:

        >>> first, again = Machine(letters="abc", seed=5), Machine(letters="abc", seed=5)
        >>> first.pick_up_cards("a") == again.pick_up_cards("a")  # doctest: +ELLIPSIS
        (not trained yet...
        True
        >>> Machine(letters="abc", seed=6).pick_up_cards("a") == first.pick_up_cards("a")  # doctest: +ELLIPSIS
        (not trained yet...
        False
    """
    def __init__(self, kind: Optional[str] = None, lookback: Optional[int] = None, numbers_per_card: Optional[int] = None,
                 cards_per_letter: Optional[int] = None, heads: Optional[int] = None, blocks: Optional[int] = None,
                 step: Optional[float] = None, seed: Optional[int] = None, letters: Optional[str] = None) -> None:
        # what you chose yourself, so that load can tell you if a saved machine does not fit it
        self._chosen = {name: value for name, value in (("kind", kind and str(kind)), ("lookback", lookback),
                        ("numbers_per_card", numbers_per_card), ("cards_per_letter", cards_per_letter),
                        ("heads", heads), ("blocks", blocks), ("step", step), ("seed", seed)) if value is not None}
        kind = str(kind or Kinds.AVERAGE)    # Kinds.JOINED and "joined" are the same
        if kind in files.ready_made() and kind not in KINDS:
            raise MachineError('"%s" is a saved machine, not a kind. Use machine = Machine() and then '
                               'machine.load("%s").' % (kind, kind))
        Brain = load_kind(kind)
        self.kind = kind
        self.letters = split_letters(letters or "") if isinstance(letters or "", str) else list(letters)
        self._Brain, self._given_letters = Brain, letters is not None
        given = dict(lookback=lookback, numbers_per_card=numbers_per_card, cards_per_letter=cards_per_letter,
                     heads=heads, blocks=blocks, step=step, seed=seed)
        for name, value in given.items():
            if value is not None and name not in Brain.DEFAULTS and name != "step":
                raise MachineError("A %s machine has no setting called %s." % (kind, name))
            setattr(self, name, value if value is not None else Brain.DEFAULTS.get(name))
        if self.lookback < 1:
            raise MachineError("lookback must be 1 or more.")
        if self.step is None and kind in ("average", "joined"):     # one card learns with small steps
            self.step = 0.5 if (kind == "average" and self.cards_per_letter == 1) else 1.5
        self.random = random.Random(self.seed)
        self.brain: "BrainKind" = Brain(self)
        self._warned = False

    def __repr__(self) -> str:
        """What you see when you print a machine: its kind, settings, size and whether it has learned.

        Returns:
            a line of text

        Example:
            >>> from machine import Machine, Models
            >>> print(Machine.load(Models.SANKOFA_8))
            <joined machine: lookback=4, numbers_per_card=8, cards_per_letter=2, step=1.5 | 960 numbers | trained>
        """
        settings = ", ".join("%s=%s" % (n, getattr(self, n)) for n in self.brain.DEFAULTS if n != "seed")
        if self.step is not None and "step" not in self.brain.DEFAULTS:
            settings += ", step=%s" % self.step
        what = "counts" if self.kind == "counting" else "numbers"
        size = "%d %s" % (self.brain.size(), what) if self.letters else "no cards until it reads some text"
        return "<%s machine: %s | %s | %s>" % (self.kind, settings, size,
                                                  "trained" if self.brain.trained() else "not trained yet")

    # --- the text ---
    def read_text(self, name: str) -> str:
        """Read your own file, or one that comes with the library.

        Args:
            name: a path, or 'data.txt' (small) or 'big.txt'

        Returns:
            the whole text

        Example:
            >>> from machine import Machine, Models
            >>> Machine().read_text("data.txt")[:14]
            'the little cat'
        """
        return read_text(name)

    def generate_questions(self, text: str) -> Questions:
        """Cut text into practice questions, using this machine's lookback. The next letter is the answer; then slide along by one.

        This is what train does for you before it learns. A text of 100 letters with lookback 4 gives 96
        questions. A new machine also takes its letters from the text here.

        Args:
            text: any string, at least lookback + 1 letters

        Returns:
            a list of (clue, answer) pairs

        Example:
            >>> from machine import Machine, Models
            >>> Machine(lookback=4).generate_questions("the cat")
            [('the ', 'c'), ('he c', 'a'), ('e ca', 't')]

            A longer lookback means longer clues and fewer questions:

            >>> Machine(lookback=6).generate_questions("the cat.")
            [('the ca', 't'), ('he cat', '.')]

            Too little text:

            >>> Machine(lookback=4).generate_questions("the")  # doctest: +ELLIPSIS
            Traceback (most recent call last):
                ...
            machine.errors.MachineError: I need at least 5 letters...
        """
        check_text(text)
        if not self.brain.trained():
            self._take_letters(text)
        return generate_questions(text, self.lookback)

    # --- guessing ---
    def check_clue(self, clue: str, guessing: bool = True) -> None:
        """Stop with a clear message if the machine cannot read this clue.

        Args:
            clue: some letters
            guessing: also warn that an untrained machine guesses at random

        Example:
            >>> from machine import Machine, Models
            >>> m = Machine(letters="abc")
            >>> m.check_clue("cab", guessing=False)
            >>> m.check_clue("cat", guessing=False)
            Traceback (most recent call last):
                ...
            machine.errors.MachineError: I have no card for 't'. Train on text that has it. I know these letters: 'abc'
        """
        if not clue:
            raise MachineError("Give me at least one letter.")
        if not self.letters:
            raise MachineError("I have not seen any text yet. Train me first, or give me letters=.")
        for ch in split_letters(clue):
            if ch not in self.letters:
                raise MachineError("I have no card for %r. Train on text that has it. I know these letters: %r" % (ch, "".join(self.letters)))
        if guessing and not self.brain.trained() and not self._warned:
            if self.kind != "counting":
                print("(not trained yet, so this is a random guess)")
                self._warned = True

    def cards_only(self, what: str) -> None:
        """Stop with a clear message if this needs cards of the average or joined kind.

        Args:
            what: the name of the thing that was asked for

        Example:
            >>> from machine import Machine, Models, Kinds
            >>> Machine(Kinds.AVERAGE).cards_only("find_blame")
            >>> Machine(Kinds.COUNTING).cards_only("find_blame")
            Traceback (most recent call last):
                ...
            machine.errors.MachineError: find_blame works on the average and joined machines, not on the counting machine.
        """
        if self.kind not in ("average", "joined"):
            raise MachineError("%s works on the average and joined machines, not on the %s machine." % (what, self.kind))

    def pick_up_cards(self, clue: str) -> List[List[float]]:
        """The first step of a guess: one card for each letter of the clue.

        Args:
            clue: the letters to go on from, such as 'the '

        Returns:
            a list of cards, each a list of numbers

        Example:
            >>> from machine import Machine, Models
            >>> len(Machine.load(Models.SANKOFA_8).pick_up_cards("the "))
            4
        """
        if self.kind == "counting":
            raise MachineError("A counting machine has no cards.")
        self.check_clue(clue)
        cards = self.brain.cards if self.kind in ("average", "joined") else self.brain.cards.v
        fit = self.brain.fit(clue) if self.kind in ("average", "joined") else split_letters(clue)[-self.lookback:]
        return [cards[self.letters.index(ch)] for ch in fit]

    def make_pool(self, clue: str) -> List[float]:
        """The second step: turn the clue's cards into one list of numbers. 'average' averages them, 'joined' puts them in a row.

        Args:
            clue: the letters to go on from, such as 'the '

        Returns:
            the pool

        Example:
            >>> from machine import Machine, Models
            >>> len(Machine.load(Models.SANKOFA_8).make_pool("the "))
            32
        """
        if self.kind == "counting":
            raise MachineError("A counting machine has no cards, so no pool.")
        self.check_clue(clue)
        return self.brain.pool(clue)

    def score_all(self, pool: List[float]) -> List[float]:
        """The third step: give every letter a score against the pool.

        Args:
            pool: from make_pool

        Returns:
            one score for each letter

        Example:
            >>> from machine import Machine, Models
            >>> m = Machine.load(Models.SANKOFA_8)
            >>> "%.3f" % max(m.score_all(m.make_pool("the ")))
            '7.447'
        """
        if self.kind == "counting":
            raise MachineError("A counting machine has no cards, so no scores.")
        answers = self.brain.answers if self.kind in ("average", "joined") else self.brain.answers.v
        return [sum(map(float.__mul__, card, pool)) for card in answers]

    def turn_into_shares(self, scores: List[float]) -> List[float]:
        """The fourth step: scores become shares that add up to 1. (Its real name is softmax.)

        Args:
            scores: any list of numbers

        Returns:
            the shares

        Example:
            >>> from machine import Machine, Models
            >>> Machine().turn_into_shares([0.0, 0.0])
            [0.5, 0.5]
        """
        return turn_into_shares(scores)

    def shares(self, clue: str) -> Dict[str, float]:
        """How sure the machine is about every letter.

        Use this to see how sure the machine is, not only what it would pick.

        Args:
            clue: the letters to go on from, such as 'the '

        Returns:
            a share for each letter; together they make 1

        Example:
            >>> from machine import Machine, Models
            >>> "%.3f" % Machine.load(Models.SANKOFA_8).shares("the ")["c"]
            '0.293'

            The three letters it finds most likely:

            >>> shares = Machine.load(Models.SANKOFA_8).shares("the ")
            >>> sorted(shares, key=shares.get, reverse=True)[:3]
            ['c', 'd', 'm']
            >>> round(sum(shares.values()), 6)
            1.0
        """
        self.check_clue(clue)
        return dict(zip(self.letters, self.brain.shares(clue)))

    def guess(self, clue: str) -> str:
        """Guess the next letter: the one with the biggest share.

        Only the last few letters of the clue are read: as many as lookback. A guess never changes the
        machine. The same clue always gets the same guess. An untrained machine still answers, at random.

        Args:
            clue: the letters to go on from, such as 'the '

        Returns:
            one letter

        Example:
            >>> from machine import Machine, Models
            >>> Machine.load(Models.SANKOFA_8).guess("the ")
            'c'

            Only the last 4 letters count for this machine, so a longer clue gives the same answer:

            >>> m = Machine.load(Models.SANKOFA_8)
            >>> m.guess("i can see the ") == m.guess("the ")
            True

            A letter it has no card for:

            >>> m.guess("THE ")  # doctest: +ELLIPSIS
            Traceback (most recent call last):
                ...
            machine.errors.MachineError: I have no card for 'T'. Train on text that has it...
        """
        self.check_clue(clue)
        return self.brain.guess(clue)

    def write(self, start: str, length: int = 50, temperature: Optional[float] = None, seed: int = 7) -> str:
        """Write on: guess a letter, add it, guess again.

        It is guess, over and over. Without a temperature it always takes the biggest share, which often
        goes round in circles. A temperature picks by chance, using the shares: low values stay close to
        the biggest, high values take more risks. The same seed gives the same text again.

        Args:
            start: the letters to start from
            length: how many letters to add
            temperature: leave it out to always take the biggest share; 0.5 is careful, 2 is wild
            seed: only matters when you give a temperature. Picking by chance needs dice, and the seed
                says which rolls you get (7 unless you change it). Same seed: the same text every run.
                Another seed: another text from the same machine.

        Returns:
            the start and what was written

        Example:
            >>> from machine import Machine, Models, Kinds
            >>> Machine(Kinds.COUNTING, letters="the ").write("t", 0)
            't'
            >>> Machine.load(Models.SANKOFA_TRANSFORMER).write("the ", 16)
            'the old dog and the '

            The same seed, the same text:

            >>> m = Machine.load(Models.SANKOFA_8)
            >>> m.write("the ", 30, temperature=0.5) == m.write("the ", 30, temperature=0.5)
            True
            >>> len(m.write("the ", 30, temperature=1.5, seed=2))
            34

            The seed picks the dice. The same seed repeats, another seed differs:

            >>> m.write("the ", 40, temperature=1.5, seed=2) == m.write("the ", 40, temperature=1.5, seed=2)
            True
            >>> m.write("the ", 40, temperature=1.5, seed=2) == m.write("the ", 40, temperature=1.5, seed=3)
            False

            Without a temperature nothing is picked by chance, so the seed changes nothing:

            >>> m.write("the ", 40, seed=2) == m.write("the ", 40, seed=3)
            True
        """
        self.check_clue(start)
        r = random.Random(seed)             # writing has its own random numbers, so training is not disturbed
        text = start
        for _ in range(length):
            try:
                if not temperature:
                    text += self.brain.guess(text)
                else:
                    weights = turn_into_shares([s / temperature for s in self.brain.scores(text)])
                    text += self.letters[r.choices(range(len(self.letters)), weights=weights)[0]]
            except MachineError:
                break                       # a counting machine reached a clue it never saw
        return text

    # --- checking ---
    def how_wrong(self, clue: str, answer: str) -> float:
        """The loss for one question: small when the right letter got a big share.

        Args:
            clue: the letters to go on from, such as 'the '
            answer: the right next letter

        Returns:
            the loss

        Example:
            >>> from machine import Machine, Models
            >>> "%.3f" % Machine.load(Models.SANKOFA_8).how_wrong("the ", "c")
            '1.227'
        """
        self.check_clue(clue + answer)
        return how_wrong(self.brain.shares(clue), self.letters.index(answer))

    def average_loss(self, questions: Questions) -> float:
        """The loss averaged over many questions. Training makes it go down.

        Args:
            questions: pairs of (clue, answer), from generate_questions

        Returns:
            the average loss

        Example:
            >>> from machine import Machine, Models
            >>> m = Machine.load(Models.SANKOFA_8)
            >>> "%.3f" % m.average_loss(m.generate_questions(m.read_text("data.txt")))
            '0.313'
        """
        return sum(self.how_wrong(c, a) for c, a in questions) / len(questions)

    def count_right(self, questions: Questions) -> int:
        """How many questions the guess gets right. Test on text kept away from training too.

        Right on text it trained on can be memory, not learning. Keep some text away and test on that.

        Args:
            questions: pairs of (clue, answer), from generate_questions

        Returns:
            a whole number

        Example:
            >>> from machine import Machine, Models
            >>> m = Machine.load(Models.SANKOFA_8)
            >>> m.count_right(m.generate_questions(m.read_text("data.txt")))
            358

            Train on the first part, test on the rest:

            >>> m = Machine()
            >>> text = m.read_text("data.txt")
            >>> m.train(text[:300], show=False)
            >>> new = m.generate_questions(text[300:])
            >>> 0 <= m.count_right(new) <= len(new)
            True
        """
        memory, right = {}, 0               # the same clue is worked out once. This only saves time.
        for clue, answer in questions:
            if clue not in memory:
                self.check_clue(clue)
                try:
                    memory[clue] = self.brain.guess(clue)
                except MachineError:
                    memory[clue] = None
            right += memory[clue] == answer
        return right

    def explain(self, clue: str) -> None:
        """Print the steps of one guess: the cards, the pool, the biggest scores and shares.

        Nothing is changed. It is the quickest way to see why the machine guesses what it does.

        Args:
            clue: the letters to go on from, such as 'the '

        Example:
            >>> from machine import Machine, Models, Kinds
            >>> Machine.load(Models.SANKOFA_8).explain("the ")   # doctest: +SKIP

            A counting machine shows its counts:

            >>> m = Machine(Kinds.COUNTING)
            >>> m.train("the cat sat.")
            >>> m.explain("a")
            after 'a' I counted: 't' 2
            guess: 't'
        """
        self.check_clue(clue)
        self.brain.explain(clue)
        if self.kind != "counting":
            shares = self.brain.shares(clue)
            scores = self.brain.scores(clue)
            print("the biggest scores, and their shares:")
            for i in sorted(range(len(shares)), key=lambda i: -shares[i])[:4]:
                print("  %-6r score %7.3f   share %5.1f%%" % (self.letters[i], scores[i], 100 * shares[i]))
        print("guess:", repr(self.brain.guess(clue)))

    # --- learning ---
    def find_blame(self, clue: str, answer: str) -> "Blame":
        """Which numbers are to blame for a wrong guess? (average and joined machines)

        The blame says which way each number should move, and how much: a positive blame means make the
        number smaller. change_cards then moves them. A counting machine has no cards, so no blame.

        Args:
            clue: the letters to go on from, such as 'the '
            answer: the right next letter

        Returns:
            a Blame: the blame of every number on every card

        Example:
            >>> from machine import Machine, Models
            >>> m = Machine.load(Models.SANKOFA_8)
            >>> len(m.find_blame("the ", "c").of("t"))
            8

            One question, one step, and the loss before and after:

            >>> m = Machine.load("sankofa-8-untrained")
            >>> before = m.how_wrong("the ", "c")
            (not trained yet, so this is a random guess)
            >>> blame = m.find_blame("the ", "c")
            >>> m.change_cards(blame)
            >>> m.how_wrong("the ", "c") < before
            True
        """
        self.cards_only("find_blame")
        self.check_clue(clue + answer, guessing=False)
        clue_pile, answer_pile, _, _ = self.brain.find_blame(self.brain.groups([(clue, answer)]))
        return Blame(self.letters, clue_pile, answer_pile, 1)

    def add_up_blame(self, questions: Questions) -> "Blame":
        """The blame of many questions, added up. (average and joined machines)

        Args:
            questions: pairs of (clue, answer), from generate_questions

        Returns:
            a Blame

        Example:
            >>> from machine import Machine, Models
            >>> Machine.load(Models.SANKOFA_8).add_up_blame([("the ", "c"), ("he d", "t")]).count
            2
        """
        self.cards_only("add_up_blame")
        clue_pile, answer_pile, _, _ = self.brain.find_blame(self.brain.groups(questions))
        return Blame(self.letters, clue_pile, answer_pile, len(questions))

    def change_cards(self, blame: "Blame") -> None:
        """Move every number one step against its average blame, so the loss goes down.

        Args:
            blame: from find_blame or add_up_blame

        Example:
            >>> from machine import Machine, Models
            >>> m = Machine.load("sankofa-8-untrained")
            >>> before = m.how_wrong("the ", "c")
            (not trained yet, so this is a random guess)
            >>> m.change_cards(m.find_blame("the ", "c"))
            >>> m.how_wrong("the ", "c") < before
            True
        """
        self.cards_only("change_cards")
        self.brain.change(blame.cards, blame.answers, blame.count)
        self.brain.rounds_done += 1

    def _take_letters(self, text: str) -> None:
        """A machine that has not learned yet takes its letters from the text, unless you gave it letters.

        Args:
            text: the text to read

        Example:
            >>> from machine import Machine, Models
            >>> m = Machine()
            >>> m._take_letters("banana")
            >>> m.letters
            ['b', 'a', 'n']
        """
        if self._given_letters:
            return
        wanted = list(dict.fromkeys(split_letters(text)))       # each symbol once, in the order it first appears
        if wanted != self.letters:
            self.letters, self.random = wanted, random.Random(self.seed)
            self.brain = self._Brain(self)                      # new random cards, one for each letter

    def add_letters(self, text: str) -> None:
        """Give any letter in the text that has no card yet a new one. train() does this for you.

        Args:
            text: the text to read

        Example:
            >>> from machine import Machine, Models, Kinds
            >>> m = Machine(Kinds.AVERAGE)
            >>> m.train("the cat", rounds=1, show=False)
            >>> m.add_letters("a zoo")
            (new letters, new random cards: 'zo')
            >>> "".join(m.letters)
            'the cazo'
        """
        if not self.brain.trained():
            self._take_letters(text)
        new = list(dict.fromkeys(ch for ch in split_letters(text) if ch not in self.letters))
        if new:
            self.brain.add_letters(new)
            if self.kind != "counting":
                print("(new letters, new random cards: %r)" % "".join(new))

    def train(self, text: str, rounds: Optional[int] = None, changes: Optional[int] = None, show: bool = True) -> Optional[float]:
        """Learn from text: find the blame and change the numbers, many times. A counting machine just counts.

        What happens in one round (average and joined): every question is asked, the blame of every number
        is added up, then every number moves one step against its blame. For attention and transformer, one
        change does the same with 32 short pieces of the text.

        Calling train again carries on from where it is. More training is not always better: check
        count_right on text the machine has not read.

        Args:
            text: the text to learn from
            rounds: average and joined: how often to read every question (100)
            changes: attention and transformer: how many changes, each from 32 pieces of text (500)
            show: print the loss as it goes

        Returns:
            attention and transformer give back the loss of the last 100 changes; the others give nothing

        Example:
            >>> from machine import Machine, Models, Kinds
            >>> m = Machine(Kinds.COUNTING)
            >>> m.train("the cat sat.")
            >>> m.guess("t")
            'h'

            A card machine: 100 rounds, then check that the loss went down.

            >>> m = Machine(Kinds.JOINED)
            >>> questions = m.generate_questions(m.read_text("data.txt"))
            >>> before = m.average_loss(questions)
            (not trained yet, so this is a random guess)
            >>> m.train(m.read_text("data.txt"), rounds=50, show=False)
            >>> m.average_loss(questions) < before
            True

            The attention kinds count changes, not rounds:

            >>> t = Machine(Kinds.TRANSFORMER)
            >>> loss = t.train("the cat sat on the mat. " * 4, changes=2, show=False)
            >>> loss > 0
            True

            Using the wrong word tells you the right one:

            >>> Machine(Kinds.TRANSFORMER).train("the cat sat on the mat.", rounds=5)  # doctest: +ELLIPSIS
            Traceback (most recent call last):
                ...
            machine.errors.MachineError: A transformer machine has no rounds. Use changes=...
        """
        check_text(text)
        word = self.brain.TRAIN_WORD
        if rounds is not None and word != "rounds":
            raise MachineError("A %s machine has no rounds. %s" % (self.kind,
                               "Use changes=: each change reads 32 pieces of the text." if word else "It counts the text once."))
        if changes is not None and word != "changes":
            raise MachineError("A %s machine does not take changes=. %s" % (self.kind,
                               "Use rounds=: each round reads every question." if word else "It counts the text once."))
        self.add_letters(text)
        questions = self.generate_questions(text)       # also checks that the text is long enough
        if word is None:
            self.brain.train(questions)
            return None
        def say(done: int, total: int, loss: float) -> None:
            if not math.isfinite(loss):
                raise MachineError("The numbers grew too large. Try a smaller step.")
            if show and (done == 1 or done == total or done % max(1, total // 10) == 0):
                print("  %s %4d of %d: loss %.3f" % (word[:-1], done, total, loss), flush=True)
        try:
            if word == "rounds":
                self.brain.train(questions, 100 if rounds is None else rounds, say)
                return None
            return self.brain.train(text, 500 if changes is None else changes, say)
        except OverflowError:
            raise MachineError("The numbers grew too large. Try a smaller step.")

    def train_on(self, questions: Questions, rounds: int = 1) -> None:
        """Learn from questions that you picked yourself, as on the worksheets.

        train cuts a text into questions for you. train_on takes the questions you give it, so you can
        follow one or two of them by hand.

        Args:
            questions: pairs of (clue, answer), from generate_questions
            rounds: how many changes

        Example:
            >>> from machine import Machine, Models
            >>> m = Machine.load("worksheet-one-card")
            >>> m.train_on([("the ", "c"), ("he d", "t")], rounds=2)

            Watch the loss of two questions go down:

            >>> m = Machine.load("worksheet-two-cards")
            >>> two = [("the ", "c"), ("he d", "t")]
            >>> start = m.average_loss(two)
            (not trained yet, so this is a random guess)
            >>> m.train_on(two, rounds=2)
            >>> "%.3f then %.3f" % (start, m.average_loss(two))
            '1.741 then 1.351'
        """
        self.cards_only("train_on")
        self.add_letters("".join(clue + answer for clue, answer in questions))
        for clue, answer in questions:
            self.check_clue(clue + answer, guessing=False)
        self.brain.train(questions, rounds, lambda *_: None)

    # --- saving ---
    @staticmethod
    def ready_made() -> List[str]:
        """The names of the machines that come with the library.

        Returns:
            a list of names for Machine.load

        Example:
            >>> from machine import Machine, Models
            >>> "sankofa-8" in Machine.ready_made()
            True
        """
        return files.ready_made()

    def save(self, name: str, memory: bool = True, about: str = "") -> Path:
        """Save this machine, to load it later. Python and TypeScript read the same files.

        Args:
            name: a short name (goes into the saved/ folder) or a path ending in .json
            memory: attention kinds: also keep what is needed to carry on training exactly
            about: a note kept in the file

        Returns:
            where it was saved

        Example:
            >>> from machine import Machine, Models
            >>> Machine().save("mine")   # doctest: +SKIP
        """
        if str(name) in KINDS:
            raise MachineError('"%s" is the name of a kind of machine. Save it under another name, such as "my-%s".' % (name, name))
        state = self.brain.state(memory) if self.kind in ("attention", "transformer") else self.brain.state()
        joined = "".join(self.letters)           # one string, unless cutting it again would not give the same symbols
        alphabet = joined if split_letters(joined) == self.letters else self.letters
        short = name.rsplit("/", 1)[-1].replace(".json", "")
        data = {"id": short, "name": short, "about": about, "alphabet": alphabet, **state}
        return files.write_machine(name, data)

    @_on_machine_or_class
    def load(name: Optional[str] = None) -> "Machine":
        """Load a saved or ready-made machine. No training is needed to use it.

        machine.load(name) fills the machine you already made. Machine.load(name), or just load(name),
        makes a new one. Both give the machine back.

        The file remembers the kind, the settings, the letters and the numbers. You can guess and write at
        once, and train to carry on.

        Args:
            name: a model from Models, a name you saved, or a path

        Returns:
            the Machine

        Example:
            >>> from machine import Machine, Models, Kinds
            >>> machine = Machine()
            >>> machine.load(Models.SANKOFA_8)
            <joined machine: lookback=4, numbers_per_card=8, cards_per_letter=2, step=1.5 | 960 numbers | trained>
            >>> machine.guess("the ")
            'c'

            In one line:

            >>> Machine.load(Models.SANKOFA_8)
            <joined machine: lookback=4, numbers_per_card=8, cards_per_letter=2, step=1.5 | 960 numbers | trained>

            Start from a ready-made machine and train it on your own words:

            >>> m = Machine.load(Models.SANKOFA_8)
            >>> m.train("a zebra sat. " * 3, rounds=5, show=False)
            (new letters, new random cards: 'z')

            A name that does not exist lists the ones that do:

            >>> Machine.load("nope")  # doctest: +ELLIPSIS
            Traceback (most recent call last):
                ...
            machine.errors.MachineError: There is no saved machine "nope". Ready-made ones: ...

            If you chose a kind or a setting that the saved machine does not have, it says so:

            >>> Machine(Kinds.TRANSFORMER).load(Models.SANKOFA_8)  # doctest: +ELLIPSIS
            Traceback (most recent call last):
                ...
            machine.errors.MachineError: You made a machine with kind transformer, but "sankofa-8" has kind joined...
        """

    @classmethod
    def _load(cls, into: Optional["Machine"], name: Optional[str]) -> "Machine":
        if name is None:
            raise MachineError("Load which one? For example load(Models.SANKOFA_8). Ready-made ones: %s"
                               % ", ".join(files.ready_made()))
        if not isinstance(name, (str, os.PathLike)):
            raise MachineError("load needs the name of a saved machine, for example load(Models.SANKOFA_8).")
        if isinstance(name, Kinds) or str(name) in KINDS:
            raise MachineError('"%s" is a kind of machine, not a saved one. Make it with Machine("%s") and train it, '
                               'or load a model from Models.' % (name, name))
        data = files.read_machine(name)
        kind = files.kind_of(data)
        settings = {"lookback": data["context"], "letters": data["alphabet"]}
        if kind in ("average", "joined"):
            settings.update(numbers_per_card=len(data["clue"][0]), step=data.get("step"),
                            cards_per_letter=1 if data["answer"] is None else 2)
        elif kind != "counting":
            settings.update(numbers_per_card=data["size"], heads=data["heads"], blocks=data["blocks"],
                            step=data["step"], seed=data["seed"])
        loaded = cls(kind, **settings)
        loaded.brain.restore(data)
        if into is None:
            return loaded
        for what, mine in into._chosen.items():
            theirs = getattr(loaded, what)
            if mine != theirs:
                raise MachineError('You made a machine with %s %s, but "%s" has %s %s. Make it with Machine() '
                                   'and load again.' % (what, mine, name, what, theirs))     # nothing has changed yet
        chosen = into._chosen
        into.__dict__.update(loaded.__dict__)        # this machine now holds everything that was saved
        into._chosen, into.brain.m = chosen, into
        return into

class Blame:
    """The blame of every number on every card, as find_blame gives it.

    Example:
        >>> from machine import Machine, Models, COURSE_LETTERS, Kinds
        >>> m = Machine(Kinds.AVERAGE, letters=COURSE_LETTERS)
        >>> blame = m.find_blame("the ", "c")
        >>> [round(x, 3) for x in blame.of("t")]
        [0.076, 0.123]
    """
    def __init__(self, letters: List[str], cards: Grid, answers: Grid, count: int) -> None:
        """Keep the blame of the clue cards and the answer cards, and how many questions it came from.

        Args:
            letters: the machine's letters
            cards: blame for the clue cards
            answers: blame for the answer cards
            count: how many questions

        Example:
            >>> from machine.machine import Blame
            >>> blame = Blame(["a", "b"], [[2.0, -4.0], [0.0, 1.0]], [[0.0, 0.0], [0.0, 0.0]], 2)
            >>> blame.of("a")
            [1.0, -2.0]
        """
        self.letters, self.cards, self.answers, self.count = letters, cards, answers, count

    def of(self, letter: str) -> List[float]:
        """The average blame of the numbers on one letter's clue card.

        Args:
            letter: one letter

        Returns:
            a list of numbers

        Example:
            >>> from machine import Machine, Models
            >>> from machine import COURSE_LETTERS
            >>> m = Machine(letters=COURSE_LETTERS)
            >>> m._warned = True
            >>> "%.3f" % m.find_blame("the ", "c").of("t")[0]
            '0.076'
        """
        return [g / self.count for g in self.cards[self.letters.index(letter)]]
