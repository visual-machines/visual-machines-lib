"""The Machine: everything is reached from here. Each kind of machine has its own file in kinds/."""

from .shapes import BrainKind, Grid

import copy, math, operator, random
from pathlib import Path
import functools
import os
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple, Union

from .kind_names import Kinds
from . import files
from .blame import how_wrong
from .cards import COURSE_LETTERS
from .errors import MachineError, whole as _whole
from .looking import Looking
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


def _a(kind: str) -> str:
    return ("an " if kind[0] in "aeiou" else "a ") + kind


def _extra_rows(letters: List[str], layers: List[Grid], bias: Optional[List[float]]) -> None:
    """Print the cards of every layer, and the bias of every letter, if there are any."""
    numbers = lambda card: " ".join("%7.3f" % (round(x, 3) + 0.0) for x in card)
    for n, layer in enumerate(layers, 1):
        print("layer %d" % n)
        for place, card in enumerate(layer, 1):
            print("  %-6d" % place, numbers(card))
    if bias is not None:
        print("bias")
        for letter, number in zip(letters, bias):
            print("  %-6r" % letter, numbers([number]))


def _rows(letters: List[str], cards: Grid, answers: Grid) -> None:
    """Print one row for every letter: its card, or its clue card and its answer card side by side.

    Answer cards that are longer than clue cards (the joined machine) do not fit on the same row, so
    each one goes on the line right under its clue card.
    """
    numbers = lambda card: " ".join("%7.3f" % (round(x, 3) + 0.0) for x in card)     # + 0.0: never "-0.000"
    for i, letter in enumerate(letters):
        name = "  %-6r" % letter
        if answers is cards:
            print(name, numbers(cards[i]))
        elif len(answers[i]) == len(cards[i]):
            print(name, "clue", numbers(cards[i]), "  answer", numbers(answers[i]))
        else:
            print(name, "clue  ", numbers(cards[i]))
            print(" " * len(name), "answer", numbers(answers[i]))


class Machine(Looking):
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
        letters: the letters it has cards for. A list with whole words, such as ["ann", "taco"], makes a
            word machine: every clue and text is then cut at the spaces
        places: machines that look back: give every place in the clue its own card (True)
        mask: machines that look back: a letter may not look at later letters (True)
        divide: machines that look back: divide the look scores by the square root of the numbers per head (True)
        think: with blocks: a think step after every look (True)
        zero_rule: with blocks: in the think step, a number below 0 becomes 0 (True)
        add: with blocks: add what came in back onto what a step made (True)
        uses: with blocks: go through the same blocks this many times (1). The machine keeps the same
            count of numbers, because every time uses the same ones
        normalise: with blocks: bring every list of numbers to a usual size before a step (True)
        layers: joined and average: how many hidden layers sit between the pool and the answer cards (0).
            Each layer has as many numbers as the pool and turns the ones below 0 into 0
        bias: joined and average: True gives every letter one extra learned number, added to its score
        shorter_clues: counting only. When it has never seen a clue, it drops letters from the front of
            the clue until it finds one it has seen (at least one letter)

    Example:
        ```python
        machine = Machine(Kinds.AVERAGE, lookback=4, numbers_per_card=2, letters=COURSE_LETTERS)
        text = machine.read_text("data.txt")
        machine.train(text, rounds=100, show=False)
        machine.count_right(machine.generate_questions(text))    # → 84
        ```

        Any text works, emojis included. The machine takes its letters from it:

        ```python
        fun = Machine(Kinds.COUNTING)
        fun.train("🐱🐶🎉🐱🐶🎉")
        fun.guess("🐶")                    # → '🎉'
        ```

        A joined machine with one hidden layer, and a bias for every letter:

        ```python
        print(Machine(Kinds.JOINED, layers=1, bias=True, letters=COURSE_LETTERS))
        # → <joined machine: lookback=4, numbers_per_card=8, cards_per_letter=2, step=1.5, layers=1, bias=True | 2008 numbers | not trained yet>
        ```

        A counting machine that looks back 4 letters is stuck at a clue it never read, unless it may
        cut the clue shorter:

        ```python
        helped = Machine(Kinds.COUNTING, lookback=4, shorter_clues=True)
        helped.train("the cat sat.")
        helped.guess("my c")               # → 'a'
        ```

    About the seed: a new machine's cards are filled with random numbers, and seed fixes which ones:

        ```python
        first, again = Machine(letters="abc", seed=5), Machine(letters="abc", seed=5)
        first.pick_up_cards("a") == again.pick_up_cards("a")
        # → True
        Machine(letters="abc", seed=6).pick_up_cards("a") == first.pick_up_cards("a")
        # → False
        ```
    """
    _reading_file = False               # True while load is building a machine from a file
    _warned = False                     # the "not trained yet" note is printed once in a program

    def __init__(self, kind: Optional[str] = None, lookback: Optional[int] = None, numbers_per_card: Optional[int] = None,
                 cards_per_letter: Optional[int] = None, heads: Optional[int] = None, blocks: Optional[int] = None,
                 step: Optional[float] = None, seed: Optional[int] = None, letters: Optional[str] = None,
                 shorter_clues: Optional[bool] = None, places: Optional[bool] = None, mask: Optional[bool] = None,
                 divide: Optional[bool] = None, think: Optional[bool] = None, zero_rule: Optional[bool] = None,
                 add: Optional[bool] = None, normalise: Optional[bool] = None, uses: Optional[int] = None,
                 layers: Optional[int] = None, bias: Optional[bool] = None) -> None:
        switches = dict(places=places, mask=mask, divide=divide, think=think, zero_rule=zero_rule, add=add,
                        normalise=normalise)
        # what you chose yourself, so that load can tell you if a saved machine does not fit it
        self._chosen = {name: value for name, value in (("kind", kind and str(kind)), ("lookback", lookback),
                        ("numbers_per_card", numbers_per_card), ("cards_per_letter", cards_per_letter),
                        ("heads", heads), ("blocks", blocks), ("step", step), ("seed", seed),
                        ("shorter_clues", shorter_clues), ("uses", uses), ("layers", layers), ("bias", bias)) + tuple(switches.items()) if value is not None}
        kind = str(kind or Kinds.AVERAGE)    # Kinds.JOINED and "joined" are the same
        if kind.lower() in KINDS:
            kind = kind.lower()
            if "kind" in self._chosen:
                self._chosen["kind"] = kind
        given_seed, given_blocks = seed, blocks
        if Machine._reading_file:
            seed = blocks = None            # old files may hold values a new machine may not choose
        for name, value, least in (("lookback", lookback, 1), ("numbers_per_card", numbers_per_card, 1),
                                   ("cards_per_letter", cards_per_letter, 1), ("heads", heads, 1),
                                   ("blocks", blocks, 1), ("seed", seed, 0), ("uses", uses, 1)):
            if value is not None:
                _whole(name, value, least)
        if cards_per_letter not in (None, 1, 2):
            raise MachineError("cards_per_letter is 1 or 2.")
        if seed is not None and seed >= 2 ** 32:
            raise MachineError("seed must be smaller than 2 ** 32.")
        if step is not None and (not isinstance(step, (int, float)) or not step > 0):
            raise MachineError("step must be a number above 0.")
        if kind == "counting" and step is not None:
            raise MachineError("A counting machine has no setting called step.")
        if kind == "attention" and blocks not in (None, 1):
            raise MachineError("An attention machine has one look. For more blocks, make a transformer.")
        seed, blocks = given_seed, given_blocks
        if shorter_clues is not None:
            if kind != "counting" and kind in KINDS:
                raise MachineError("%s machine has no setting called shorter_clues." % _a(kind).capitalize())
            if not isinstance(shorter_clues, bool):
                raise MachineError("shorter_clues is True or False, not %r." % (shorter_clues,))
        self.shorter_clues = bool(shorter_clues)
        if layers is not None:
            _whole("layers", layers, 0)
        if bias is not None and not isinstance(bias, bool):
            raise MachineError("bias is True or False, not %r." % (bias,))
        for name, value in (("layers", layers), ("bias", bias)):
            if value and kind in KINDS and kind not in ("average", "joined"):
                raise MachineError("%s machine has no setting called %s. It works on the joined and average machines.%s"
                                   % (_a(kind).capitalize(), name, " Use blocks= to make this one deeper."
                                      if (kind, name) == ("transformer", "layers") else ""))
        self.layers, self.bias = layers or 0, bool(bias)
        if kind in files.ready_made() and kind not in KINDS:
            raise MachineError('"%s" is a saved machine, not a kind. Use machine = Machine() and then '
                               'machine.load("%s").' % (kind, kind))
        Brain = load_kind(kind)
        self.kind = kind
        self.letters = list(dict.fromkeys(split_letters(letters or "") if isinstance(letters or "", str) else letters))
        for s in self.letters:
            if not isinstance(s, str) or not s or (len(split_letters(s)) > 1 and s.split() != [s]):
                raise MachineError("In letters, each one is a letter or a word with no space in it, not %r." % (s,))
        self._Brain, self._given_letters = Brain, letters is not None
        self._chose_letters = letters is not None
        given = dict(lookback=lookback, numbers_per_card=numbers_per_card, cards_per_letter=cards_per_letter,
                     heads=heads, blocks=blocks, step=step, seed=seed)
        for name, value in given.items():
            if value is not None and name not in Brain.DEFAULTS and name != "step":
                raise MachineError("%s machine has no setting called %s." % (_a(kind).capitalize(), name))
            setattr(self, name, value if value is not None else Brain.DEFAULTS.get(name))
        if uses is not None and "uses" not in getattr(Brain, "MORE", ()):
            raise MachineError("%s machine has no setting called uses." % _a(kind).capitalize())
        self.uses = uses or 1
        has = getattr(Brain, "SWITCHES", ())
        for name, value in switches.items():
            if value is not None and name not in has:
                raise MachineError("%s machine has no setting called %s." % (_a(kind).capitalize(), name))
            if value is not None and not isinstance(value, bool):
                raise MachineError("%s is True or False, not %r." % (name, value))
            setattr(self, name, value if value is not None else name in has)
        if self.step is None and kind in ("average", "joined"):     # one card learns with small steps
            self.step = 0.5 if (kind == "average" and self.cards_per_letter == 1) else 1.5
            self.step /= max(1, self.layers)        # more layers change the scores more, so each step is smaller
        self.random = random.Random(self.seed)
        self.brain: "BrainKind" = Brain(self)

    def __repr__(self) -> str:
        """What you see when you print a machine: its kind, settings, size and whether it has learned.

        Returns:
            a line of text

        Example:
            ```python
            print(Machine.load(Models.SANKOFA_8))
            # → <joined machine: lookback=4, numbers_per_card=8, cards_per_letter=2, step=1.5 | 960 numbers | trained>
            ```
        """
        settings = ", ".join("%s=%s" % (n, getattr(self, n)) for n in self.brain.DEFAULTS if n != "seed")
        if self.step is not None and "step" not in self.brain.DEFAULTS:
            settings += ", step=%s" % self.step
        if self.shorter_clues:
            settings += ", shorter_clues=True"
        if self.uses != 1:
            settings += ", uses=%d" % self.uses
        settings += "".join(", %s=False" % n for n in getattr(self.brain, "SWITCHES", ()) if not getattr(self, n))
        if self.layers:
            settings += ", layers=%d" % self.layers
        if self.bias:
            settings += ", bias=True"
        what = "counts" if self.kind == "counting" else "numbers"
        size = "%d %s" % (self.brain.size(), what) if self.letters else "no cards until it reads some text"
        return "<%s machine: %s | %s | %s>" % (self.kind, settings, size,
                                                  "trained" if self.brain.trained() else "not trained yet")

    # --- letters or words ---
    def split(self, text: str) -> List[str]:
        """Cut text into this machine's symbols: letters, or words if any of its symbols is a whole word.

        Args:
            text: any string (a list is taken as already cut)

        Returns:
            a list of symbols

        Example:
            ```python
            Machine(letters=["ann", "had", "."]).split("ann had .")    # → ['ann', 'had', '.']
            Machine(letters="abc").split("ab c")    # → ['a', 'b', ' ', 'c']
            ```
        """
        if isinstance(text, str) and self._words():
            return text.split()
        return split_letters(text)

    def join(self, symbols: List[str]) -> str:
        """Put symbols back into text: words with a space between them, letters with nothing.

        Args:
            symbols: a list of symbols

        Returns:
            the text

        Example:
            ```python
            Machine(letters=["ann", "had"]).join(["ann", "had"])    # → 'ann had'
            ```
        """
        return (" " if self._words() else "").join(symbols)

    def encode(self, text: str) -> List[int]:
        """Turn text into numbers: each letter's ID, which is its place in the machine's list of letters.
        The same ID finds that letter's score in score_all.

        Args:
            text: any string. A word machine gives one ID for each word

        Returns:
            a list of IDs

        Example:
            ```python
            Machine(letters="abc").encode("cab")    # → [2, 0, 1]
            ```
        """
        if not isinstance(text, str):
            raise MachineError("I need text, such as \"the \", not %r." % (text,))
        return [self._place(symbol) for symbol in self.split(text)]

    def decode(self, ids: List[int]) -> str:
        """Turn IDs back into text. It undoes encode.

        Args:
            ids: a list of IDs from encode

        Returns:
            the text

        Example:
            ```python
            Machine(letters="abc").decode([2, 0, 1])    # → 'cab'
            ```
        """
        ids = list(ids)                             # it is read twice, and may be a one-time iterator
        for i in ids:
            if type(i) is not int or not 0 <= i < len(self.letters):
                raise MachineError("No letter has the ID %r. I have %d letters, so the IDs start at 0 and stop before %d."
                                   % (i, len(self.letters), len(self.letters)))
        return self.join([self.letters[i] for i in ids])

    def lookup(self, what: Union[str, int, None] = None) -> Union[str, int, Dict[str, int]]:
        """Look up one letter or one ID. A letter gives its ID, and an ID gives its letter.
        With nothing, it gives the whole map.

        Args:
            what: one letter (or one word, on a word machine), or one ID. Leave it out for the map

        Returns:
            the ID, the letter, or every letter with its ID

        Example:
            ```python
            machine = Machine(letters="abc")
            machine.lookup("c")    # → 2
            machine.lookup(2)      # → 'c'
            machine.lookup()       # → {'a': 0, 'b': 1, 'c': 2}
            ```
        """
        if what is None:
            return {symbol: i for i, symbol in enumerate(self.letters)}
        if isinstance(what, str):
            return self._place(what)
        return self.decode([what])

    def _words(self) -> bool:
        """Is this a word machine? It is when any symbol is more than one letter."""
        return any(len(split_letters(s)) > 1 for s in self.letters)

    # --- the text ---
    def read_text(self, name: str) -> str:
        """Read your own file, or one that comes with the library.

        Args:
            name: a path, or 'data.txt' (small) or 'big.txt'

        Returns:
            the whole text

        Example:
            ```python
            Machine().read_text("data.txt")[:14]    # → 'the little cat'
            ```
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
            ```python
            Machine(lookback=4).generate_questions("the cat")
            # → [('the ', 'c'), ('he c', 'a'), ('e ca', 't')]
            ```

            A longer lookback means longer clues and fewer questions:

            ```python
            Machine(lookback=6).generate_questions("the cat.")    # → [('the ca', 't'), ('he cat', '.')]
            ```

            Too little text:

            ```python
            Machine(lookback=4).generate_questions("the")    # → error: I need at least 5 letters...
            ```
        """
        check_text(text)
        if not self.brain.trained():
            if not self.letters:
                self._take_letters(text)
            elif not self._given_letters:       # keep what it has, and add what is new
                new = list(dict.fromkeys(ch for ch in self.split(text) if ch not in self.letters))
                if new:
                    self.brain.add_letters(new)
        return self._questions(text)

    def _questions(self, text: str) -> Questions:
        if not self._words():
            return generate_questions(text, self.lookback)
        words = text.split()
        if len(words) <= self.lookback:
            raise MachineError("I need at least %d words: %d for the clue, 1 for the answer."
                               % (self.lookback + 1, self.lookback))
        return [(" ".join(words[i:i + self.lookback]), words[i + self.lookback])
                for i in range(len(words) - self.lookback)]

    # --- guessing ---
    def check_clue(self, clue: str, guessing: bool = True) -> None:
        """Stop with a clear message if the machine cannot read this clue.

        Args:
            clue: some letters
            guessing: also warn that an untrained machine guesses at random

        Example:
            ```python
            machine = Machine(letters="abc")
            machine.check_clue("cab", guessing=False)
            machine.check_clue("cat", guessing=False)
            # → error: I have no card for 't'. Train on text that has it. I know these letters: 'abc'
            ```
        """
        if not isinstance(clue, str):
            raise MachineError("A clue is text, such as \"the \", not %r." % (clue,))
        if not clue:
            raise MachineError("Give me at least one letter.")
        if not self.letters:
            raise MachineError("I have not seen any text yet. Train me first, or give me letters=.")
        if not self.split(clue):            # only spaces, on a word machine
            raise MachineError("Give me at least one word.")
        for ch in self.split(clue):
            if guessing and self.shorter_clues:
                break                       # it cuts the clue shorter, past a letter it never saw
            if ch not in self.letters:
                raise self._no_card(ch)
        if guessing and not self.brain.trained() and not self._warned:
            if self.kind != "counting":
                print("(not trained yet, so these numbers are random)")
                Machine._warned = True

    def _no_card(self, letter: str) -> MachineError:
        """The mistake to raise for a letter that has no card."""
        return MachineError("I have no card for %r. Train on text that has it. I know these letters: %r" % (letter, self.join(self.letters)))

    def _place(self, letter: str) -> int:
        """The place of one letter's card. A clear message if it is not one letter, or has no card."""
        if not isinstance(letter, str) or len(self.split(letter)) != 1:
            raise MachineError("I need one letter, not %r." % (letter,))
        symbol = self.split(letter)[0]          # on a word machine, without the spaces around the word
        self.check_clue(symbol, guessing=False)
        return self.letters.index(symbol)

    def cards_only(self, what: str) -> None:
        """Stop with a clear message if this needs cards of the average or joined kind.

        Args:
            what: the name of the thing that was asked for

        Example:
            ```python
            Machine(Kinds.AVERAGE).cards_only("find_blame")
            Machine(Kinds.COUNTING).cards_only("find_blame")
            # → error: find_blame works on the average and joined machines, not on the counting machine.
            ```
        """
        if self.kind not in ("average", "joined"):
            raise MachineError("%s works on the average and joined machines, not on the %s machine." % (what, self.kind))

    def answer_card(self, letter: str) -> List[float]:
        """The card a letter uses when it could be the answer. With one card per letter, it is the same card.

        Args:
            letter: one letter

        Returns:
            the card, a list of numbers

        Example:
            ```python
            len(Machine.load(Models.SANKOFA_8).answer_card("c"))    # → 32
            ```
        """
        self.cards_only("answer_card")
        return self.brain.answers[self._place(letter)]

    def card_distance(self, first: str, second: str, card: str = "clue") -> float:
        """How far apart two letters' cards are. A small number means that the cards are alike.

        Take each number of the first card minus the same number of the second card, multiply each
        difference by itself, add them all up, and take the square root. (average and joined machines)

        Args:
            first: one letter
            second: another letter
            card: "clue" or "answer"

        Returns:
            the distance, 0 or more

        Example:
            ```python
            machine = Machine.load(Models.SANKOFA_8)
            round(machine.card_distance(" ", "\\n"), 2)            # → 1.99
            round(machine.card_distance("c", "m", "answer"), 2)    # → 3.35
            ```
        """
        cards = self._cards_of(card, "card_distance")
        a, b = cards[self._place(first)], cards[self._place(second)]
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

    def closest_cards(self, how_many: Optional[int] = None, card: str = "clue") -> List[Tuple[str, str, float]]:
        """Every pair of letters with the distance between their cards, the closest pair first.

        Args:
            how_many: how many pairs to give. Leave it out for all of them
            card: "clue" or "answer"

        Returns:
            a list of (letter, letter, distance)

        Example:
            ```python
            machine = Machine.load(Models.SANKOFA_8)
            first, second, distance = machine.closest_cards(1)[0]
            (first, second, round(distance, 2))    # → (' ', '\\n', 1.99)
            len(machine.closest_cards())           # → 276
            ```
        """
        cards = self._cards_of(card, "closest_cards")
        if how_many is not None:
            _whole("how_many", how_many, 0)
        pairs = sorted((math.sqrt(sum((x - y) ** 2 for x, y in zip(cards[i], cards[j]))), i, j)
                       for i in range(len(cards)) for j in range(i + 1, len(cards)))
        return [(self.letters[i], self.letters[j], distance) for distance, i, j in pairs[:how_many]]

    def _cards_of(self, card: str, what: str) -> List[List[float]]:
        """The clue cards or the answer cards, for card_distance and closest_cards."""
        self.cards_only(what)
        if card not in ("clue", "answer"):
            raise MachineError('card is "clue" or "answer", not %r.' % (card,))
        return self.brain.cards if card == "clue" else self.brain.answers

    def pick_up_cards(self, clue: str) -> List[List[float]]:
        """The first step of a guess: one card for each letter of the clue.

        Args:
            clue: the letters to go on from, such as 'the '

        Returns:
            a list of cards, each a list of numbers

        Example:
            ```python
            len(Machine.load(Models.SANKOFA_8).pick_up_cards("the "))    # → 4
            ```
        """
        if self.kind == "counting":
            raise MachineError("A counting machine has no cards.")
        self.check_clue(clue)
        cards = self.brain.cards if self.kind in ("average", "joined") else self.brain.cards.v
        fit = self.brain.fit(clue) if self.kind in ("average", "joined") else self.split(clue)[-self.lookback:]
        return [cards[self.letters.index(ch)] for ch in fit]

    def make_pool(self, cards: List[List[float]]) -> List[float]:
        """The second step: turn the clue's cards into one list of numbers. 'average' averages them, 'joined' puts them in a row.

        Args:
            cards: from pick_up_cards

        Returns:
            the pool

        Example:
            ```python
            machine = Machine.load(Models.SANKOFA_8)
            len(machine.make_pool(machine.pick_up_cards("the ")))    # → 32
            ```
        """
        if self.kind == "counting":
            raise MachineError("A counting machine has no cards, so no pool.")
        if isinstance(cards, str):
            raise MachineError("make_pool takes the cards, not the clue. First cards = machine.pick_up_cards(clue), then machine.make_pool(cards).")
        if not cards:
            raise MachineError("make_pool needs at least one card.")
        if self.kind == "joined" and len(cards) != self.lookback:
            raise MachineError("A joined machine needs %d cards, and it got %d." % (self.lookback, len(cards)))
        return self.brain.make_pool(cards)

    def score_all(self, pool: List[float]) -> List[float]:
        """The third step: give every letter a score against the pool.

        On a machine with layers the pool goes through them first, and with a bias each letter's bias is added.

        Args:
            pool: from make_pool

        Returns:
            one score for each letter

        Example:
            ```python
            machine = Machine.load(Models.SANKOFA_8)
            "%.3f" % max(machine.score_all(machine.make_pool(machine.pick_up_cards("the "))))    # → '7.447'
            ```
        """
        if self.kind == "counting":
            raise MachineError("A counting machine has no cards, so no scores.")
        if self.kind in ("average", "joined"):
            return self.brain.score_pool(pool)
        return [sum(map(operator.mul, card, pool)) for card in self.brain.answers.v]

    def turn_into_shares(self, scores: List[float]) -> List[float]:
        """The fourth step: scores become shares that add up to 1. (Its real name is softmax.)

        Args:
            scores: any list of numbers

        Returns:
            the shares

        Example:
            ```python
            Machine().turn_into_shares([0.0, 0.0])    # → [0.5, 0.5]
            ```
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
            ```python
            "%.3f" % Machine.load(Models.SANKOFA_8).shares("the ")["c"]    # → '0.293'
            ```

            The three letters it finds most likely:

            ```python
            shares = Machine.load(Models.SANKOFA_8).shares("the ")
            sorted(shares, key=shares.get, reverse=True)[:3]    # → ['c', 'd', 'm']
            round(sum(shares.values()), 6)    # → 1.0
            ```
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
            ```python
            Machine.load(Models.SANKOFA_8).guess("the ")    # → 'c'
            ```

            Only the last 4 letters count for this machine, so a longer clue gives the same answer:

            ```python
            machine = Machine.load(Models.SANKOFA_8)
            machine.guess("i can see the ") == machine.guess("the ")    # → True
            ```

            A letter it has no card for:

            ```python
            machine.guess("THE ")                   # → error: I have no card for 'T'. Train on text that has it...
            ```
        """
        self.check_clue(clue)
        return self.brain.guess(clue)

    def write(self, start: str, length: int = 50, temperature: Optional[float] = None, seed: int = 7,
              keep: bool = False) -> str:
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
            keep: machines that look back: keep the labels and contents of the letters already read, and
                read only the new letter (a KV cache). The text is the same, with less work. A text longer
                than lookback moves every letter to a new place, so from there all is read again.
                Afterwards machine.multiplications says how much work each letter took

        Returns:
            the start and what was written

        Example:
            ```python
            Machine(Kinds.COUNTING, letters="the ").write("t", 0)    # → 't'
            Machine.load(Models.SANKOFA_TRANSFORMER).write("the ", 16)    # → 'the old dog and the '
            ```

            The same seed, the same text:

            ```python
            machine = Machine.load(Models.SANKOFA_8)
            machine.write("the ", 30, temperature=0.5) == machine.write("the ", 30, temperature=0.5)    # → True
            len(machine.write("the ", 30, temperature=1.5, seed=2))    # → 34
            ```

            The seed picks the dice. The same seed repeats, another seed differs:

            ```python
            machine.write("the ", 40, temperature=1.5, seed=2) == machine.write("the ", 40, temperature=1.5, seed=2)
            # → True
            machine.write("the ", 40, temperature=1.5, seed=2) == machine.write("the ", 40, temperature=1.5, seed=3)
            # → False
            ```

            Without a temperature nothing is picked by chance, so the seed changes nothing:

            ```python
            machine.write("the ", 40, seed=2) == machine.write("the ", 40, seed=3)    # → True
            ```
        """
        _whole("length", length, 0)
        if temperature is not None and not (isinstance(temperature, (int, float)) and temperature >= 0):
            raise MachineError("temperature must be 0 or more, not %r." % (temperature,))
        if temperature is not None and temperature < 1e-6:
            temperature = None                  # so cold that it always takes the likeliest letter
        self.check_clue(start)
        scores = self.brain.scores
        looks = self.brain.TRAIN_WORD == "changes"
        if keep and not looks:
            raise MachineError("%s machine has nothing to keep." % _a(self.kind).capitalize())
        if looks:
            scores = self._scorer(keep)     # it also counts the multiplications
        r = random.Random(seed)             # writing has its own random numbers, so training is not disturbed
        symbols = list(self.split(start))     # kept one by one: two halves of a flag must not join up
        for _ in range(length):
            try:
                if not temperature:
                    symbols.append(self.letters[biggest(scores(symbols))] if looks else self.brain.guess(symbols))
                else:
                    scaled = [s / temperature for s in scores(symbols)]
                    top = max(scaled)
                    if not -700 < top < 700:        # too big to raise e to: moving them all alike keeps the shares
                        scaled = [s - top for s in scaled]
                    weights = turn_into_shares(scaled)
                    symbols.append(self.letters[r.choices(range(len(self.letters)), weights=weights)[0]])
            except MachineError:
                if self.kind != "counting":
                    raise
                break                       # a counting machine reached a clue it never saw
        return self.join(symbols)

    # --- checking ---
    def _check_questions(self, questions: Questions, none_is_fine: bool = False) -> list:
        wrong = MachineError("I need a list of (clue, answer) questions. Make one with generate_questions(text).")
        if isinstance(questions, str) or not hasattr(questions, "__iter__"):
            raise wrong
        questions = list(questions)
        if not (questions or none_is_fine) or not all(isinstance(q, (list, tuple)) and len(q) == 2 for q in questions):
            raise wrong
        for clue, answer in questions:
            if not isinstance(clue, str):
                raise MachineError("A clue is text, such as \"the \", not %r." % (clue,))
            if not isinstance(answer, str) or len(self.split(answer)) != 1:
                raise MachineError("The answer is one letter, not %r." % (answer,))
        return questions

    def how_wrong(self, clue: str, answer: str) -> float:
        """The loss for one question: small when the right letter got a big share.

        Args:
            clue: the letters to go on from, such as 'the '
            answer: the right next letter

        Returns:
            the loss

        Example:
            ```python
            "%.3f" % Machine.load(Models.SANKOFA_8).how_wrong("the ", "c")    # → '1.227'
            ```
        """
        if not isinstance(answer, str) or len(self.split(answer)) != 1:
            raise MachineError("The answer is one letter, not %r." % (answer,))
        self.check_clue(clue)
        if answer not in self.letters:
            raise self._no_card(answer)
        return how_wrong(self.brain.shares(clue), self.letters.index(answer))

    def average_loss(self, questions: Questions) -> float:
        """The loss averaged over many questions. Training makes it go down.

        A counting machine stops at a clue it never read, and a letter it never saw after a clue gives a
        very large loss (about 690). Use count_right to check one on new text.

        Args:
            questions: pairs of (clue, answer), from generate_questions

        Returns:
            the average loss

        Example:
            ```python
            machine = Machine.load(Models.SANKOFA_8)
            "%.3f" % machine.average_loss(machine.generate_questions(machine.read_text("data.txt")))    # → '0.313'
            ```
        """
        questions = self._check_questions(questions)
        return sum(self.how_wrong(c, a) for c, a in questions) / len(questions)

    def count_right(self, questions: Questions) -> int:
        """How many questions the guess gets right. Test on text kept away from training too.

        Right on text it trained on can be memory, not learning. Keep some text away and test on that.

        Args:
            questions: pairs of (clue, answer), from generate_questions

        Returns:
            a whole number

        Example:
            ```python
            machine = Machine.load(Models.SANKOFA_8)
            machine.count_right(machine.generate_questions(machine.read_text("data.txt")))    # → 358
            ```

            Train on the first part, test on the rest:

            ```python
            machine = Machine()
            text = machine.read_text("data.txt")
            machine.train(text[:300], show=False)
            new = machine.generate_questions(text[300:])
            0 <= machine.count_right(new) <= len(new)    # → True
            ```
        """
        questions = self._check_questions(questions, none_is_fine=True)
        memory, right = {}, 0               # the same clue is worked out once. This only saves time.
        for clue, answer in questions:
            if clue not in memory:
                self.check_clue(clue)
                try:
                    memory[clue] = self.brain.guess(clue)
                except MachineError:
                    if self.kind != "counting":
                        raise
                    memory[clue] = None
            right += memory[clue] == answer
        return right

    def percent_right(self, questions: Questions) -> float:
        """The mark out of 100: right guesses divided by the number of questions, times 100.

        Args:
            questions: pairs of (clue, answer), from generate_questions

        Returns:
            a number from 0 to 100

        Example:
            ```python
            machine = Machine.load(Models.SANKOFA_8)
            "%.1f" % machine.percent_right(machine.generate_questions(machine.read_text("data.txt")))    # → '88.4'
            ```
        """
        questions = self._check_questions(questions)
        return 100 * self.count_right(questions) / len(questions)

    def show_shares(self, clue: str, how_many: int = 4) -> None:
        """Print the likeliest next letters and their shares, the biggest first.

        Args:
            clue: the letters to go on from, such as 'the '
            how_many: how many letters to print

        Example:
            ```python
            Machine.load(Models.SANKOFA_8).show_shares("the ", 3)
            # → after 'the ': 'c' 29.3%, 'd' 23.8%, 'm' 16.8%
            ```
        """
        _whole("how_many", how_many, 1)
        shares = self.shares(clue)
        top = sorted(shares, key=lambda letter: -shares[letter])[:how_many]
        print("after %r:" % clue, ", ".join("%r %.1f%%" % (letter, 100 * shares[letter]) for letter in top))

    def show_cards(self) -> None:
        """Print the numbers on every card, one row for each letter. (average and joined machines)

        With two cards for every letter, a row holds the clue card and then the answer card. On a joined
        machine the answer card is longer, so it goes on the line under the clue card. Hidden layers and
        biases come after the cards, if the machine has them.

        Example:
            ```python
            Machine(Kinds.AVERAGE, letters="ab").show_cards()
            # →   'a'      0.279  -0.950
            # →   'b'     -0.450  -0.554
            ```
        """
        self.cards_only("show_cards")
        if not self.letters:
            raise MachineError("I have no cards yet. Train me first, or give me letters=.")
        _rows(self.letters, self.brain.cards, self.brain.answers)
        _extra_rows(self.letters, self.brain.layers, self.brain.bias)

    def explain(self, clue: str, all_letters: bool = False) -> None:
        """Print the steps of one guess: the cards, the pool, the scores and shares.

        It prints the four letters with the biggest shares, or every letter with all_letters=True.
        Nothing is changed. It is the quickest way to see why the machine guesses what it does.

        Args:
            clue: the letters to go on from, such as 'the '
            all_letters: print the score and share of every letter, in the order of machine.letters,
                each with 4 decimals. A counting machine always shows all it counted

        Example:
            ```python
            Machine.load(Models.SANKOFA_8).explain("the ")
            ```

            Every letter of a small machine:

            ```python
            Machine(Kinds.AVERAGE, letters="ab", lookback=1).explain("a", all_letters=True)
            # → clue: 'a'
            # →   card of 'a': [0.279, -0.950]
            # → pool (the average of the cards): [0.279, -0.950]
            # → every letter, its score and its share:
            # →   'a'    score     0.9802   share 0.6410
            # →   'b'    score     0.4004   share 0.3590
            # → guess: 'a'
            ```

            A counting machine shows its counts:

            ```python
            machine = Machine(Kinds.COUNTING)
            machine.train("the cat sat.")
            machine.explain("a")
            # → after 'a' I counted: 't' 2
            # → guess: 't'
            ```
        """
        self.check_clue(clue)
        self.brain.explain(clue)
        bias = self.brain.bias if self.bias else None         # the scores have it in them already
        note = lambda i: "" if bias is None else "   bias %7.3f" % (round(bias[i], 3) + 0.0)
        if self.kind != "counting" and all_letters:
            print("every letter, its score and its share:")
            for i, (letter, score, share) in enumerate(zip(self.letters, self.brain.scores(clue), self.brain.shares(clue))):
                print("  %-6r score %10.4f   share %.4f" % (letter, round(score, 4) + 0.0, share) + note(i))
        elif self.kind != "counting":
            shares = self.brain.shares(clue)
            scores = self.brain.scores(clue)
            print("the biggest scores, and their shares:")
            for i in sorted(range(len(shares)), key=lambda i: -shares[i])[:4]:
                print("  %-6r score %7.3f   share %5.1f%%" % (self.letters[i], scores[i], 100 * shares[i]) + note(i))
        print("guess:", repr(self.brain.guess(clue)))

    # --- learning ---
    def find_blame(self, clue: str, answer: str) -> "Blame":
        """Which numbers are to blame for a wrong guess? (every machine with cards)

        The blame says which way each number should move, and how much: a positive blame means make the
        number smaller. change_cards then moves them. A counting machine has no cards, so no blame.
        On the machines that look back, blame.grid("ask") gives the blame of a whole grid.

        Args:
            clue: the letters to go on from, such as 'the '
            answer: the right next letter

        Returns:
            a Blame: the blame of every number on every card

        Example:
            ```python
            machine = Machine.load(Models.SANKOFA_8)
            len(machine.find_blame("the ", "c").of("t"))    # → 8
            ```

            One question, one step, and the loss before and after:

            ```python
            machine = Machine.load("sankofa-8-untrained")
            before = machine.how_wrong("the ", "c")
            blame = machine.find_blame("the ", "c")
            machine.change_cards(blame)
            machine.how_wrong("the ", "c") < before    # → True
            ```
        """
        if self.brain.TRAIN_WORD == "changes":
            return self._blame_look([(clue, answer)])
        self.cards_only("find_blame")
        self._check_questions([(clue, answer)])
        self.check_clue(clue, guessing=False)
        self.check_clue(answer, guessing=False)
        return self._blame([(clue, answer)])

    def add_up_blame(self, questions: Questions) -> "Blame":
        """The blame of many questions, added up. (every machine with cards)

        Args:
            questions: pairs of (clue, answer), from generate_questions

        Returns:
            a Blame

        Example:
            ```python
            Machine.load(Models.SANKOFA_8).add_up_blame([("the ", "c"), ("he d", "t")]).count    # → 2
            ```
        """
        if self.brain.TRAIN_WORD == "changes":
            return self._blame_look(questions)
        self.cards_only("add_up_blame")
        questions = self._check_questions(questions)
        return self._blame(questions)

    def _blame(self, questions: Questions) -> "Blame":
        layer_piles, bias_pile = self.brain.empty_piles()
        clue_pile, answer_pile, _, _ = self.brain.find_blame(self.brain.groups(questions), layer_piles, bias_pile)
        return Blame(self.letters, clue_pile, answer_pile, len(questions), layer_piles, bias_pile)

    def change_cards(self, blame: "Blame") -> None:
        """Move every number one step against its average blame, so the loss goes down.

        Args:
            blame: from find_blame or add_up_blame

        Example:
            ```python
            machine = Machine.load("sankofa-8-untrained")
            before = machine.how_wrong("the ", "c")
            machine.change_cards(machine.find_blame("the ", "c"))
            machine.how_wrong("the ", "c") < before    # → True
            ```
        """
        if self.brain.TRAIN_WORD == "changes":
            return self._change_look(blame)
        self.cards_only("change_cards")
        if not isinstance(blame, Blame):
            raise MachineError("This blame is from another machine. Get it with find_blame or add_up_blame.")
        self.brain.change(blame.cards, blame.answers, blame.count, blame.layers, blame.bias)
        self.brain.rounds_done += 1

    def try_change(self, questions: Questions, letter: Union[str, int], number: int, change: float, card: str = "clue",
                   grid: Optional[str] = None, block: int = 1) -> float:
        """Add a little to one number on one card, see how far the average loss moves, and put the number back.

        This checks a blame by measuring: the answer should be close to blame x change. The machine is
        the same afterwards as it was before. (every machine with cards)

        Args:
            questions: pairs of (clue, answer), from generate_questions
            letter: whose card
            number: which number on the card, counting from 1 (1 is the first, as in card[0])
            change: how much to add, such as 0.01
            card: "clue" or "answer". With one card per letter they are the same card. "bias" is the
            letter's one extra number, on a machine with bias=True
            grid: machines that look back: "ask", "label" or "content", to change a number of that grid.
                Then letter is the row of the grid, counting from 1, and number is the column
            block: which block's grid, from 1

        Returns:
            the average loss with the change, minus the average loss without it

        Example:
            ```python
            machine = Machine.load("worksheet-one-card")
            two = [("the ", "c"), ("he d", "t")]
            "%.5f" % machine.try_change(two, "t", 1, 0.01)        # → '-0.00076'
            "%.5f" % (0.01 * machine.add_up_blame(two).of("t")[0])    # → '-0.00076'
            ```
        """
        looks = self.brain.TRAIN_WORD == "changes"
        if not looks:
            self.cards_only("try_change")
            if grid is not None:
                raise MachineError("%s machine has no grids." % _a(self.kind).capitalize())
        questions = self._check_questions(questions)
        place = self._place(letter) if grid is None else None
        if card not in ("clue", "answer") and not (card == "bias" and self.bias):
            raise MachineError("This machine has no bias. Make it with bias=True." if card == "bias"
                               else 'card is "clue" or "answer", not %r.' % (card,))
        if not isinstance(change, (int, float)) or isinstance(change, bool) or not math.isfinite(change):
            raise MachineError("change must be a number, not %r." % (change,))
        if grid is not None:
            numbers = self._grid_row(grid, block, letter)
        elif card == "bias":
            _whole("number", number, 1)
            if number > 1:
                raise MachineError("A letter has one bias, so number is 1.")
            numbers, number = self.brain.bias, place + 1        # the biases are one list, a number for each letter
        else:
            cards = self.brain.cards if card == "clue" else self.brain.answers
            numbers = (cards.v if looks else cards)[place]
        _whole("number", number, 1)
        if number > len(numbers):
            raise MachineError("This %s has %d numbers, so number goes from 1 to %d."
                               % ("card" if grid is None else "row", len(numbers), len(numbers)))
        before, old = self.average_loss(questions), numbers[number - 1]
        try:
            numbers[number - 1] = old + change
            return self.average_loss(questions) - before
        except OverflowError:
            raise MachineError("The change is too large for this machine. Try a smaller one, such as 0.01.") from None
        finally:
            numbers[number - 1] = old

    def _rounds_to(self, rounds: Optional[int], until: Optional[int]) -> Optional[int]:
        """How many rounds to do, when the caller may have said until= in place of rounds=."""
        if until is None:
            return rounds
        _whole("until", until, 0)
        if rounds is not None:
            raise MachineError("Give rounds= or until=, not both.")
        done = self.brain.rounds_done
        if until < done:
            raise MachineError("This machine has done %d rounds already, more than until=%d. Use rounds= to train it more." % (done, until))
        return until - done

    def _take_letters(self, text: str) -> None:
        """A machine that has not learned yet takes its letters from the text, unless you gave it letters.

        Args:
            text: the text to read

        Example:
            ```python
            machine = Machine()
            machine._take_letters("banana")
            machine.letters                         # → ['b', 'a', 'n']
            ```
        """
        if self._given_letters:
            return
        wanted = list(dict.fromkeys(self.split(text)))       # each symbol once, in the order it first appears
        wanted += [ch for ch in self.letters if ch not in wanted]     # never forget a letter it has
        if wanted != self.letters:
            self.letters, self.random = wanted, random.Random(self.seed)
            self.brain = self._Brain(self)                      # new random cards, one for each letter

    def add_letters(self, text: str) -> None:
        """Give any letter in the text that has no card yet a new one. train() does this for you.

        Args:
            text: the text to read

        Example:
            ```python
            machine = Machine(Kinds.AVERAGE)
            machine.train("the cat", rounds=1, show=False)
            machine.add_letters("a zoo")
            "".join(machine.letters)                # → 'the cazo'
            ```
        """
        if not self.brain.trained():
            self._take_letters(text)
        new = list(dict.fromkeys(ch for ch in self.split(text) if ch not in self.letters))
        if new:
            self.brain.add_letters(new)
            if self.kind != "counting":
                print("(new letters, new random cards: %r)" % self.join(new))

    def train(self, text: str, rounds: Optional[int] = None, changes: Optional[int] = None, show: bool = True,
              until: Optional[int] = None) -> Optional[float]:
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
            until: average and joined, in place of rounds: train until this many rounds are done in total.
                Every round the machine ever did counts, from change_cards too, and a loaded machine
                starts from its saved count (Models.SANKOFA_8 has done 400)

        Returns:
            attention and transformer give back the loss of the last 100 changes; the others give nothing

        Example:
            ```python
            machine = Machine(Kinds.JOINED)
            text = machine.read_text("data.txt")
            machine.train(text, rounds=100)
            machine.guess("the ")             # → 'c'
            ```

            Stop along the way, to see how it is doing after 1, 10 and 100 rounds in total:

            ```python
            machine = Machine(Kinds.JOINED)
            for rounds in (1, 10, 100):
                machine.train(text, until=rounds, show=False)
            machine.train(text, until=50)     # → error: This machine has done 100 rounds already...
            ```

            A transformer counts changes instead of rounds (use 500 or so; 2 here, to be quick):

            ```python
            machine = Machine(Kinds.TRANSFORMER)
            loss = machine.train("the cat sat on the mat. " * 4, changes=2)
            ```
        """
        check_text(text)
        word = self.brain.TRAIN_WORD
        if rounds is not None and word != "rounds":
            raise MachineError("%s machine has no rounds. %s" % (_a(self.kind).capitalize(),
                               "Use changes=: each change reads 32 pieces of the text." if word else "It counts the text once."))
        if changes is not None and word != "changes":
            raise MachineError("%s machine does not take changes=. %s" % (_a(self.kind).capitalize(),
                               "Use rounds=: each round reads every question." if word else "It counts the text once."))
        if until is not None:
            if word != "rounds":
                raise MachineError("%s machine has no rounds, so no until=." % _a(self.kind).capitalize())
            rounds = self._rounds_to(rounds, until)
        if rounds is not None:
            _whole("rounds", rounds, 0)
        if changes is not None:
            _whole("changes", changes, 1)
        if len(self.split(text)) <= self.lookback:       # check before anything is touched
            self._questions(text)
        before = self._remember() if word else None
        self.add_letters(text)
        questions = self.generate_questions(text)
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
                loss = None
            else:
                loss = self.brain.train(text, 500 if changes is None else changes, say)
            self._check_numbers(questions)
        except (OverflowError, ValueError, MachineError):
            self._go_back(before)
            raise MachineError("The numbers grew too large, so nothing was changed. Try a smaller step.") from None
        return loss

    def train_on(self, questions: Questions, rounds: Optional[int] = None, until: Optional[int] = None,
                 changes: Optional[int] = None, guess_from: Optional[int] = None, restart: bool = False,
                 show: bool = False) -> Optional[float]:
        """Learn from questions that you picked yourself, as on the worksheets.

        train cuts a text into questions for you. train_on takes the questions you give it, so you can
        follow one or two of them by hand.

        Args:
            questions: pairs of (clue, answer), from generate_questions
            rounds: average and joined: how many changes (1)
            until: average and joined, in place of rounds: train until this many rounds are done in
                total. A loaded machine starts from its saved count
            changes: machines that look back: how many changes, each from 32 of your questions picked by
                chance, as train does. With rounds= instead, every change reads every question and takes a
                plain step: new = old - step x average blame
            guess_from: machines that look back: give texts in place of questions, and every place from
                this one on (1 is the first) guesses what comes next
            restart: machines that look back: forget what Adam remembered and start the dice again
            show: machines that look back: print the loss as it goes

        Returns:
            with changes=, the loss of the last 100 changes; otherwise nothing

        A counting machine counts the answer after each clue, once. It has no rounds.

        Example:
            ```python
            machine = Machine.load("worksheet-one-card")
            machine.train_on([("the ", "c"), ("he d", "t")], rounds=2)
            ```

            Watch the loss of two questions go down:

            ```python
            machine = Machine.load("worksheet-two-cards")
            two = [("the ", "c"), ("he d", "t")]
            start = machine.average_loss(two)
            machine.train_on(two, rounds=2)
            "%.3f then %.3f" % (start, machine.average_loss(two))    # → '1.741 then 1.351'
            ```

            The same, saying how many rounds are to be done in total:

            ```python
            machine = Machine.load("worksheet-two-cards")
            machine.train_on(two, until=1)
            machine.train_on(two, until=2)
            "%.3f" % machine.average_loss(two)    # → '1.351'
            ```

            A counting machine counts questions you chose:

            ```python
            table = Machine(Kinds.COUNTING, lookback=4)
            table.train_on([("the ", "c"), ("the ", "c"), ("the ", "d")])
            table.explain("the ")
            # → after 'the ' I counted: 'c' 2, 'd' 1
            # → guess: 'c'
            ```
        """
        if self.brain.TRAIN_WORD == "changes":
            return self._train_on_look(questions, rounds, until, changes, guess_from, restart, show)
        if changes is not None or guess_from is not None or restart:
            raise MachineError("%s machine has no changes, guess_from or restart." % _a(self.kind).capitalize())
        questions = self._check_questions(questions)
        if self.kind == "counting":
            if until is not None or rounds not in (None, 1):
                raise MachineError("A counting machine counts each question once. It has no rounds.")
        else:
            rounds = self._rounds_to(rounds, until)
            rounds = 1 if rounds is None else rounds
            _whole("rounds", rounds, 0)
        before = self._remember()
        try:
            self.add_letters([ch for clue, answer in questions for part in (clue, answer) for ch in self.split(part)])
            for clue, answer in questions:
                self.check_clue(clue, guessing=False)
                self.check_clue(answer, guessing=False)
        except Exception:
            self._go_back(before)
            raise
        if self.kind == "counting":
            self.brain.train(questions)
            return
        try:
            self.brain.train(questions, rounds, lambda *_: None)
            self._check_numbers(questions)
        except (OverflowError, ValueError):
            self._go_back(before)
            raise MachineError("The numbers grew too large, so nothing was changed. Try a smaller step.") from None

    def _remember(self):
        """Everything training can change, so that a failed one can be undone."""
        return self.brain, list(self.letters), copy.deepcopy(self.brain.state())

    def _go_back(self, before) -> None:
        brain, letters, state = before
        self.brain, self.letters = brain, letters
        brain.restore(state)

    def _check_numbers(self, questions: Questions) -> None:
        state = self.brain.state()
        tables = state.get("tables") or [t for t in (state.get("clue"), state.get("answer")) if t]
        tables = tables + state.get("layers", []) + ([[state["bias"]]] if "bias" in state else [])
        if not all(math.isfinite(x) for table in tables for row in table for x in row):
            raise OverflowError
        if self.kind in ("average", "joined"):   # finite, but a score too big to raise e to would break guess
            for key, _ in self.brain.groups(questions):
                pool = self.brain.make_pool([self.brain.cards[i] for i in key])
                if any(abs(score) > 700 for score in self.brain.score_pool(pool)):
                    raise OverflowError

    # --- saving ---
    @staticmethod
    def ready_made() -> List[str]:
        """The names of the machines that come with the library.

        Returns:
            a list of names for Machine.load

        Example:
            ```python
            "sankofa-8" in Machine.ready_made()    # → True
            ```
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
            ```python
            machine = Machine()
            machine.train("the cat sat. the dog ran.", rounds=5, show=False)
            machine.save("mine")
            ```
        """
        if str(name) in KINDS:
            raise MachineError('"%s" is the name of a kind of machine. Save it under another name, such as "my-%s".' % (name, name))
        name = os.fspath(name)
        if name in files.ready_made():
            raise MachineError('"%s" is a ready-made machine. Save yours under another name, such as "my-%s".' % (name, name))
        if not self.letters:
            raise MachineError("I have no cards to save yet. Train me on some text first.")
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
            ```python
            machine = Machine()
            machine.load(Models.SANKOFA_8)
            # → <joined machine: lookback=4, numbers_per_card=8, cards_per_letter=2, step=1.5 | 960 numbers | trained>
            machine.guess("the ")             # → 'c'
            ```

            In one line:

            ```python
            Machine.load(Models.SANKOFA_8)
            # → <joined machine: lookback=4, numbers_per_card=8, cards_per_letter=2, step=1.5 | 960 numbers | trained>
            ```

            Start from a ready-made machine and train it on your own words:

            ```python
            machine = Machine.load(Models.SANKOFA_8)
            machine.train("a zebra sat. " * 3, rounds=5, show=False)
            ```

            A name that does not exist lists the ones that do:

            ```python
            Machine.load("nope")              # → error: There is no saved machine "nope". Ready-made ones: ...
            ```

            If you chose a kind or a setting that the saved machine does not have, it says so:

            ```python
            Machine(Kinds.TRANSFORMER).load(Models.SANKOFA_8)
            # → error: You made a machine with kind transformer, but "sankofa-8" has kind joined...
            ```
        """

    @classmethod
    def _load(cls, into: Optional["Machine"], name: Optional[str]) -> "Machine":
        if name is None:
            raise MachineError("Load which one? For example load(Models.SANKOFA_8). Ready-made ones: %s"
                               % ", ".join(files.ready_made()))
        if not isinstance(name, (str, os.PathLike)):
            raise MachineError("load needs the name of a saved machine, for example load(Models.SANKOFA_8).")
        kind_given, name = isinstance(name, Kinds), str(os.fspath(name)) if not isinstance(name, Kinds) else str(name)
        if kind_given or name in KINDS:
            raise MachineError('"%s" is a kind of machine, not a saved one. Make it with Machine("%s") and train it, '
                               'or load a model from Models.' % (name, name))
        data = files.read_machine(name)
        kind = files.kind_of(data)
        settings = {"lookback": data["context"], "letters": data["alphabet"]}
        if kind in ("average", "joined"):
            settings.update(numbers_per_card=len(data["clue"][0]), step=data.get("step"),
                            cards_per_letter=1 if data["answer"] is None else 2,
                            layers=len(data.get("layers", [])), bias="bias" in data)
            if "seed" in data:
                settings.update(seed=data["seed"])
        elif kind == "counting":
            if data.get("shorter_clues"):
                settings.update(shorter_clues=True)
            if "seed" in data:
                settings.update(seed=data["seed"])
        else:
            settings.update(numbers_per_card=data["size"], heads=data["heads"], blocks=data["blocks"],
                            step=data["step"], seed=data["seed"], **data.get("switches", {}))
            if "uses" in data:
                settings.update(uses=data["uses"])
        Machine._reading_file = True
        try:
            loaded = cls(kind, **settings)
        finally:
            Machine._reading_file = False
        alphabet = data["alphabet"]             # exactly as saved, even a letter written twice: each has a card
        exact = list(split_letters(alphabet) if isinstance(alphabet, str) else alphabet)
        if exact != loaded.letters:
            loaded.letters = exact
            loaded.brain = loaded._Brain(loaded)
        loaded.brain.restore(data)
        loaded._chose_letters = False
        loaded._chosen = {}                          # nobody chose these: they came from the file
        if into is None:
            return loaded
        for what, mine in into._chosen.items():
            if what == "seed" and "seed" not in data:
                continue                             # an older file does not say
            theirs = getattr(loaded, what)
            if mine != theirs:
                raise MachineError('You made a machine with %s %s, but "%s" has %s %s. Make it with Machine() '
                                   'and load again.' % (what, mine, name, what, theirs))     # nothing has changed yet
        if into._chose_letters and into.letters and into.letters != loaded.letters and not into.brain.trained():
            raise MachineError('You chose your own letters, and "%s" has others. Make it with Machine() and load again.' % name)
        chosen = into._chosen
        into.__dict__.update(loaded.__dict__)        # this machine now holds everything that was saved
        into._chosen, into.brain.m = chosen, into
        return into

class Blame:
    """The blame of every number on every card, as find_blame gives it.

    Example:
        ```python
        machine = Machine(Kinds.AVERAGE, letters=COURSE_LETTERS)
        blame = machine.find_blame("the ", "c")
        [round(x, 3) for x in blame.of("t")]    # → [0.076, 0.123]
        ```
    """
    def __init__(self, letters: List[str], cards: Grid, answers: Grid, count: int,
                 layers: Optional[List[Grid]] = None, bias: Optional[List[float]] = None) -> None:
        """Keep the blame of the clue cards and the answer cards, and how many questions it came from.

        Args:
            letters: the machine's letters
            cards: blame for the clue cards
            answers: blame for the answer cards
            count: how many questions
            layers: blame for the hidden layers, added up like the others
            bias: blame for the bias of each letter

        Example:
            ```python
            from machine.machine import Blame
            blame = Blame(["a", "b"], [[2.0, -4.0], [0.0, 1.0]], [[0.0, 0.0], [0.0, 0.0]], 2)
            blame.of("a")                     # → [1.0, -2.0]
            ```
        """
        self.letters, self.cards, self.answers, self.count = letters, cards, answers, count
        self.layers, self.bias = layers or [], bias

    def __repr__(self) -> str:
        return "<blame for %d letters, from %d questions. Ask .of(letter)>" % (len(self.letters), self.count)

    def of(self, letter: str) -> List[float]:
        """The average blame of the numbers on one letter's clue card.

        Args:
            letter: one letter

        Returns:
            a list of numbers

        Example:
            ```python
            machine = Machine(letters=COURSE_LETTERS)
            machine._warned = True
            "%.3f" % machine.find_blame("the ", "c").of("t")[0]    # → '0.076'
            ```
        """
        return self._average(self.cards, letter)

    def of_answer(self, letter: str) -> List[float]:
        """The average blame of the numbers on one letter's answer card. With one card per letter, it equals of(letter).

        Args:
            letter: one letter

        Returns:
            one blame for each number on the card

        Example:
            ```python
            machine = Machine(Kinds.AVERAGE, cards_per_letter=2, letters=COURSE_LETTERS)
            [round(x, 3) for x in machine.find_blame("the ", "c").of_answer("c")]    # → [-0.264, 0.481]
            ```
        """
        return self._average(self.answers, letter)

    def of_bias(self, letter: str) -> float:
        """The average blame of one letter's bias, on a machine with bias=True.

        It is the letter's share, minus 1 for the right answer.

        Args:
            letter: one letter

        Returns:
            one number

        Example:
            ```python
            machine = Machine(Kinds.JOINED, bias=True, letters=COURSE_LETTERS)
            blame, share = machine.find_blame("the ", "c"), machine.shares("the ")["c"]
            round(blame.of_bias("c"), 6) == round(share - 1, 6)    # → True
            ```
        """
        if self.bias is None:
            raise MachineError("This machine has no bias, so there is no blame for it. Make it with bias=True.")
        return self._average([[g] for g in self.bias], letter)[0]

    def of_layer(self, layer: int = 1) -> Grid:
        """The average blame of the numbers in one hidden layer, on a machine with layers.

        Args:
            layer: which layer, counting from 1 (1 is the one next to the pool)

        Returns:
            a row of blame for each card of the layer

        Example:
            ```python
            machine = Machine(Kinds.JOINED, layers=1, letters=COURSE_LETTERS)
            rows = machine.find_blame("the ", "c").of_layer(1)
            len(rows), len(rows[0])           # → (32, 32)
            ```
        """
        _whole("layer", layer, 1)
        if layer > len(self.layers):
            raise MachineError("There is no layer %d. This machine has %d." % (layer, len(self.layers)))
        return [[g / self.count for g in card] for card in self.layers[layer - 1]]

    def show(self) -> None:
        """Print the average blame of every number, one row for each letter, as show_cards prints the cards.

        With two cards for every letter, a row holds the blame of the clue card and then of the answer card.
        The blame of hidden layers and biases comes after that, if the machine has them.

        Example:
            ```python
            Machine(Kinds.AVERAGE, letters="ab", lookback=1).find_blame("a", "b").show()
            # →   'a'      0.646  -0.863
            # →   'b'     -0.179   0.609
            ```
        """
        cards = [self.of(letter) for letter in self.letters]
        answers = cards if self.answers is self.cards else [self.of_answer(letter) for letter in self.letters]
        _rows(self.letters, cards, answers)
        _extra_rows(self.letters, [[[g / self.count for g in card] for card in layer] for layer in self.layers],
                    None if self.bias is None else [g / self.count for g in self.bias])

    def _average(self, pile: Grid, letter: str) -> List[float]:
        """One letter's row of a pile, divided by the number of questions."""
        if letter not in self.letters:
            raise MachineError("There is no blame for %r: the machine has no card for it. It has these letters: %r" % (letter, (" " if any(len(split_letters(s)) > 1 for s in self.letters) else "").join(self.letters)))
        return [g / self.count for g in pile[self.letters.index(letter)]]
