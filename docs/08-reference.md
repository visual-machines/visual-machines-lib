# Every call

The calls below are on a machine you made or loaded (`read_text` and `generate_questions` are also usable on their own). In your editor, hover over a name to read the same text with examples.

## `read_text`

```
read_text(name: str) -> str
```

    Read your own file, or one that comes with the library.

    Args:
        name: a path, or 'data.txt' (small) or 'big.txt'

    Returns:
        the whole text

## `generate_questions`

```
generate_questions(text: str) -> List[Tuple[str, str]]
```

    Cut text into practice questions, using this machine's lookback. The next letter is the answer; then slide along by one.

    This is what train does for you before it learns. A text of 100 letters with lookback 4 gives 96
    questions. A new machine also takes its letters from the text here.

    Args:
        text: any string, at least lookback + 1 letters

    Returns:
        a list of (clue, answer) pairs

## `answer_card`

```
answer_card(letter: str) -> List[float]
```

    The card a letter uses when it could be the answer. With one card per letter, it is the same card.

    Args:
        letter: one letter

    Returns:
        the card, a list of numbers

## `pick_up_cards`

```
pick_up_cards(clue: str) -> List[List[float]]
```

    The first step of a guess: one card for each letter of the clue.

    Args:
        clue: the letters to go on from, such as 'the '

    Returns:
        a list of cards, each a list of numbers

## `show_cards`

```
show_cards() -> None
```

    Print the numbers on every card, one row for each letter. (average and joined machines)

    With two cards for every letter, a row holds the clue card and then the answer card. On a joined
    machine the answer card is longer, so it goes on the line under the clue card. Hidden layers and
    biases come after the cards, if the machine has them.

## `make_pool`

```
make_pool(clue: str) -> List[float]
```

    The second step: turn the clue's cards into one list of numbers. 'average' averages them, 'joined' puts them in a row.

    Args:
        clue: the letters to go on from, such as 'the '

    Returns:
        the pool

## `score_all`

```
score_all(pool: List[float]) -> List[float]
```

    The third step: give every letter a score against the pool.

    On a machine with layers the pool goes through them first, and with a bias each letter's bias is added.

    Args:
        pool: from make_pool

    Returns:
        one score for each letter

## `turn_into_shares`

```
turn_into_shares(scores: List[float]) -> List[float]
```

    The fourth step: scores become shares that add up to 1. (Its real name is softmax.)

    Args:
        scores: any list of numbers

    Returns:
        the shares

## `shares`

```
shares(clue: str) -> Dict[str, float]
```

    How sure the machine is about every letter.

    Use this to see how sure the machine is, not only what it would pick.

    Args:
        clue: the letters to go on from, such as 'the '

    Returns:
        a share for each letter; together they make 1

## `show_shares`

```
show_shares(clue: str, how_many: int = 4) -> None
```

    Print the likeliest next letters and their shares, the biggest first.

    Args:
        clue: the letters to go on from, such as 'the '
        how_many: how many letters to print

## `guess`

```
guess(clue: str) -> str
```

    Guess the next letter: the one with the biggest share.

    Only the last few letters of the clue are read: as many as lookback. A guess never changes the
    machine. The same clue always gets the same guess. An untrained machine still answers, at random.

    Args:
        clue: the letters to go on from, such as 'the '

    Returns:
        one letter

## `write`

```
write(start: str, length: int = 50, temperature: Optional[float] = None, seed: int = 7) -> str
```

    Write on: guess a letter, add it, guess again.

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

## `how_wrong`

```
how_wrong(clue: str, answer: str) -> float
```

    The loss for one question: small when the right letter got a big share.

    Args:
        clue: the letters to go on from, such as 'the '
        answer: the right next letter

    Returns:
        the loss

## `average_loss`

```
average_loss(questions: List[Tuple[str, str]]) -> float
```

    The loss averaged over many questions. Training makes it go down.

    A counting machine stops at a clue it never read, and a letter it never saw after a clue gives a
    very large loss (about 100). Use count_right to check one on new text.

    A counting machine stops at a clue it never read, and a letter it never saw after a clue gives a
    very large loss (about 100). Use count_right to check one on new text.

    Args:
        questions: pairs of (clue, answer), from generate_questions

    Returns:
        the average loss

## `count_right`

```
count_right(questions: List[Tuple[str, str]]) -> int
```

    How many questions the guess gets right. Test on text kept away from training too.

    Right on text it trained on can be memory, not learning. Keep some text away and test on that.

    Args:
        questions: pairs of (clue, answer), from generate_questions

    Returns:
        a whole number

## `percent_right`

```
percent_right(questions: List[Tuple[str, str]]) -> float
```

    The mark out of 100: right guesses divided by the number of questions, times 100.

    Args:
        questions: pairs of (clue, answer), from generate_questions

    Returns:
        a number from 0 to 100

## `explain`

```
explain(clue: str, all_letters: bool = False) -> None
```

    Print the steps of one guess: the cards, the pool, the scores and shares.

    It prints the four letters with the biggest shares, or every letter with all_letters=True.
    Nothing is changed. It is the quickest way to see why the machine guesses what it does.

    Args:
        clue: the letters to go on from, such as 'the '
        all_letters: print the score and share of every letter, in the order of machine.letters,
            each with 4 decimals. A counting machine always shows all it counted

## `find_blame`

```
find_blame(clue: str, answer: str) -> Blame
```

    Which numbers are to blame for a wrong guess? (average and joined machines)

    The blame says which way each number should move, and how much: a positive blame means make the
    number smaller. change_cards then moves them. A counting machine has no cards, so no blame.

    Args:
        clue: the letters to go on from, such as 'the '
        answer: the right next letter

    Returns:
        a Blame: the blame of every number on every card

## `Blame.of_answer`

```
of_answer(letter: str) -> List[float]
```

    The average blame of the numbers on one letter's answer card. With one card per letter, it equals of(letter).
    A Blame is what `find_blame` and `add_up_blame` give back.

    Args:
        letter: one letter

    Returns:
        one blame for each number on the card

## `Blame.of_bias`

```
of_bias(letter: str) -> float
```

    The average blame of one letter's bias, on a machine with bias=True.

    It is the letter's share, minus 1 for the right answer.
    A Blame is what `find_blame` and `add_up_blame` give back.

    Args:
        letter: one letter

    Returns:
        one number

## `Blame.of_layer`

```
of_layer(layer: int = 1) -> List[List[float]]
```

    The average blame of the numbers in one hidden layer, on a machine with layers.
    A Blame is what `find_blame` and `add_up_blame` give back.

    Args:
        layer: which layer, counting from 1 (1 is the one next to the pool)

    Returns:
        a row of blame for each card of the layer

## `Blame.show`

```
show() -> None
```

    Print the average blame of every number, one row for each letter, as show_cards prints the cards.
    A Blame is what `find_blame` and `add_up_blame` give back.

    With two cards for every letter, a row holds the blame of the clue card and then of the answer card.
    The blame of hidden layers and biases comes after that, if the machine has them.

## `add_up_blame`

```
add_up_blame(questions: List[Tuple[str, str]]) -> Blame
```

    The blame of many questions, added up. (average and joined machines)

    Args:
        questions: pairs of (clue, answer), from generate_questions

    Returns:
        a Blame

## `change_cards`

```
change_cards(blame: Blame) -> None
```

    Move every number one step against its average blame, so the loss goes down.

    Args:
        blame: from find_blame or add_up_blame

## `try_change`

```
try_change(questions: List[Tuple[str, str]], letter: str, number: int, change: float, card: str = clue) -> float
```

    Add a little to one number on one card, see how far the average loss moves, and put the number back.

    This checks a blame by measuring: the answer should be close to blame x change. The machine is
    the same afterwards as it was before. (average and joined machines)

    Args:
        questions: pairs of (clue, answer), from generate_questions
        letter: whose card
        number: which number on the card, counting from 1 (1 is the first, as in card[0])
        change: how much to add, such as 0.01
        card: "clue" or "answer". With one card per letter they are the same card. "bias" is the
            letter's one extra number, on a machine with bias=True

    Returns:
        the average loss with the change, minus the average loss without it

## `train`

```
train(text: str, rounds: Optional[int] = None, changes: Optional[int] = None, show: bool = True, until: Optional[int] = None) -> Optional[float]
```

    Learn from text: find the blame and change the numbers, many times. A counting machine just counts.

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

## `train_on`

```
train_on(questions: List[Tuple[str, str]], rounds: Optional[int] = None, until: Optional[int] = None) -> None
```

    Learn from questions that you picked yourself, as on the worksheets.

    train cuts a text into questions for you. train_on takes the questions you give it, so you can
    follow one or two of them by hand.

    Args:
        questions: pairs of (clue, answer), from generate_questions
        rounds: average and joined: how many changes (1)
        until: average and joined, in place of rounds: train until this many rounds are done in
            total. A loaded machine starts from its saved count

    A counting machine counts the answer after each clue, once. It has no rounds.

## `ready_made`

```
ready_made() -> List[str]
```

    The names of the machines that come with the library.

    Returns:
        a list of names for Machine.load

## `save`

```
save(name: str, memory: bool = True, about: str = ) -> pathlib.Path
```

    Save this machine, to load it later. Python and TypeScript read the same files.

    Args:
        name: a short name (goes into the saved/ folder) or a path ending in .json
        memory: attention kinds: also keep what is needed to carry on training exactly
        about: a note kept in the file

    Returns:
        where it was saved

## `load`

```
load(name: Optional[str] = None) -> Machine
```

    Load a saved or ready-made machine. No training is needed to use it.

    machine.load(name) fills the machine you already made. Machine.load(name), or just load(name),
    makes a new one. Both give the machine back.

    The file remembers the kind, the settings, the letters and the numbers. You can guess and write at
    once, and train to carry on.

    Args:
        name: a model from Models, a name you saved, or a path

    Returns:
        the Machine
