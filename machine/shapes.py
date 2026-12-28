"""The names of the shapes of data used inside the library, so the type hints read like sentences."""
from typing import TYPE_CHECKING, Callable, List, Mapping, Tuple, Union

try:
    from typing import Protocol, TypedDict
except ImportError:                                  # Python before 3.8 has neither
    Protocol, TypedDict = object, lambda name, fields, total=True: dict

if TYPE_CHECKING:
    from .kinds.attention import Brain as AttentionBrain
    from .kinds.card_machine import CardBrain
    from .kinds.counting import Brain as CountingBrain

Vector = List[float]                                 # one card, or one word: a list of numbers
Grid = List[Vector]                                  # a pile of cards, or a row of words
Question = Tuple[str, str]                           # (clue, the letter that came next)
Group = Tuple[Tuple[int, ...], Mapping[int, int]]    # (card places of a clue, how often each answer came)
Back = Callable[[Grid], Grid]                        # sends blame backwards through one step
Say = Callable[[int, int, float], object]            # told how training goes: (done, out of, loss)
Kept = Tuple[Grid, Grid]                             # the labels and the contents of the words already read
BrainKind = Union["CardBrain", "CountingBrain", "AttentionBrain"]      # the inside of a machine


class LookBack(Protocol):
    """Sends blame back through one look. shares says who looked where: head, then letter.
    given is the blame that came in, once it was sent back."""
    shares: List[Grid]
    given: Grid

    def __call__(self, blame: Grid) -> Grid: ...


class StackBack(Protocol):
    """Sends blame back through a whole transformer. shares and looks have one entry for each look."""
    shares: List[List[Grid]]
    looks: List[LookBack]

    def __call__(self, blame: Grid) -> Grid: ...


RunBack = Union[LookBack, StackBack]

Memory = TypedDict("Memory", {"m": List[Grid], "s": List[Grid], "picker": List[int]})

# what is written in a machine's file; which entries are there depends on the kind
SavedMachine = TypedDict("SavedMachine", {
    "id": str, "name": str, "about": str, "alphabet": Union[str, List[str]], "kind": str, "context": int,
    "pooling": str, "step": float, "clue": Grid, "answer": Grid, "rounds": int, "table": Mapping[str, Mapping[str, int]],
    "layers": List[Grid], "bias": Vector, "shorter_clues": bool, "size": int, "heads": int, "blocks": int, "seed": int, "changes": int, "tables": List[Grid], "memory": Memory, "switches": Mapping[str, bool], "uses": int,
}, total=False)
