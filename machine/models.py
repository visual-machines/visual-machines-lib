"""The machines that come with the library, ready to load. Type Models. to see them all."""

from enum import Enum


class Models(str, Enum):
    """The machines that come with the library, ready to load. Type Models. to see them all.

    The choices:
        Models.SANKOFA_8             trained, the one to start with
        Models.SANKOFA_8_UNTRAINED   the same, before training
        Models.NO_ORDER_8            trained, but cannot see order
        Models.ONE_CARD_2            the smallest trained one
        Models.SANKOFA_TRANSFORMER   a trained transformer
        Models.WORKSHEET_ONE_CARD    the hand-worked example, one card
        Models.WORKSHEET_TWO_CARDS   the hand-worked example, two cards

    Each one is also its name as text, so Models.SANKOFA_8 and "sankofa-8" do the same.

    Example:
        >>> from machine import Machine, Models
        >>> Machine.load(Models.SANKOFA_8).guess("the ")
        'c'
        >>> for model in Models:
        ...     print(model)
        sankofa-8
        sankofa-8-untrained
        no-order-8
        one-card-2
        sankofa-transformer
        worksheet-one-card
        worksheet-two-cards
    """

    SANKOFA_8 = "sankofa-8"
    """The trained model to start with. Joined machine, 8 numbers per card, 400 rounds.
    Right on 358 of the 405 questions in data.txt."""

    SANKOFA_8_UNTRAINED = "sankofa-8-untrained"
    """Sankofa-8 before any training: random numbers. Train it yourself and compare."""

    NO_ORDER_8 = "no-order-8"
    """Average machine, 8 numbers per card, 400 rounds. It cannot see the order of letters,
    so it gets 230 of 405 right. Compare it with Sankofa-8."""

    ONE_CARD_2 = "one-card-2"
    """The smallest trained model: one card per letter, 2 numbers, 100 rounds. 84 of 405 right."""

    SANKOFA_TRANSFORMER = "sankofa-transformer"
    """A trained transformer: 2 blocks, 500 changes. Looks back 8 letters."""

    WORKSHEET_ONE_CARD = "worksheet-one-card"
    """Tiny and untrained, for working out by hand: letters 'the cd' only, one card each."""

    WORKSHEET_TWO_CARDS = "worksheet-two-cards"
    """Tiny and untrained, for working out by hand: letters 'the cd' only, two cards each."""

    def __str__(self) -> str:
        return self.value
