"""The error that tells you how to put things right."""

class MachineError(ValueError):
    """The mistake this library raises. Its message says in plain words what to do.
    It is a kind of ValueError, so you can catch it.

    Returns:
        an error

    Example:
        ```python
        try:
            Machine("magic")
        except MachineError as problem:
            print(problem)
        # → There is no "magic" machine. Choose one of: counting, average, joined, attention, transformer
        ```
    """


def whole(name: str, value: object, least: int) -> None:
    """Stop with a clear message unless value is a whole number, least or more.

    Args:
        name: what the number is called
        value: what was given
        least: the smallest allowed

    Example:
        ```python
        from machine.errors import whole
        whole("rounds", 0, 1)    # → error: rounds must be a whole number, 1 or more, not 0.
        ```
    """
    if not isinstance(value, int) or isinstance(value, bool) or value < least:
        raise MachineError("%s must be a whole number, %d or more, not %r." % (name, least, value))
