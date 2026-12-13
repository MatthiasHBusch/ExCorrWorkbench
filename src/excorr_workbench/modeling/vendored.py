"""Calls into the paper's frozen code (modeling/paper/). That code stops with SystemExit where its scripts meet data
they cannot handle (a family without a rule in fam.family_of, a table without a structure column, a material
variant the build cannot give). In the workbench a SystemExit would end the process, or silently a thread of the
server, so every call from the workbench into that code which can raise it goes through `guard`, which turns it
into VendoredError: an ordinary exception the pages, the commands and the tests report."""
import contextlib


class VendoredError(RuntimeError):
    """The paper's code stopped (its SystemExit, with its message)."""


@contextlib.contextmanager
def guard(what: str):
    try:
        yield
    except SystemExit as e:
        raise VendoredError(f"{what}: {e}") from e
