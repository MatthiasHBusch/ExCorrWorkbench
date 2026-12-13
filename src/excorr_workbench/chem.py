"""Chemistry helpers: the size limit of a structure a user enters, and structure drawings (SVG) of SMILES, cached.

The size limit protects the server: RDKit works on one molecule without letting other requests run, a drawing of a
chain of 2,000 carbons takes over ten seconds, and canonical SMILES of a chain of 5,000 atoms overflow the stack and
end the process. Every route that takes a SMILES (drawing, prediction, placing on the map, the agent's searches)
checks it with size_problem before RDKit builds or draws the molecule. The largest structure of the release has 142
heavy atoms and 377 characters, so the limits leave room for every real inhibitor."""
from functools import lru_cache

from rdkit import Chem, RDLogger
from rdkit.Chem.Draw import rdMolDraw2D

RDLogger.DisableLog("rdApp.*")

SIZES = {"s": (150, 100), "l": (320, 220)}
MAX_SMILES_CHARS = 2000        # checked before parsing (200 heavy atoms with stereo brackets fit)
MAX_HEAVY_ATOMS = 200          # checked on the parsed graph, before sanitising, drawing or canonicalising


class StructureTooLarge(ValueError):
    """A structure above the size limit; the message says which limit, in words for the user."""


def size_problem(smiles, smarts: bool = False) -> str | None:
    """Why a SMILES (or, with smarts=True, a SMARTS pattern) is too large to work on, or None. Cheap: the length of
    the text first, then the heavy atoms of the unsanitised graph (linear in the length)."""
    if not smiles:
        return None
    s = str(smiles)
    what = "SMARTS pattern" if smarts else "SMILES"
    if len(s) > MAX_SMILES_CHARS:
        return (f"The {what} has {len(s):,} characters; at most {MAX_SMILES_CHARS:,} are accepted (structures up to "
                f"{MAX_HEAVY_ATOMS} heavy atoms).")
    try:
        mol = Chem.MolFromSmarts(s) if smarts else Chem.MolFromSmiles(s, sanitize=False)
    except Exception:                   # unreadable: the caller's own parse says so
        return None
    if mol is None:
        return None
    n = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() != 1) if smarts else mol.GetNumHeavyAtoms()
    if n > MAX_HEAVY_ATOMS:
        return (f"The structure has {n:,} heavy atoms; at most {MAX_HEAVY_ATOMS} are accepted (the largest structure "
                "of ExCorr 2.0 has 142).")
    if mol.GetNumAtoms() > 2 * MAX_HEAVY_ATOMS:          # hydrogens written as atoms ([H], [2H]) count here
        return (f"The structure has {mol.GetNumAtoms():,} atoms written out; at most {2 * MAX_HEAVY_ATOMS} are "
                "accepted.")
    return None


def check_size(smiles, smarts: bool = False) -> None:
    """Raises StructureTooLarge when size_problem finds one."""
    problem = size_problem(smiles, smarts)
    if problem:
        raise StructureTooLarge(problem)


@lru_cache(maxsize=4096)
def svg(smiles: str, size: str = "s") -> str | None:
    """SVG drawing of a SMILES, or None if RDKit cannot parse it; StructureTooLarge above the size limit."""
    check_size(smiles)
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return None
    w, h = SIZES.get(size, SIZES["s"])
    d = rdMolDraw2D.MolDraw2DSVG(w, h)
    d.drawOptions().clearBackground = False
    rdMolDraw2D.PrepareAndDrawMolecule(d, mol)
    d.FinishDrawing()
    return d.GetDrawingText()
