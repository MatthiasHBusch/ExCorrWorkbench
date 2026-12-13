"""Frozen copy of experiments/alloy.py of the ExCorr 2.0 release (build f51ccae9a5cf):
the composition as model input (composition_inputs and everything it calls:
parse_analysis, parse_wording, nominal_in, material_class, composition_one, NOMINAL_IN, CLASS_TYPICAL ...).

MUST STAY IDENTICAL IN BEHAVIOUR to the source (see modeling/paper/__init__.py); checked by tests/test_modeling_paper.py.

Left out: the earlier encoding (composition, parse_printed, nominal, NOMINAL, FLOOR, TOKEN), coverage and
leak_check (reports of the paper).
"""
import re

import numpy as np
import pandas as pd

RARE_EARTH = {"Nd", "Gd", "Ce", "La", "Pr", "Dy", "Er", "Sm", "Yb", "Ho", "Tb", "RE"}

ELEMENTS = ["Fe", "C", "Mn", "Si", "P", "S", "Cr", "Ni", "Mo", "Cu", "Al", "Zn", "Mg", "Ti", "V", "Nb", "N", "Sn", "Pb",
            "Zr", "Ca", "Y", "RE", "Co", "W", "Li", "Ag", "Sb", "Bi", "B"]


SYMBOLS = set(ELEMENTS) | RARE_EARTH | {"O", "H", "Cd", "As", "Se", "Te", "Ga", "Ge", "Ta", "Hf", "Sc", "Sr", "Ba", "Na", "K",
                                       "Be", "In", "Au", "Pt", "Pd"}


PPM_FE = re.compile(r"(\d+)\s*ppm\s*Fe", re.I)


PPM_FE_NAME = re.compile(r"Mg\s*-\s*(\d{2,4})\s*Fe\b", re.I)        # "pure Mg (Mg-342Fe)": 342 ppm Fe


# ---------------------------------------------------------------------------------------------------------------------
# composition_inputs: the composition as model input
# ---------------------------------------------------------------------------------------------------------------------
IN_FLOOR = 1e-4          # wt% (1 ppm): only for an element the source gives as 0, nil, n.d. or trace

IN_ELEMENTS = ["Fe", "C", "Mn", "Si", "P", "S", "Cr", "Ni", "Mo", "Cu", "Al", "Zn", "Mg", "Ti", "V", "Nb", "Sn", "Pb",
               "Zr", "Ca", "Y", "RE", "Li", "Co", "N"]

BASES = ["printed", "wording", "nominal", "typical", "pure", "none"]

ATOMIC_MASS = {"H": 1.008, "Li": 6.94, "B": 10.81, "C": 12.011, "N": 14.007, "O": 15.999, "Mg": 24.305, "Al": 26.982,
               "Si": 28.085, "P": 30.974, "S": 32.06, "Ca": 40.078, "Ti": 47.867, "V": 50.942, "Cr": 51.996, "Mn": 54.938,
               "Fe": 55.845, "Co": 58.933, "Ni": 58.693, "Cu": 63.546, "Zn": 65.38, "As": 74.922, "Se": 78.971,
               "Y": 88.906, "Zr": 91.224, "Nb": 92.906, "Mo": 95.95, "Ag": 107.87, "Cd": 112.41, "Sn": 118.71,
               "Sb": 121.76, "Te": 127.6, "La": 138.91, "Ce": 140.12, "Pr": 140.91, "Nd": 144.24, "Gd": 157.25,
               "W": 183.84, "Pb": 207.2, "Bi": 208.98}

# "El value": the value alternatives of the normalised strings of the build, plus nil / n.d. / trace (-> floor) and
# "-" / rest / bal (-> unknown, or the balance for the base metal); "0.03 max" as well as "max 0.03"
TOKEN_IN = re.compile(r"(?<![A-Za-z])([A-Z][a-z]?)\s*:?\s+~?\s*(bal\w*|rest|nil|n\.?\s?d\.?|tr(?:ace)?s?\b|(?:max|min)\.?\s*[\d.]+|"
                      r"[<>≤≥]=?\s*[\d.]+|[\d.]+\s*[-–]\s*[\d.]+|[\d.]+(?:\s*max\b)?|-)", re.I)

# "0.21 C", "0.21 wt% C", "4.32% Cu", "97.35 % Cu", "70% Cu": a number with a decimal point or a percent sign, then
# a symbol that is not followed by a lower-case letter or a digit (so "Al2O3", "SiC" do not count)
VALUE_EL = re.compile(r"(?<![\w.\-])(\d+\.\d+(?:\s*-\s*\d+\.\d+)?|\d+(?=\s*(?:wt\.?\s*%|wt-?%|%|per\s*cent)))\s*(?:wt\.?\s*%|wt-?%|%|per\s*cent)?\s*"
                      r"([A-Z][a-z]?)(?![a-z0-9])")

# designations with contents: "Cu-7Al", "Mg-0.8Ca", "Al-0.13Si-0.52Fe-...", "13Cr-5Ni-2Mo", "65Cu-35Zn"
CHAIN = re.compile(r"(?:(?<![A-Za-z0-9])[A-Z][a-z]?\s*-\s*)?(?<![A-Za-z0-9.])\d+(?:\.\d+)?[A-Z][a-z]?(?:\s*-\s*\d+(?:\.\d+)?[A-Z][a-z]?)+(?![a-z0-9])"
                   r"|(?<![A-Za-z0-9])[A-Z][a-z]?\s*-\s*\d+(?:\.\d+)?[A-Z][a-z]?(?![a-z0-9])")

# "El value" in the wording: a decimal number, or an integer with a percent sign ("Al 1060", "P 110" do not count)
EL_VALUE_W = re.compile(r"(?<![A-Za-z])([A-Z][a-z]?)\s*:?\s+(\d+\.\d+|\d+(?=\s*(?:wt\.?\s*)?%))")

CHAIN_PART = re.compile(r"(\d+(?:\.\d+)?)([A-Z][a-z]?)")

PURITY = re.compile(r"(?<![\d.])(9[89](?:\.\d+)?|100)\s*(?:wt\.?\s*%|%|per\s*cent)", re.I)


def _val(v):
    """(kind, value) of a value string: ("num", x), ("floor", None), ("unknown", None) or ("bal", None)."""
    s = v.replace("–", "-").strip().lower()
    if s.startswith("bal") or s == "rest":
        return "bal", None
    if s == "-":
        return "unknown", None
    if re.match(r"nil|n\.?\s?d|tr", s):
        return "floor", None
    m = re.match(r"([\d.]+)\s*-\s*([\d.]+)$", s)
    try:
        x = (float(m.group(1)) + float(m.group(2))) / 2 if m else float(re.sub(r"[^\d.]", "", s))
    except ValueError:
        return "unknown", None
    if re.match(r"(max|<|≤)", s) or s.endswith("max"):
        x /= 2
    return ("floor", None) if x == 0 else ("num", x)


def parse_analysis(text, base):
    """Element -> wt% from an analysis string ("El value, ..., (unit, ...)"); None if nothing usable. Values: a
    number, IN_FLOOR for 0 / nil / n.d. / trace; elements given as "-" or "rest" (other than the base metal) are left
    out (unknown). ppm is divided by 10^4, at% converted with atomic masses (all elements must have a mass). The base
    metal is the balance where the string gives "bal"/"rest", a bound or nothing for it."""
    if not text:
        return None
    m = re.search(r"\(([^()]*)\)\s*$", text)
    unit = m.group(1).lower().split(",")[0] if m else ""
    if "vol" in unit:
        return None
    body = text[:m.start()] if m and re.search(r"wt|at|ppm|mass|stated|measured", m.group(1), re.I) else text
    out, bal = {}, None
    for el, v in TOKEN_IN.findall(body):
        if el not in SYMBOLS:
            continue
        kind, x = _val(v)
        if el == base and (kind == "bal" or v.strip()[:1] in "<≤>"):
            bal = el
        elif kind == "num" and 0 < x <= 100 + 1e6 * ("ppm" in unit):
            out[el] = x
        elif kind == "floor":
            out[el] = 0.0
    if not out and bal is None:
        return None
    if "ppm" in unit:
        out = {e: x / 1e4 for e, x in out.items()}
    elif re.match(r"at", unit):
        if not all(e in ATOMIC_MASS for e in list(out) + [base]):
            return None
        rest = max(0.0, 100.0 - sum(v for e, v in out.items() if e != base)) if base not in out or bal else None
        at = {**out, **({base: rest} if rest is not None else {})}
        tot = sum(v * ATOMIC_MASS[e] for e, v in at.items())
        out = {e: 100.0 * v * ATOMIC_MASS[e] / tot for e, v in at.items()}
        bal = None
    if any(x > 100 for x in out.values()):
        return None
    if bal or base not in out:
        out[base] = max(0.0, 100.0 - sum(v for e, v in out.items() if e != base))
    return out


def parse_wording(text, base):
    """Contents stated in the wording (substrate_as_reported, designation, alloy string), normalised to element ->
    wt%: "El value" (with % or a decimal point), "value El", designation chains ("Cu-7Al", "13Cr-5Ni-2Mo",
    "65Cu-35Zn"), brass and copper-nickel ratios ("70/30", "7:3", "65-35", "Cu37Zn", "CuZn37", "HSn70-1", "H62"),
    "CuSn14", and a purity ("99.99 %", taken as the base metal's content). None if the wording states nothing."""
    t = text.replace("–", "-").replace("—", "-")
    out = {}
    for el, v in EL_VALUE_W.findall(t):                                        # "Cu 63%", "C 0.093 %", "Mg 2.9"
        if el in SYMBOLS and float(v) <= 100:
            out.setdefault(el, float(v))
    for v, el in VALUE_EL.findall(t):                                           # "0.21 wt% C", "0.08-0.12 % C"
        x = np.mean([float(z) for z in re.split(r"\s*-\s*", v)])
        if el in SYMBOLS and x <= 100:
            out.setdefault(el, x)
    m = re.search(rf"(?<![A-Za-z]){base}((?:[A-Z][a-z]?\d+(?:\.\d+)?)+)(?![\d.])", t) if base in SYMBOLS else None
    if m:                                                                       # EN designations: CuAl9Ni5Fe4, AlMg3
        for el, v in re.findall(r"([A-Z][a-z]?)(\d+(?:\.\d+)?)", m.group(1)):
            if el in SYMBOLS and float(v) < 50:
                out.setdefault(el, float(v))
    for ch in CHAIN.findall(t):                                                 # "Cu-7Al", "13Cr-5Ni-2Mo"
        for v, el in CHAIN_PART.findall(ch):
            if el in SYMBOLS and float(v) < 100:
                out.setdefault(el, float(v))
    if base == "Cu":
        low = t.lower()
        m = re.search(r"\bH\s?Sn\s?(\d{2})\s*-\s*(\d)", t)                     # HSn70-1: Cu 70, Sn 1, Zn rest
        if m:
            out.update({"Cu": float(m.group(1)), "Sn": float(m.group(2)), "Zn": 100.0 - float(m.group(1)) - float(m.group(2))})
        m = re.search(r"(?<![\d.])(\d{2})\s*[/:\-]\s*(\d{2})(?![\d.])", t) or re.search(r"(?<![\d.])(\d)\s*:\s*(\d)(?![\d.])", t)
        if m and "Zn" not in out and "Ni" not in out:
            a, b = float(m.group(1)), float(m.group(2))
            if a + b == 10:
                a, b = 10 * a, 10 * b
            if a + b == 100 and a > b:
                out[("Ni" if re.search(r"ni|cupro", low) else "Zn")] = b
        m = re.search(r"Cu\s?Zn\s?(\d{2})|Cu\s?(\d{2})\s?Zn", t)
        if m and "Zn" not in out:
            out["Zn"] = float(m.group(1) or m.group(2))
        m = re.search(r"Cu\s?Sn\s?(\d{1,2})(?!\d)", t)
        if m and "Sn" not in out:
            out["Sn"] = float(m.group(1))
        m = re.search(r"(?<![A-Za-z])H(6[2-9]|[789]\d)(?!\d)", t)               # Chinese brass grade H62: Cu 62
        if m and "Zn" not in out and "brass" in low:
            out["Zn"] = 100.0 - float(m.group(1))
    if not [e for e in out if e != base]:
        m = PURITY.search(t)
        if m and base in SYMBOLS:
            return {base: float(m.group(1))}, "pure"
        if base in out:
            return {base: out[base]}, "pure"
        return None, None
    if sum(v for e, v in out.items() if e != base) > 100:
        return None, None
    if base not in out:
        out[base] = max(0.0, 100.0 - sum(v for e, v in out.items() if e != base))
    return out, "wording"


# nominal compositions of named grades (wt%; alloying elements the grade specifies; the base metal is the balance;
# every other element unknown). Matched on designation + alloy string + wording, with digit look-arounds so that
# "SS304", "304SS", "AISI304", "C1018" match. Values: the middle of the specified range, or a typical heat where the
# grade sets only maxima. Rows marked M hold nominal compositions entered from general knowledge of the alloy, not
# taken from a standard; they were not checked by a metallurgist.
NOMINAL_IN = [
    # magnesium
    (r"AZ\s?-?31", "Mg", {"Al": 3.0, "Zn": 1.0, "Mn": 0.3}),
    (r"AZ\s?-?91", "Mg", {"Al": 9.0, "Zn": 0.7, "Mn": 0.2}),
    (r"AZ\s?-?61", "Mg", {"Al": 6.0, "Zn": 1.0, "Mn": 0.3}),
    (r"AM\s?-?50", "Mg", {"Al": 5.0, "Mn": 0.4}),
    (r"AM\s?-?60", "Mg", {"Al": 6.0, "Mn": 0.3}),
    (r"ZE\s?-?41", "Mg", {"Zn": 4.2, "RE": 1.2, "Zr": 0.7}),
    (r"WE\s?-?43", "Mg", {"Y": 4.0, "RE": 3.0, "Zr": 0.5}),
    (r"(?<![A-Za-z0-9])E21(?!\d)|Elektron\s*21", "Mg", {"RE": 4.2, "Zn": 0.3, "Zr": 0.5}),
    # aluminium
    (r"(?<!\d)10[56]0(?!\d)", "Al", {"Fe": 0.25, "Si": 0.1}),
    (r"(?<!\d)1100(?!\d)", "Al", {"Cu": 0.12, "Fe": 0.5, "Si": 0.3}),
    (r"(?<!\d)2024(?!\d)", "Al", {"Cu": 4.4, "Mg": 1.5, "Mn": 0.6}),
    (r"(?<!\d)2014(?!\d)", "Al", {"Cu": 4.4, "Si": 0.8, "Mn": 0.8, "Mg": 0.5}),              # M
    (r"ADC\s?12", "Al", {"Si": 10.5, "Cu": 2.5, "Fe": 0.9, "Zn": 1.0}),                       # M
    (r"(?<!\d)3003(?!\d)", "Al", {"Mn": 1.2, "Cu": 0.12}),
    (r"(?<!\d)5052(?!\d)", "Al", {"Mg": 2.5, "Cr": 0.25}),
    (r"(?<!\d)5083(?!\d)", "Al", {"Mg": 4.4, "Mn": 0.7, "Cr": 0.15}),
    (r"(?<!\d)5754(?!\d)", "Al", {"Mg": 3.1, "Mn": 0.25}),                                   # M
    (r"(?<!\d)6061(?!\d)", "Al", {"Mg": 1.0, "Si": 0.6, "Cu": 0.28, "Cr": 0.2}),
    (r"(?<!\d)6063(?!\d)", "Al", {"Mg": 0.7, "Si": 0.4}),
    (r"(?<!\d)7075(?!\d)", "Al", {"Zn": 5.6, "Mg": 2.5, "Cu": 1.6, "Cr": 0.23}),
    # stainless steels
    (r"(?<!\d)316L?(?!\d)", "Fe", {"Cr": 17.0, "Ni": 12.0, "Mo": 2.5, "Mn": 1.0, "C": 0.03}),
    (r"(?<!\d)304L?(?!\d)", "Fe", {"Cr": 18.5, "Ni": 9.0, "Mn": 1.0, "C": 0.04}),
    (r"(?<!\d)2205(?!\d)|duplex\s+stainless", "Fe", {"Cr": 22.0, "Ni": 5.5, "Mo": 3.0, "N": 0.17, "C": 0.02}),  # M
    (r"(?<!\d)430(?!\d)", "Fe", {"Cr": 17.0, "C": 0.08}),                                     # M
    (r"(?<!\d)410(?!\d)", "Fe", {"Cr": 12.5, "C": 0.12}),                                     # M
    (r"(?<!\d)420(?!\d)", "Fe", {"Cr": 13.0, "C": 0.3}),                                      # M
    (r"(?<!\d)201(?!\d)", "Fe", {"Cr": 17.0, "Ni": 4.5, "Mn": 6.5, "C": 0.1, "N": 0.2}),      # M
    (r"T\s?-?22(?!\d)", "Fe", {"Cr": 2.25, "Mo": 1.0, "C": 0.1, "Mn": 0.45}),                # M
    # OCTG (API 5CT) and line pipe (API 5L); the 5CT grades set mostly maxima: typical heats
    (r"(?<![A-Za-z0-9])T\s?-?95(?!\d)", "Fe", {"C": 0.3, "Mn": 0.6, "Cr": 1.0, "Mo": 0.6}),                   # M
    (r"(?<![A-Za-z0-9])P\s?-?110(?!\d)", "Fe", {"C": 0.28, "Mn": 1.2, "Cr": 0.9, "Mo": 0.2}),                 # M
    (r"(?<![A-Za-z0-9])[NL]\s?-?80(?!\d)", "Fe", {"C": 0.3, "Mn": 1.4, "Si": 0.25}),                         # M
    (r"(?<![A-Za-z0-9])[JK]\s?-?55(?!\d)", "Fe", {"C": 0.35, "Mn": 1.2, "Si": 0.25}),                        # M
    (r"(?<![A-Za-z0-9])X\s?-?(?:42|46|52|56)(?!\d)", "Fe", {"C": 0.12, "Mn": 1.1, "Si": 0.25}),              # M
    (r"(?<![A-Za-z0-9])X\s?-?(?:60|65|70|80|100)(?!\d)", "Fe", {"C": 0.08, "Mn": 1.4, "Si": 0.25, "Nb": 0.04, "V": 0.04, "Ti": 0.02}),  # M
    # plain carbon steels by grade
    (r"(?<!\d)1010(?!\d)", "Fe", {"C": 0.10, "Mn": 0.45}),
    (r"(?<!\d)1015(?!\d)", "Fe", {"C": 0.15, "Mn": 0.45}),                                    # M
    (r"(?<!\d)1018(?!\d)", "Fe", {"C": 0.18, "Mn": 0.75}),
    (r"(?<!\d)1020(?!\d)", "Fe", {"C": 0.20, "Mn": 0.45}),
    (r"(?<!\d)1022(?!\d)", "Fe", {"C": 0.20, "Mn": 0.85}),                                    # M
    (r"(?<!\d)1045(?!\d)", "Fe", {"C": 0.45, "Mn": 0.75}),
    (r"Q\s?-?235|(?<![A-Za-z0-9])A3(?![\d])", "Fe", {"C": 0.17, "Mn": 0.5, "Si": 0.2}),       # A3: old GB name of Q235, M
    (r"(?<![A-Za-z])(?:St|ST|Ст|CT)\.?\s?-?3(?![\d])|Steel-3|(?<![A-Za-z0-9])3\s?sp(?![a-z])", "Fe", {"C": 0.18, "Mn": 0.5, "Si": 0.2}),
    (r"(?<![A-Za-z])S\s?235|(?<![A-Za-z])[Ss][Tt]\.?\s?-?37(?!\d)|OL\s?37|(?<![A-Za-z])E\s?24(?!\d)", "Fe", {"C": 0.17, "Mn": 0.6}),  # M
    (r"(?<![A-Za-z])[Ss][Tt]\.?\s?-?12(?!\d)|DC01", "Fe", {"C": 0.08, "Mn": 0.4}),               # M
    (r"(?<!\d)08\s?[Kk][Pp](?![a-z])", "Fe", {"C": 0.08, "Mn": 0.4, "Si": 0.02}),              # M
    (r"(?<![A-Za-z0-9.])(?:St\.?\s?)?20\s+steel|steel\s+(?:St\.?\s?)?20(?![\d.])|(?<![A-Za-z])St\.?\s?20(?![\d.])|(?<![\d.])20\s?#",
     "Fe", {"C": 0.20, "Mn": 0.5, "Si": 0.27}),                                               # GOST 1050 / GB 699 steel 20, M
    (r"(?<![A-Za-z0-9])30\s?(?:X|Kh)(?![A-Za-z0-9])", "Fe", {"C": 0.3, "Cr": 0.9, "Mn": 0.65, "Si": 0.27}),    # GOST 4543 30Kh, M
    (r"(?<![\d.])45\s?#|(?<![A-Za-z0-9.])45\s+steel|(?<![A-Za-z])X?C\s?45(?![\d])|C\s?40E", "Fe", {"C": 0.45, "Mn": 0.65, "Si": 0.27}),   # M
    (r"(?<![A-Za-z])X?C\s?48(?!\d)", "Fe", {"C": 0.48, "Mn": 0.65, "Si": 0.25}),              # M
    (r"(?<![A-Za-z])X?C\s?38(?!\d)", "Fe", {"C": 0.38, "Mn": 0.65, "Si": 0.25}),              # M
    (r"(?<![A-Za-z])X?C\s?35E?(?!\d)", "Fe", {"C": 0.35, "Mn": 0.65, "Si": 0.25}),            # M
    (r"(?<![A-Za-z])X?C\s?22E?(?!\d)", "Fe", {"C": 0.22, "Mn": 0.6, "Si": 0.25}),             # M
    (r"(?<![A-Za-z])C\s?75S?(?!\d)", "Fe", {"C": 0.75, "Mn": 0.7, "Si": 0.25}),               # M
    (r"(?<!\d)1008(?!\d)", "Fe", {"C": 0.08, "Mn": 0.4}),                                    # M
    (r"(?<!\d)1040(?!\d)", "Fe", {"C": 0.40, "Mn": 0.75}),                                   # M
    (r"(?<!\d)1050(?!\d)", "Fe", {"C": 0.50, "Mn": 0.75}),                                   # M (no Al 1050 clash: base Fe)
    (r"G\s?1018", "Fe", {"C": 0.18, "Mn": 0.75}),
    (r"[QB]\s?-?235|HPB\s?235", "Fe", {"C": 0.17, "Mn": 0.5, "Si": 0.2}),                    # M
    (r"(?<![A-Za-z0-9])A\s?36(?!\d)", "Fe", {"C": 0.2, "Mn": 0.9, "Si": 0.25}),              # M
    (r"106\s*Gr\.?\s*B|106\s+grade\s+B", "Fe", {"C": 0.25, "Mn": 0.6, "Si": 0.2}),         # M
    (r"IS\s?-?2062", "Fe", {"C": 0.2, "Mn": 1.2}),                                            # M
    (r"516\s*Gr\.?\s*70|516-70", "Fe", {"C": 0.22, "Mn": 1.0, "Si": 0.25}),                   # M
    # copper alloys by UNS / EN number
    (r"C\s?26000|CuZn30(?!\d)", "Cu", {"Zn": 30.0}),
    (r"C\s?27200|CuZn37(?!\d)", "Cu", {"Zn": 37.0}),
    (r"C\s?28000|CuZn40(?!\d)|Muntz", "Cu", {"Zn": 40.0}),
    (r"C\s?70600|CuNi10Fe", "Cu", {"Ni": 10.0, "Fe": 1.3, "Mn": 0.6}),
    (r"C\s?71500|CuNi30", "Cu", {"Ni": 30.0, "Fe": 0.6, "Mn": 0.6}),
]

NOMINAL_IN = [(re.compile(p), b, c) for p, b, c in NOMINAL_IN]

# class-typical contents, for a row that names only a class (no analysis, no stated content, no grade). The first
# pattern that matches wins. Plain carbon steel is ONE class (mild, low-carbon, carbon steel, "steel"): the paper's
# word "mild" or "carbon" does not reach the inputs.
CLASS_TYPICAL = [
    # (class, base, pattern on "designation alloy substrate", contents in wt%, what it stands for)
    ("martensitic stainless", "Fe", r"martensitic|13\s?%?\s?Cr", {"Cr": 12.5, "C": 0.15}, "AISI 410"),
    ("ferritic stainless", "Fe", r"ferritic\s+stainless", {"Cr": 17.0, "C": 0.08}, "AISI 430"),
    ("duplex stainless", "Fe", r"duplex", {"Cr": 22.0, "Ni": 5.5, "Mo": 3.0, "N": 0.17, "C": 0.02}, "2205"),
    ("austenitic stainless", "Fe", r"stainless|(?<![A-Za-z])SS(?![A-Za-z])|austenitic", {"Cr": 18.0, "Ni": 8.5, "Mn": 1.5, "Si": 0.5, "C": 0.05}, "AISI 304"),
    ("ductile cast iron", "Fe", r"ductile|nodular|spheroidal", {"C": 3.6, "Si": 2.5, "Mn": 0.3, "Mg": 0.04}, "EN-GJS-400"),
    ("grey cast iron", "Fe", r"cast\s*iron|gr[ea]y\s*iron", {"C": 3.4, "Si": 2.2, "Mn": 0.6, "P": 0.1, "S": 0.08}, "EN-GJL-250"),
    ("OCTG steel", "Fe", r"OCTG|tubing|casing|5CT", {"C": 0.3, "Mn": 1.3, "Si": 0.25}, "API 5CT N80 / J55"),
    ("line pipe steel", "Fe", r"pipeline|line\s*pipe|\bAPI\b|5L", {"C": 0.1, "Mn": 1.3, "Si": 0.25, "Nb": 0.04, "V": 0.04, "Ti": 0.02}, "API 5L X52-X70"),
    ("reinforcing steel", "Fe", r"rebar|reinforc", {"C": 0.2, "Mn": 0.8, "Si": 0.3, "P": 0.03, "S": 0.03}, "B500B"),
    ("plain carbon steel", "Fe", r"steel|(?<![A-Za-z])[MC]S(?![A-Za-z])", {"C": 0.17, "Mn": 0.6, "Si": 0.2, "P": 0.02, "S": 0.02}, "AISI 1015-1020"),
    ("nickel-aluminium bronze", "Cu", r"nickel[-\s]alumin\w*\s+bronze|NAB|CuAl\d+Ni", {"Al": 9.5, "Ni": 5.0, "Fe": 4.0, "Mn": 1.0}, "CuAl10Ni5Fe4"),
    ("aluminium bronze", "Cu", r"alumin\w*\s+bronze|Al[-\s]bronze|CuAl", {"Al": 8.0, "Fe": 2.5}, "CuAl8Fe3"),
    ("tin bronze", "Cu", r"bronze|CuSn", {"Sn": 8.0, "P": 0.2}, "CuSn8 / C52100"),
    ("duplex brass", "Cu", r"duplex\s+brass|alpha[-\s]beta", {"Zn": 40.0}, "CuZn40"),
    ("brass", "Cu", r"brass|CuZn", {"Zn": 35.0}, "CuZn35-37"),
    ("copper-nickel", "Cu", r"cupro|Cu\s?-?\s?Ni|copper[-\s]nickel", {"Ni": 10.0, "Fe": 1.3, "Mn": 0.6}, "CuNi10Fe1Mn / C70600"),
]

CLASS_TYPICAL = [(n, b, re.compile(p, re.I), c, s) for n, b, p, c, s in CLASS_TYPICAL]

PURE_WORDS = re.compile(r"\bpure\b|puratronic|high[-\s]purity|\bHP\s?-?Mg|\bCP\s?-?(?:Mg|Ti|Al|Cu)|\b99\.\d|\bOFHC\b|oxygen[-\s]free"
                        r"|armco|electrolytic|commercial(?:ly)?\s+(?:pure\s+)?(?:copper|zinc|alumin|magnesium|nickel|iron)"
                        r"|^\s*(?:iron|copper|zinc|aluminium|aluminum|magnesium|nickel|tin|lead|titanium|Fe|Cu|Zn|Al|Mg|Ni|Sn|Pb|Ti)\s*$", re.I)


def material_class(designation, alloy, substrate, base):
    """(class, contents) of CLASS_TYPICAL for the wording, or (None, None)."""
    text = f"{designation} {alloy} {substrate}"
    for name, b, pat, c, _ in CLASS_TYPICAL:
        if b == base and pat.search(text):
            return name, c
    return None, None


def nominal_in(text, base):
    for pat, b, comp in NOMINAL_IN:
        if b == base and pat.search(text):
            return {**comp, base: 100.0 - sum(comp.values())}
    return None


def _round_sig(x, sig):
    return float(f"{x:.{sig}g}") if x > 0 else x


def composition_one(comp, des, al, sub, base, typical=True):
    """(element -> wt%, basis) for one material, in the order of composition_inputs."""
    c = parse_analysis(comp, base)
    if c is not None:
        return c, "printed"
    if base == "Mg":                                                   # Fe content in a magnesium name
        m = PPM_FE.search(f"{des} {al} {sub}") or PPM_FE_NAME.search(f"{des} {al} {sub}")
        if m:
            fe = int(m.group(1)) / 1e4
            return {"Fe": fe, "Mg": 100.0 - fe}, "wording"
    for text in (sub, f"{des} {al}"):
        c, b = parse_wording(text, base)
        if c is not None and b == "wording":
            return c, "wording"
    c = nominal_in(f"{des} {al} {sub}", base)
    if c is not None:
        return c, "nominal"
    for text in (sub, f"{des} {al}"):                                   # a stated purity
        c, b = parse_wording(text, base)
        if c is not None:
            return c, "pure"
    if typical:
        _, t = material_class(des, al, sub, base)
        if t is not None:
            return {**t, base: 100.0 - sum(t.values())}, "typical"
    if base in SYMBOLS and (PURE_WORDS.search(f"{des} {al}") or PURE_WORDS.search(sub)):
        return {base: 99.9}, "pure"
    return None, "none"


def composition_inputs(d, typical=True, round_sig=None, with_basis=False):
    """Numeric material inputs for every row of d.

    Contract:
      returns  a DataFrame with index = d.index and one float32 column `in_<X>` per element of IN_ELEMENTS (in that
               order): log10 of the content in wt% (e.g. 18 % Cr -> 1.255, 0.17 % C -> -0.770, 220 ppm Fe -> -1.658).
               NaN = the source does not give the element (not listed, "-", "rest" for a non-base element, or no
               source at all). -4.0 (1 ppm, IN_FLOOR) only where the source gives 0, nil, n.d. or trace. "<x", "max x",
               "x max" are x/2; a range is its midpoint. The base metal's column is the balance where the source gives
               it as "bal"/"rest" or not at all; RE is the sum of the rare earths. No imputation here.
               with_basis=True adds a categorical column `comp_basis` (BASES), for reports only, never a model input.
      d        any frame with BaseMaterial and Alloy; material_composition, material_designation and
               substrate_as_reported are used where present (rows of the earlier datasets included).
      typical  False: no class-typical values (variant base+comp_stated); such rows fall to "pure" or "none".
      round_sig  e.g. 1: the contents of printed and wording rows rounded to that many significant figures before the
               log (sensitivity variant base+comp_rounded: a vector is less often unique to one paper).

    Source per row, the first that gives something:
        printed   the analysis in material_composition (parse_analysis; at% and ppm converted)
        wording   contents stated in the wording: substrate_as_reported, else designation + alloy string
                  (parse_wording), or the Fe ppm in a magnesium name
        nominal   a named grade of NOMINAL_IN in designation + alloy + wording
        pure      a stated purity ("99.99 %": the base metal at that content), else (after typical) a metal called
                  pure, Armco, electrolytic, CP, or named bare: base metal 99.9; every other element unknown
        typical   contents typical of a class named in the wording (CLASS_TYPICAL)
        none      nothing: every element NaN"""
    cols = {c: (d[c] if c in d.columns else pd.Series("", index=d.index)) for c in
            ("material_composition", "material_designation", "Alloy", "substrate_as_reported", "BaseMaterial")}
    keys = pd.DataFrame(cols).fillna("").astype(str)
    keys["BaseMaterial"] = keys.BaseMaterial.str.strip()
    cache, rows, basis = {}, [], []
    for k in keys.itertuples(index=False, name=None):
        if k not in cache:
            c, b = composition_one(*k, typical=typical)
            if c is None:
                vals = [np.nan] * len(IN_ELEMENTS)
            else:
                if round_sig and b in ("printed", "wording"):
                    c = {e: _round_sig(v, round_sig) for e, v in c.items()}
                re_sum = sum(v for e, v in c.items() if e in RARE_EARTH)
                c = {**c, "RE": re_sum} if any(e in RARE_EARTH for e in c) else c
                vals = [np.log10(max(c[e], IN_FLOOR)) if e in c else np.nan for e in IN_ELEMENTS]
            cache[k] = (vals, b)
        rows.append(cache[k][0])
        basis.append(cache[k][1])
    out = pd.DataFrame(rows, columns=[f"in_{e}" for e in IN_ELEMENTS], index=d.index, dtype=np.float32)
    if with_basis:
        out["comp_basis"] = pd.Categorical(basis, categories=BASES)
    return out


def fe_content(d):
    """Iron content of magnesium materials: log10 of the Fe weight percent (e.g. 220 ppm = 0.022 % -> -1.66), NaN
    for other base metals and where the source gives none. One column of composition_inputs."""
    return composition_inputs(d).in_Fe.where(d.BaseMaterial.astype(str).str.strip() == "Mg")
