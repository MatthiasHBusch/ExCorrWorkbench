"""Two scales for the efficiency of a value: IE, the inhibition efficiency in percent as the paper prints it, and IP,
the inhibition power IP = -log10(1 - IE/100) on which the models of the ExCorr 2.0 paper are trained.

The pages of the workbench show IP, with IE in brackets beside it. Why IP: equal steps in IP
are equal factors in the remaining corrosion rate (IP 1 = 90 %, 2 = 99 %, 3 = 99.9 %), so the difference between
95 % and 99 % counts as much as the one between 50 % and 90 %, and accelerators (negative IE, down to -4,834 % in the
release) stay on a short negative scale instead of dwarfing everything else (IE -100 % is IP -0.30).

The transform is the paper's (`modeling/paper/data.py`, `ip_of` / `ie_of`): IE is capped at IE_CAP from above only, so
IE = 100 % gives IP 4.0, and negative efficiencies are kept.
"""
import numpy as np

IE_CAP = 99.99      # in the default filter 27 rows have IE = 100 exactly, none above; outside value_ok up to 155
SCALES = ("IP", "IE")
DEFAULT = "IP"
IP_CAP = float(-np.log10(1 - IE_CAP / 100))          # 4.0

UNITS = {"IP": "", "IE": "%"}
LABELS = {"IP": "IP", "IE": "IE (%)"}
EXPLAIN = {"IP": "inhibition power IP = -log10(1 - IE/100): 1 = 90 %, 2 = 99 %, 0 = no effect, negative = accelerator",
           "IE": "inhibition efficiency in percent as printed; negative = accelerator"}


def ip_of(ie):
    """IP of efficiencies in percent (array or scalar); IE capped at IE_CAP from above only, NaN stays NaN."""
    ie = np.minimum(np.asarray(ie, float), IE_CAP)
    return -np.log10(1.0 - ie / 100.0)


def ie_of(ip):
    """Efficiency in percent of an IP (back-transform; an IP below 0 gives a negative efficiency)."""
    return 100.0 * (1.0 - 10.0 ** (-np.asarray(ip, float)))


