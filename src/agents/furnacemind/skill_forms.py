"""The editable text of FurnaceMind's skills (user request of 12 Dec 2026): the note layouts of the seven plant
analyses and the variables a skill's text may use.

A skill (``services.fm_skills``) is a header and a Markdown body. With a plant analysis (``plant_skills.SKILLS``) the
analysis computes the numbers, the chart and the data sections in Python, and the body is the **note's layout**: the
text that ``plant_skills`` places under "Write the note in this form". ``FORMS`` holds the layouts the code shipped
with (version 1 of every built-in skill); a skill's published body replaces them for its turn (``override``), so an
edit changes the wording, never a figure. Without an analysis the body is the question itself.

Variables are written ``{name}``. ``GENERAL`` ones are filled for every skill when it runs; ``ANALYSIS`` ones by the
analysis (Shift Pulse's ``{shift}`` and ``{status}``). An unknown name stays as written, so a brace in a skill's text
never breaks a turn (``fill``). Light module: no pandas, no plotly (the API imports it at start).
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar

#: Note layouts of the plant analyses, as shipped (``plant_skills`` fills Shift Pulse's ``{shift}`` and ``{status}``).
FORMS: dict[str, str] = {
    "shift_pulse": """
**Shift {shift}** ({status}) — one line: how the shift ran against the week before (fuel rate, ETA CO, production).
**What moved** — up to 3 bullets from MOVERS: quantity, now against usual with units, × usual spread, better or worse.
**Plant limits** — each line under PLANT LIMITS, else "within the plant limits".
**Next shift** — up to 2 actions as ACTION / REASON / MAGNITUDE, only where a controllable moved (blast volume,
O₂, PCI, steam, hot blast temperature, charging); otherwise name what to watch.
""",
    "thermal_watch": """
**Thermal state** — one line: the state, the last tap with its time, the trend in °C/h.
**Silicon** — one line: level and direction against the normal range.
**What moved before** — up to 3 quantities from DRIVERS that moved 2× usual spread or more, with direction.
**Action** — 1-2 actions as ACTION / REASON / MAGNITUDE; size them with PLANT FACTS where one applies; when the state
is within range and nothing moved, say "hold and watch the next two taps".
""",
    "gas_flow_lens": """
**Gas flow** — one line: even, one-sided (name the level and sector) or unsettled (pressure swings).
**Wall and uptakes** — the level whose A–D spread moved most, the hottest sector and whether it is the usual one.
**Pressure and permeability** — ΔP, permeability and the swings against usual, one line.
**Action** — up to 2 as ACTION / REASON / MAGNITUDE (for example review the burden distribution toward the hot
sector, check tuyeres on that side, steady the blast); when everything is usual, say what to watch.
""",
    "wall_heat_map": """
**Wall** — one line: where the heat load stands against usual (rows and quadrants that rose or fell).
**Hot spots** — the cells under RISES and up to 3 staves under STAVES, with their change.
**Cooling water** — circuits under COOLING WATER DROPS, else "flows and pressures usual".
**Action** — up to 2 as ACTION / REASON / MAGNITUDE (for example check the circuit or the stave, review peripheral
gas flow on that quadrant); when nothing rose, say what to watch.
""",
    "slag_burden_check": """
**Slag** — one line: basicity and Al₂O₃ against the plant bands and practice, and the direction.
**Burden** — one line: the blend and coke per tonne of ferrous against the week, and any sinter change.
**Link** — one line: whether the slag change follows the burden or sinter change (same direction, same time), or not.
**Action** — up to 2 as ACTION / REASON / MAGNITUDE (flux, blend, or a sample to repeat); else what to watch.
""",
    "fuel_drivers": """
**Fuel gap** — one line: the highest-fuel days against the lowest, split into coke, nut coke and PCI.
**What differed** — up to 4 drivers from DRIVERS with the largest × usual spread; give the coke effect the plant
fact states where there is one.
**Explained** — one line: how much of the coke gap the plant facts account for (EXPLAINED); the rest points to what
these records do not hold (coke and sinter quality, burden distribution, blast moisture) — name it as unmeasured.
**Levers** — up to 2 actions as ACTION / REASON / MAGNITUDE.
""",
    "trial_board": """
**Trial board** — one line: how many trials are on the register's list, how many open facts they would settle, and
how many further tests the facts name without a design.
For each of the first 4 trials on the list: **code — title**: the change, the facts it would settle and why they are
open, the benefit, the design, and whether the day-to-day range under LEVER RANGES already covers the step (then the
routine variation can be read before a planned step).
**Start with** — the trial to run first and why: what it settles, its benefit, and the disruption its design implies.
Use only the trials, facts and benefits listed here; never invent a trial, a title or a number.
""",
}

#: The analyses in the order of the chat's buttons (key, title).
ANALYSES: tuple[tuple[str, str], ...] = (
    ("shift_pulse", "Shift Pulse"),
    ("thermal_watch", "Thermal Watch"),
    ("gas_flow_lens", "Gas Flow Lens"),
    ("wall_heat_map", "Wall Heat Map"),
    ("slag_burden_check", "Slag & Burden Check"),
    ("fuel_drivers", "Fuel Drivers"),
    ("trial_board", "Trial Board"),
)
ANALYSIS_KEYS = frozenset(key for key, _ in ANALYSES)

#: Variables every skill's text may use, filled when it runs.
GENERAL: dict[str, str] = {
    "shift_date": "IST date of the shift the skill reads (YYYY-MM-DD)",
    "shift_label": "Letter of that shift: A 06-14, B 14-22, C 22-06 IST",
    "date": "Today's IST date (YYYY-MM-DD)",
    "time": "The IST time the skill runs (HH:MM)",
}

#: Variables an analysis fills in its note layout.
ANALYSIS: dict[str, dict[str, str]] = {
    "shift_pulse": {
        "shift": "Name of the shift the analysis compares, as the note's heading shows it",
        "status": "'completed', or 'running, first n h of 8'",
    },
}

_VARIABLE = re.compile(r"\{([a-z_][a-z0-9_]*)\}")


def fill(text: str, values: Mapping[str, object]) -> str:
    """``text`` with each ``{name}`` of ``values`` replaced; other braces stay as written."""
    if not text or "{" not in text:
        return text
    return _VARIABLE.sub(lambda m: str(values[m.group(1)]) if m.group(1) in values else m.group(0), text)


def variables_in(text: str) -> list[str]:
    """The ``{name}`` variables ``text`` uses, in order of first use."""
    seen: dict[str, None] = {}
    for match in _VARIABLE.finditer(text or ""):
        seen.setdefault(match.group(1), None)
    return list(seen)


def allowed_variables(analysis: str | None) -> dict[str, str]:
    """The variables a skill with ``analysis`` (None: none) may use, with what each holds."""
    return {**GENERAL, **(ANALYSIS.get(analysis or "", {}))}


_OVERRIDE: ContextVar[str | None] = ContextVar("fm_skill_form", default=None)


@contextmanager
def override(form: str | None) -> Iterator[None]:
    """Run a plant analysis with ``form`` as its note layout (a skill's published body); None keeps the shipped one."""
    token = _OVERRIDE.set(form if form and form.strip() else None)
    try:
        yield
    finally:
        _OVERRIDE.reset(token)


def current_override() -> str | None:
    """The layout ``override`` set for this thread or task, if any."""
    return _OVERRIDE.get()
