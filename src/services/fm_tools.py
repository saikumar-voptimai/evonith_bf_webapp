"""The FurnaceMind agent's tools as skills and scheduled jobs offer them (``services.fm_skills``,
``services.fm_tasks``): name, label, group of the forms, and whether a skill turn may use it (plant data only,
``agents.furnacemind.skill_guard.SKILL_TOOLS``; a test keeps the two equal, and the names equal to
``agents.furnace_tools.get_openai_tool_schemas``)."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ToolOption(BaseModel):
    name: str = Field(..., description="Tool name of the agent")
    label: str
    group: str = Field(..., description="Group of the run form")
    description: str
    skill_turn: bool = Field(..., description="A quick skill's turn may use it (plant data only)")


#: The agent's tools as a task offers them (``agents.furnace_tools.get_openai_tool_schemas`` names; a test keeps the
#: two equal), in the run form's order.
TOOLS: tuple[ToolOption, ...] = tuple(
    ToolOption(name=n, label=lb, group=g, description=d, skill_turn=s)
    for n, lb, g, d, s in (
        (
            "fetch_ml_data",
            "Hourly plant dataset",
            "Plant data",
            "Hourly process, charge and laboratory values over a period.",
            True,
        ),
        (
            "fetch_online_data",
            "Live process data",
            "Plant data",
            "The furnace's sensors from the process historian, up to 90 days.",
            True,
        ),
        (
            "fetch_offline_data",
            "Laboratory and reports",
            "Plant data",
            "Hot metal and slag, charge, raw-material chemistry and the daily production report.",
            True,
        ),
        ("load_static_shift_data", "One shift", "Plant data", "The hourly dataset of one 8-hour shift.", True),
        ("merge_furnace_data", "Merge datasets", "Plant data", "Aligns live and laboratory data on time.", True),
        ("concat_datasets", "Join periods", "Plant data", "Joins datasets of consecutive periods.", True),
        ("execute_python_plot", "Charts", "Charts", "Draws a chart of a fetched dataset.", True),
        ("render_heatload_plot", "Heat-load chart", "Charts", "The standard chart of the stave heat loads.", True),
        ("show_skill_chart", "Skill chart", "Charts", "Shows the chart a quick skill prepared.", True),
        (
            "lookup_plant_facts",
            "Plant fact register",
            "Knowledge",
            "Responses, bands and assumptions of the plant's fact register.",
            True,
        ),
        (
            "search_knowledge_docs",
            "Plant documents",
            "Knowledge",
            "Searches the operating documents uploaded to FurnaceMind.",
            True,
        ),
        ("search_shift_history", "Shift history", "Knowledge", "Searches the summaries of earlier shifts.", False),
        (
            "get_twin_snapshot",
            "Digital twin now",
            "Digital twin",
            "The newest hourly twin window: coke burnt and modelled, shaft efficiency.",
            False,
        ),
        ("get_twin_series", "Digital twin history", "Digital twin", "The twin's windows over a period.", False),
        (
            "get_transit",
            "Burden in the furnace",
            "Digital twin",
            "Descent times and the charges on their way to the raceways.",
            False,
        ),
        (
            "get_optimiser_result",
            "Optimiser plan",
            "Digital twin",
            "The newest Blend & Fuel Optimiser plan against today's blend.",
            False,
        ),
    )
)
TOOL_NAMES = frozenset(t.name for t in TOOLS)
_TOOL_LABELS = {t.name: t.label for t in TOOLS}
#: Tools of a new task: the plant data, charts and knowledge (no digital twin).
DEFAULT_TOOLS: tuple[str, ...] = tuple(t.name for t in TOOLS if t.skill_turn)
TOOL_LABELS = _TOOL_LABELS


def ordered(names: object) -> list[str]:
    """``names`` without repeats, in the forms' order (unknown names raise ``ValueError``)."""
    values = list(names)  # type: ignore[call-overload]
    unknown = sorted(set(values) - TOOL_NAMES)
    if unknown:
        raise ValueError(f"unknown tools: {', '.join(unknown)}")
    order = {t.name: i for i, t in enumerate(TOOLS)}
    return sorted(set(values), key=order.__getitem__)
