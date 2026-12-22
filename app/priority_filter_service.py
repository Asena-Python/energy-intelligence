"""Local inspection priority filtering services."""

from app.priority_service import (
    validate_priority_inventory,
    PRIORITY_LEVELS,
)


PRIORITY_FILTER_PRESETS = {
    "All Priorities": tuple(PRIORITY_LEVELS),
    "Priority Inspection": (
        "Critical",
        "High",
    ),
    "Data Review": (
        "Insufficient Data",
        "Not Evaluated",
    ),
}


def get_priority_filter_presets():
    """Return independent priority filter presets."""

    return {
        name: list(priorities)
        for name, priorities
        in PRIORITY_FILTER_PRESETS.items()
    }


def normalize_selected_priorities(selected_priorities):
    """Validate and normalize selected priority categories."""

    if selected_priorities is None:
        return list(PRIORITY_LEVELS)

    if not isinstance(
        selected_priorities,
        (list, tuple, set)
    ):
        raise TypeError(
            "Selected priorities must be a list, tuple or set."
        )

    if any(
        not isinstance(priority, str)
        for priority in selected_priorities
    ):
        raise ValueError(
            "Priority categories must be strings."
        )

    selected = set(selected_priorities)

    unknown = selected - set(PRIORITY_LEVELS)

    if unknown:
        raise ValueError(
            f"Unknown priority categories: {sorted(unknown)}"
        )

    return [
        priority
        for priority in PRIORITY_LEVELS
        if priority in selected
    ]


def filter_inventory_by_priority(
    inventory,
    selected_priorities=None,
):
    """Filter buildings without recalculating scores or ranks."""

    data = validate_priority_inventory(inventory)

    priorities = normalize_selected_priorities(
        selected_priorities
    )

    filtered = data.loc[
        data["inspection_priority"].isin(priorities)
    ].copy()

    return filtered.reset_index(drop=True)


def calculate_priority_filter_summary(
    inventory,
    selected_priorities=None,
):
    """Summarize local filtering against the selected portfolio."""

    priorities = normalize_selected_priorities(
        selected_priorities
    )

    filtered = filter_inventory_by_priority(
        inventory,
        priorities
    )

    total = len(inventory)
    matching = len(filtered)

    scored = int(
        filtered["composite_risk_score"].notna().sum()
    )

    priority_count = int(
        filtered["priority_inspection_flag"].sum()
    )

    counts = filtered[
        "inspection_priority"
    ].value_counts()

    return {
        "selected_priorities": priorities,
        "portfolio_buildings": total,
        "matching_buildings": matching,
        "excluded_buildings": total - matching,
        "matching_scored_buildings": scored,
        "matching_unscored_buildings": matching - scored,
        "matching_priority_inspection_buildings": (
            priority_count
        ),
        "matching_data_review_buildings": int(
            filtered["data_review_required"].sum()
        ),
        "matching_share_pct": (
            matching / total * 100
            if total
            else None
        ),
        "all_priorities_selected": (
            priorities == list(PRIORITY_LEVELS)
        ),
        "filter_active": (
            priorities != list(PRIORITY_LEVELS)
        ),
        "priority_counts": {
            priority: int(counts.get(priority, 0))
            for priority in PRIORITY_LEVELS
        },
    }
