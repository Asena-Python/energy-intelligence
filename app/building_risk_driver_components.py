"""Building-level risk driver visualization components."""

import streamlit as st

from app.risk_driver_service import (
    get_building_driver_breakdown,
)

from app.risk_driver_charts import (
    create_building_risk_contribution_chart,
    create_building_risk_share_chart,
)

from app.chart_config import PLOTLY_CONFIG


def render_building_risk_driver_analysis(inventory, detail):
    """Render risk drivers for the selected building."""

    building_id = detail["building_id"]
    assessment = detail["assessment"]

    st.header("Building Risk Drivers")

    st.caption(
        f"{building_id} | Historical risk indicator analysis"
    )

    drivers = get_building_driver_breakdown(
        inventory,
        building_id,
    )

    if len(drivers) != 7:

        raise ValueError(
            "Expected seven risk indicators."
        )

    if not drivers["building_id"].eq(building_id).all():

        raise ValueError(
            "Risk driver building context mismatch."
        )

    score_available = assessment["risk_score_available"]

    ranked_drivers = drivers.loc[
        drivers["driver_rank"].notna()
    ].sort_values("driver_rank")

    top_drivers = ranked_drivers.head(3)

    # ========================================================
    # RISK DRIVER OVERVIEW
    # ========================================================

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Risk Indicators",
        len(drivers),
    )

    col2.metric(
        "Available Risk Indicators",
        f'{assessment["available_risk_indicator_count"]}/7',
    )

    col3.metric(
        "Ranked Risk Drivers",
        len(ranked_drivers) if score_available else "N/A",
    )

    # ========================================================
    # PRIMARY RISK DRIVERS
    # ========================================================

    st.subheader("Main Risk Drivers")

    if not score_available:

        st.warning(
            "Risk driver contributions cannot be ranked "
            "because the composite risk score is unavailable."
        )

    elif top_drivers.empty:

        st.info(
            "No positive risk contributions were identified."
        )

    else:

        for _, driver in top_drivers.iterrows():

            with st.container(border=True):

                rank = int(driver["driver_rank"])

                st.markdown(
                    f'**#{rank} — {driver["risk_driver"]}**'
                )

                st.caption(driver["risk_group"])

                col1, col2 = st.columns(2)

                col1.metric(
                    "Risk Contribution",
                    f'{driver["risk_contribution"]:.2f} pts',
                )

                col2.metric(
                    "Contribution Share",
                    f'{driver["contribution_share_pct"]:.2f}%',
                )

                st.progress(
                    float(
                        driver["contribution_share_pct"]
                    ) / 100,
                )

    # ========================================================
    # RISK DRIVER VISUALIZATIONS
    # ========================================================

    st.divider()

    contribution_tab, share_tab, table_tab = st.tabs([
        "Risk Contributions",
        "Contribution Shares",
        "Detailed Indicators",
    ])

    chart_status = {
        "contribution": False,
        "share": False,
    }

    with contribution_tab:

        if score_available:

            figure = create_building_risk_contribution_chart(
                inventory,
                building_id,
            )

            if figure is not None:

                st.plotly_chart(
                    figure,
                    config=PLOTLY_CONFIG,
                    width="stretch",
                    key="building_detail_risk_contributions",
                )

                chart_status["contribution"] = True

            else:

                st.info(
                    "Risk contribution chart is unavailable."
                )

        else:

            st.info(
                "A composite risk score is required "
                "to display weighted contributions."
            )

    with share_tab:

        if score_available:

            figure = create_building_risk_share_chart(
                inventory,
                building_id,
            )

            if figure is not None:

                st.plotly_chart(
                    figure,
                    config=PLOTLY_CONFIG,
                    width="stretch",
                    key="building_detail_risk_shares",
                )

                chart_status["share"] = True

            else:

                st.info(
                    "Risk contribution shares are unavailable."
                )

        else:

            st.info(
                "Contribution shares are unavailable "
                "for unscored buildings."
            )

    with table_tab:

        st.subheader("Detailed Risk Indicators")

        columns = [
            "risk_driver",
            "risk_group",
            "raw_value",
            "unit",
            "normalized_score",
            "base_weight_pct",
            "effective_weight_pct",
            "risk_contribution",
            "contribution_share_pct",
            "driver_rank",
            "indicator_status",
        ]

        display_data = drivers[columns].copy()

        st.dataframe(
            display_data,
            hide_index=True,
            width="stretch",
            column_config={
                "risk_driver": "Risk Indicator",
                "risk_group": "Risk Group",
                "raw_value": st.column_config.NumberColumn(
                    "Observed Value",
                    format="%.2f",
                ),
                "unit": "Unit",
                "normalized_score": st.column_config.NumberColumn(
                    "Normalized Score",
                    format="%.2f",
                ),
                "base_weight_pct": st.column_config.NumberColumn(
                    "Base Weight (%)",
                    format="%.2f",
                ),
                "effective_weight_pct": st.column_config.NumberColumn(
                    "Effective Weight (%)",
                    format="%.2f",
                ),
                "risk_contribution": st.column_config.NumberColumn(
                    "Contribution (pts)",
                    format="%.2f",
                ),
                "contribution_share_pct": st.column_config.NumberColumn(
                    "Contribution Share (%)",
                    format="%.2f",
                ),
                "driver_rank": "Driver Rank",
                "indicator_status": "Indicator Status",
            },
        )

        st.caption(
            "Missing indicators and unavailable contributions "
            "are preserved as missing values."
        )

    st.caption(
        "Risk drivers explain the historical composite "
        "inspection risk score."
    )

    st.caption(
        "Risk contributions do not establish confirmed faults, "
        "causal relationships or guaranteed energy savings."
    )

    return {
        "building_id": building_id,
        "risk_score_available": score_available,
        "drivers": drivers,
        "top_drivers": top_drivers,
        "indicator_count": len(drivers),
        "ranked_driver_count": len(ranked_drivers),
        "chart_status": chart_status,
        "assessment_scope": "Historical Risk Assessment",
    }
