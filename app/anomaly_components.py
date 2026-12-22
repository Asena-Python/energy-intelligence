import streamlit as st

from app.anomaly_charts import (
    create_anomaly_consumption_chart
)

from app.residual_charts import (
    create_residual_threshold_chart
)

from app.severity_charts import (
    create_severity_distribution_chart
)

from app.event_charts import (
    create_anomaly_event_timeline
)

from app.chart_config import PLOTLY_CONFIG, apply_chart_style




# ========================================================
# ANOMALY VISUALIZATION COMPONENTS
# ========================================================

def render_anomaly_visualizations(
    hourly_data,
    events
):
    """Render anomaly visualization components."""

    if hourly_data.empty:
        st.info(
            "No evaluated hourly records are available "
            "for the selected filters."
        )
        return

    evaluated_buildings = (
        hourly_data["building_id"].nunique()
    )

    # ========================================================
    # SEVERITY DISTRIBUTION
    # ========================================================


    st.caption(
        "Explore the distribution of evaluated hourly "
        "records across anomaly severity levels."
    )

    try:

        severity_fig = (
            create_severity_distribution_chart(
                hourly_data
            )
        )

        severity_fig.update_traces(
            texttemplate="%{percent:.2%}",
            textposition="auto",
            insidetextfont=dict(
                color="#FFFFFF",
                size=13
            ),
            outsidetextfont=dict(
                color="#F1F5F9",
                size=13
            )
        )

        severity_fig.update_layout(
            title_text=None,
            legend_itemclick=False,
            legend_itemdoubleclick=False,
            margin=dict(
                l=40, r=40, t=30, b=60
            )
        )

        apply_chart_style(severity_fig)
        st.plotly_chart(
            severity_fig,
            width="stretch",
            key="anomaly_severity_distribution",
            theme=None,
            config=PLOTLY_CONFIG
        )

        st.caption(
            "Percentages are calculated from evaluated "
            "hourly records. High and Critical records "
            "are classified as anomaly candidates."
        )

    except Exception as exc:

        st.warning(
            f"Severity visualization unavailable: {exc}"
        )

    st.divider()

    # ========================================================
    # BUILDING-LEVEL TIME SERIES
    # ========================================================

    st.subheader("Building Consumption Anomalies")

    if evaluated_buildings == 1:

        building_id = str(
            hourly_data["building_id"].iloc[0]
        )

        st.caption(
            f"Evaluated building: {building_id}"
        )

        try:

            consumption_fig = (
                create_anomaly_consumption_chart(
                    hourly_data
                )
            )

            marker_sizes = {
                "Warning": 6,
                "High": 7,
                "Critical": 8
            }

            for trace in consumption_fig.data:

                if trace.name in marker_sizes:

                    trace.update(
                        marker=dict(
                            size=marker_sizes[trace.name],
                            opacity=0.75
                        )
                    )

            consumption_fig.update_layout(
                title_text=None,
                margin=dict(
                    l=60, r=30, t=65, b=50
                )
            )

            apply_chart_style(consumption_fig)
            st.plotly_chart(
                consumption_fig,
                width="stretch",
                key="anomaly_consumption_chart",
                theme=None,
                config=PLOTLY_CONFIG
            )

            st.caption(
                "Colored markers identify Warning, High "
                "and Critical deviations. Missing hourly "
                "records are preserved as gaps."
            )

        except Exception as exc:

            st.warning(
                f"Consumption visualization unavailable: "
                f"{exc}"
            )

        st.divider()

        # ====================================================
        # RESIDUAL AND THRESHOLD VISUALIZATION
        # ====================================================

        st.subheader("Residual & Anomaly Thresholds")

        st.caption(
            "Compare signed consumption residuals with "
            "the calibrated anomaly thresholds."
        )

        try:

            residual_fig = (
                create_residual_threshold_chart(
                    hourly_data
                )
            )

            for trace in residual_fig.data:

                if trace.name in marker_sizes:

                    trace.update(
                        marker=dict(
                            size=marker_sizes[trace.name],
                            opacity=0.75
                        )
                    )

            residual_fig.update_layout(
                title_text=None,
                margin=dict(
                    l=60, r=30, t=85, b=50
                )
            )

            apply_chart_style(residual_fig)
            st.plotly_chart(
                residual_fig,
                width="stretch",
                key="anomaly_residual_threshold_chart",
                theme=None,
                config=PLOTLY_CONFIG
            )

            st.caption(
                "Positive residuals indicate consumption "
                "above the prediction. Negative residuals "
                "indicate consumption below the prediction."
            )

            with st.expander(
                "Anomaly Threshold Methodology"
            ):

                st.markdown(
                    """
                    - **Residual:** Actual minus predicted
                      electricity consumption.
                    - **Normal:** Absolute residual is at
                      or below the Warning threshold.
                    - **Warning:** Absolute residual exceeds
                      Warning but not High.
                    - **High:** Absolute residual exceeds
                      High but not Critical.
                    - **Critical:** Absolute residual exceeds
                      the Critical threshold.
                    - Thresholds were calibrated using
                      historical validation residuals.
                    - Thresholds are statistical references,
                      not electrical safety limits.
                    """
                )

        except Exception as exc:

            st.warning(
                f"Residual visualization unavailable: "
                f"{exc}"
            )

    else:

        st.info(
            "Select a single building using the sidebar "
            "filters to explore hourly consumption "
            "anomalies and calibrated residual thresholds."
        )

    st.divider()

    # ========================================================
    # ANOMALY EVENT TIMELINE
    # ========================================================

    st.subheader("Anomaly Event Timeline")

    st.caption(
        "Explore the duration, severity and timing of "
        "detected anomaly events."
    )

    if events.empty:

        st.info(
            "No High or Critical anomaly events were "
            "detected for the selected filters."
        )

    else:

        try:

            timeline_fig = (
                create_anomaly_event_timeline(
                    events,
                    max_events=30
                )
            )

            original_labels = list(
                timeline_fig.layout.yaxis.categoryarray
            )

            compact_labels = []

            for label in original_labels:

                building, event_id = label.split(
                    " | ", 1
                )

                if evaluated_buildings == 1:

                    compact_label = event_id

                else:

                    building_name = building.split(
                        "_", 1
                    )[-1]

                    compact_label = (
                        f"{building_name} | {event_id}"
                    )

                compact_labels.append(compact_label)

            timeline_fig.update_yaxes(
                tickmode="array",
                tickvals=original_labels,
                ticktext=compact_labels,
                tickfont=dict(size=11)
            )

            timeline_fig.update_layout(
                title_text=None,
                margin=dict(
                    l=50, r=30, t=65, b=50
                )
            )

            apply_chart_style(timeline_fig)
            st.plotly_chart(
                timeline_fig,
                width="stretch",
                key="anomaly_event_timeline",
                theme=None,
                config=PLOTLY_CONFIG
            )

            metadata = timeline_fig.layout.meta

            displayed_events = (
                metadata["displayed_events"]
            )

            total_events = (
                metadata["total_events"]
            )

            st.caption(
                f"Displaying {displayed_events:,} of "
                f"{total_events:,} detected events."
            )

            if metadata["omitted_events"] > 0:

                st.info(
                    "Timeline events are prioritized by "
                    "severity, duration and cumulative "
                    "absolute deviation. All events remain "
                    "included in the underlying KPI "
                    "calculations."
                )

            st.caption(
                "Events overlapping the selected period "
                "retain their original start times and "
                "durations."
            )

        except Exception as exc:

            st.warning(
                f"Event timeline unavailable: {exc}"
            )

    st.divider()

    st.caption(
        "Detected anomalies represent statistical "
        "consumption deviations, not confirmed equipment "
        "failures. Absolute deviation does not directly "
        "represent energy loss or achievable savings."
    )