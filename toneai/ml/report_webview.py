import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

from toneai.ml.reports import optuna_stats_gen


def run_all_live_reports_dashboard(
    title: str = "ToneAI Final Report Dashboard",
    refresh_seconds: int = 120,
):
    import io
    import pandas as pd
    import streamlit as st
    import plotly.express as px

    from toneai_config import OPTUNA_EMOTION_DB_NAME, OPTUNA_INTENSITY_DB_NAME

    batches = [128, 75, 50, 25, 1]

    st.set_page_config(page_title=title, layout="wide")
    st.title(title)

    @st.cache_resource
    def build_reports():
        return {
            "Emotion Batch Test": {
                "type": "Emotion",
                "stats": optuna_stats_gen(
                    "e",
                    OPTUNA_EMOTION_DB_NAME,
                    batches,
                ),
            },

            "Emotion Class Batch Test": {
                "type": "Emotion",
                "stats": optuna_stats_gen(
                    "e",
                    OPTUNA_EMOTION_DB_NAME,
                    batches,
                    [
                        "neu-joy-tru-fea-sur-sad-dis-ang",
                        "neu-joy-fea-sur-sad-dis-ang-ant",
                        "joy-tru-fea-sur-sad-dis-ang-ant",
                    ],
                    [
                        "!Anticipation",
                        "!Trust",
                        "!Neutral",
                    ],
                ),
            },

            "Intensity Batch Test": {
                "type": "Intensity",
                "stats": optuna_stats_gen(
                    "i",
                    OPTUNA_INTENSITY_DB_NAME,
                    batches,
                ),
            },

            "Intensity Class Batch Test": {
                "type": "Intensity",
                "stats": optuna_stats_gen(
                    "i",
                    OPTUNA_INTENSITY_DB_NAME,
                    batches,
                    [
                        "i1-i2-i3",
                        "ine-i2-i3",
                        "ine-i1-i3",
                        "ine-i1-i2",
                    ],
                    [
                        "!INeutral",
                        "!I1",
                        "!I2",
                        "!I3",
                    ],
                ),
            },
        }

    reports = build_reports()

    @st.cache_data(ttl=refresh_seconds, show_spinner=False)
    def load_report_df(report_name: str, mode: str):
        report_type = reports[report_name]["type"]
        stats = reports[report_name]["stats"]

        df = stats.to_dataframe(mode)

        if not df.empty:
            df.insert(0, "Report Type", report_type)
            df.insert(1, "Report", report_name)

        return df

    @st.cache_data(show_spinner=False)
    def dataframe_to_xlsx(df: pd.DataFrame):
        output = io.BytesIO()

        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="Results")

        return output.getvalue()

    @st.fragment(run_every=f"{refresh_seconds}s")
    def dashboard_body():
        top1, top2, top3 = st.columns([1, 2, 1])

        with top1:
            report_type = st.selectbox(
                "Emotion / Intensity",
                ["Emotion", "Intensity", "All"],
            )

        available_reports = [
            name
            for name, info in reports.items()
            if report_type == "All" or info["type"] == report_type
        ]

        with top2:
            selected_report = st.selectbox(
                "Report / Test",
                ["All selected reports", *available_reports],
            )

        with top3:
            mode = st.radio(
                "Mode",
                ["max", "sum"],
                horizontal=True,
            )

        if selected_report == "All selected reports":
            selected_reports = available_reports
        else:
            selected_reports = [selected_report]

        frames = [
            load_report_df(report_name, mode)
            for report_name in selected_reports
        ]

        frames = [df for df in frames if not df.empty]

        if not frames:
            st.warning("No completed Optuna trials found for the selected report(s).")
            return

        df = pd.concat(frames, ignore_index=True)

        # Remove old Optuna trials that used SGD
        if "Param: optimizer" in df.columns:
            df = df[df["Param: optimizer"].isin(["Adam", "AdamW"])]


        st.caption(f"Auto-refreshing every {refresh_seconds} seconds.")

        # -------------------------
        # Filters
        # -------------------------
        filter1, filter2, filter3 = st.columns(3)

        with filter1:
            model_options = sorted(df["Test Name"].dropna().unique().tolist())

            selected_models = st.multiselect(
                "Model filter",
                model_options,
                default=model_options,
            )

        if selected_models:
            df = df[df["Test Name"].isin(selected_models)]

        with filter2:
            batch_options = sorted(df["Batch Size"].dropna().unique().tolist())

            selected_batches = st.multiselect(
                "Batch size filter",
                batch_options,
                default=batch_options,
            )

        if selected_batches:
            df = df[df["Batch Size"].isin(selected_batches)]

        with filter3:
            study_options = sorted(df["Study"].dropna().unique().tolist())

            selected_studies = st.multiselect(
                "Study / class filter",
                study_options,
                default=study_options,
            )
        
        if selected_studies:
            df = df[df["Study"].isin(selected_studies)]

        if df.empty:
            st.warning("No rows remain after filtering.")
            return
        
        # -------------------------
        # Best result + Optuna details
        # -------------------------
        if mode == "max" and "F1-Score" in df.columns:
            best_row = df.sort_values(
                by=["F1-Score", "Loss"],
                ascending=[False, True],
            ).iloc[0]

            st.subheader("Best Result")

            m1, m2, m3, m4, m5 = st.columns(5)

            m1.metric("Best F1-Score", f"{best_row['F1-Score']:.4f}")
            m2.metric("Best Loss", f"{best_row['Loss']:.4f}")
            m3.metric("Best Model", str(best_row["Test Name"]))
            m4.metric("Best Batch", str(best_row["Batch Size"]))
            m5.metric("Best Optuna Trial", str(best_row["Best Trial"]))

            show_trial_details = st.toggle(
                "Show trial number and Optuna-selected variables",
                value=False,
            )

            if show_trial_details:
                param_cols = [
                    col for col in df.columns
                    if col.startswith("Param: ")
                ]

                detail_cols = [
                    col for col in [
                        "Report Type",
                        "Report",
                        "Batch Size",
                        "Test Name",
                        "Study",
                        "Best Trial",
                        "Loss",
                        "F1-Score",
                        "Test Accuracy",
                        "Test Precision",
                        "Test Recall",
                        "Test AUROC",
                        "Completed Trials",
                    ]
                    if col in df.columns
                ]

                detail_cols += param_cols

                details_df = df[detail_cols].sort_values(
                    by=["F1-Score", "Loss"],
                    ascending=[False, True],
                )
                                
                trial_numbers = sorted(details_df["Best Trial"].dropna().unique().tolist())

                selected_trials = st.multiselect(
                    "Filter by best trial number",
                    trial_numbers,
                    default=[],
                )

                if selected_trials:
                    details_df = details_df[details_df["Best Trial"].isin(selected_trials)]
                
                trial_search = st.text_input(
                    "Search trial details",
                    placeholder="Search model, study, optimizer, lr, batch size...",
                )

                if trial_search.strip():
                    search_text = trial_search.strip().lower()

                    details_df = details_df[
                        details_df.astype(str)
                        .apply(
                            lambda row: row.str.lower().str.contains(
                                search_text,
                                na=False,
                                regex=False,
                            ).any(),
                            axis=1,
                        )
                    ]


                st.dataframe(
                    details_df,
                    use_container_width=True,
                    hide_index=True,
                )

        # -------------------------
        # Table sorting
        # -------------------------
        st.subheader("Results Table")

        param_cols = [
            col for col in df.columns
            if col.startswith("Param: ")
        ]

        result_cols = [
            col for col in df.columns
            if col not in param_cols
        ]

        df_results = df[result_cols]

        sort_cols = list(df_results.columns)
        if "F1-Score" in sort_cols:
            default_sort = "F1-Score"
        elif "Total Trials" in sort_cols:
            default_sort = "Total Trials"
        elif "Test Name" in sort_cols:
            default_sort = "Test Name"
        else:
            default_sort = sort_cols[0]

        sort1, sort2 = st.columns([2, 1])

        with sort1:
            sort_by = st.selectbox(
                "Sort table by",
                sort_cols,
                index=sort_cols.index(default_sort),
            )

        with sort2:
            descending = st.toggle("Descending", value=True)

        df_display = df_results.sort_values(
            by=sort_by,
            ascending=not descending,
        )

        st.dataframe(
            df_display,
            use_container_width=True,
            hide_index=True,
        )

        dl1, dl2 = st.columns(2)

        with dl1:
            st.download_button(
                "Download table as CSV",
                df_display.to_csv(index=False).encode("utf-8"),
                file_name="toneai_report_results.csv",
                mime="text/csv",
            )

        with dl2:
            st.download_button(
                "Download table as XLSX",
                dataframe_to_xlsx(df_display),
                file_name="toneai_report_results.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )

        # -------------------------
        # Bar graph by model
        # -------------------------
        st.subheader("Graph by Model")

        numeric_cols = [
            col
            for col in df.columns
            if pd.api.types.is_numeric_dtype(df[col])
        ]

        preferred_cols = [
            "F1-Score",
            "Loss",
            "Test Accuracy",
            "Test Precision",
            "Test Recall",
            "Test AUROC",
            "Completed Trials",
            "Total Trials",
            "Best Trial",
            "Batch Size",
        ]

        metric_options = [
            col for col in preferred_cols
            if col in numeric_cols
        ]

        metric_options += [
            col for col in numeric_cols
            if col not in metric_options
        ]

        if not metric_options:
            st.warning("No numeric graph variables found.")
            return

        graph1, graph2, graph3 = st.columns(3)

        with graph1:
            graph_metric = st.selectbox(
                "Graph variable",
                metric_options,
            )

        with graph2:
            color_by = st.selectbox(
                "Group/color by",
                ["Study", "Batch Size", "Report", "Test Name", "Report Type", "None"],
            )

        with graph3:
            sort_mode = st.selectbox(
                "Graph sort",
                ["Best to worst", "Worst to best"],
            )

        lower_is_better = graph_metric == "Loss"

        if sort_mode == "Best to worst":
            ascending = lower_is_better
        else:
            ascending = not lower_is_better

        if lower_is_better:
            agg_func = "min"
        else:
            agg_func = "max"

        group_cols = ["Test Name"]

        if color_by != "None" and color_by not in group_cols:
            group_cols.append(color_by)

        graph_df = (
            df.groupby(group_cols, dropna=False)[graph_metric]
            .agg(agg_func)
            .reset_index()
        )

        model_order = (
            graph_df.groupby("Test Name")[graph_metric]
            .agg(agg_func)
            .sort_values(ascending=ascending)
            .index
            .tolist()
        )

        graph_df["Test Name"] = pd.Categorical(
            graph_df["Test Name"],
            categories=model_order,
            ordered=True,
        )

        graph_df = graph_df.sort_values(
            by=["Test Name", graph_metric],
            ascending=[True, ascending],
        )

        if color_by != "None":
            graph_df[color_by] = graph_df[color_by].astype(str)

        color_sequence = px.colors.qualitative.Set2

        def build_model_bar_graph(export: bool = False):
            fig = px.bar(
                graph_df,
                x="Test Name",
                y=graph_metric,
                color=None if color_by == "None" else color_by,
                color_discrete_sequence=color_sequence,
                barmode="group",
                text=graph_metric,
                title=f"{agg_func.title()} {graph_metric} by Model",
                template="plotly_white" if export else None,
            )

            fig.update_traces(
                texttemplate="%{text:.4f}",
                textposition="outside",
            )

            fig.update_layout(
                xaxis_title="Model",
                yaxis_title=graph_metric,
                xaxis={
                    "categoryorder": "array",
                    "categoryarray": model_order,
                },
                height=650,
                legend_title_text=color_by if color_by != "None" else "",
            )

            if export:
                fig.update_layout(
                    paper_bgcolor="white",
                    plot_bgcolor="white",
                    font=dict(color="black"),
                )

                fig.update_xaxes(
                    color="black",
                    gridcolor="lightgray",
                    linecolor="black",
                )

                fig.update_yaxes(
                    color="black",
                    gridcolor="lightgray",
                    linecolor="black",
                )

            return fig

        fig_display = build_model_bar_graph(export=False)

        plot_config = {
            "displaylogo": False,
            "toImageButtonOptions": {
                "format": "png",
                "filename": "toneai_model_graph",
                "height": 900,
                "width": 1600,
                "scale": 2,
            },
        }

        st.plotly_chart(
            fig_display,
            use_container_width=True,
            config=plot_config,
            theme="streamlit",
        )

        try:
            fig_export = build_model_bar_graph(export=True)

            png_bytes = fig_export.to_image(
                format="png",
                width=1600,
                height=900,
                scale=2,
            )

            st.download_button(
                "Download graph as PNG",
                png_bytes,
                file_name="toneai_model_graph.png",
                mime="image/png",
            )

        except Exception:
            st.info(
                "PNG export button needs Kaleido. Run: pip install kaleido. "
                "You can also use the camera icon in the graph toolbar."
            )

    dashboard_body()
 
 
run_all_live_reports_dashboard(
    title="ToneAI Final Report Dashboard",
    refresh_seconds=120,
)