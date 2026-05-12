import shutil
from pathlib import Path
from typing import List, Literal
import numpy as np
import optuna
from tabulate import tabulate
from toneai_config import EMOTION_LABELS, INTENSITY_LABELS
from toneai_config import SIMPLE_CNN_LAB_PATH, CNN_LAB_PATH, RNN_LAB_PATH, FNN_LAB_PATH, GRU_LAB_PATH, LSTM_LAB_PATH, ATTENTION_LAB_PATH, YAMNET_LAB_PATH
from toneai.ml.loader import ToneAIDataManger
from toneai.ml.metrics import print_confusion_matrix



class LabResult:
    """Lab Result for use in OptunaStats
    
    Args:
        - db_name (str): Name of the database that will be reviewed in OptunaStats object (EXCLUDE `.db` IN NAME).
        - study_name (str): Name of the study that will be reviewed in OptunaStats object.
        - print_name (str): Name you would like to show while printed in OptunaStats functions object.
    
    """
    
    def __init__(self, db_name: str, study_name: str, batch_size: int, print_name: str, db_path: Path = None, class_name: str = None):
        self.db_name = db_name
        self.study_name = study_name
        self.print_name = print_name
        self.batch_size = batch_size
        self.db_path = db_path
        self.class_name = class_name
    
    def __str__(self):
        return f"LabResult: (db_name='{self.db_name}', study_name='{self.study_name}', print_name='{self.print_name}')"
    
    def __repr__(self):
        return self.__str__()



class OptunaStats:
    """Optuna Statistics Inspector
    
    Used to inspect a (list of) given db(s). Will print top scores and the max score. Also has option to print the
    confusion matricies of the top score of the given studies as well.
    
    Args:
        - lab_dir (Path): The path of all the given studies to be inspected.
        - studies (List[LabResult]): List of all the studies (and corresponding data) needed to inspect each optuna SQLite db file.
        - precision (str): The value that will determine the perciseness of the loss and F1-Score values.
    
    """
        
    def __init__(self, test_type: Literal['emotion', 'emo', 'e', 'intensity', 'inten' , 'i'], studies: List[LabResult], lab_dir: Path = None, precision:int = 4, class_col: bool = False):
        self._test_type = test_type
        self._studies = studies
        self._lab_dir = lab_dir
        self._precision = precision
        self._class_col = class_col
    
    def set_lab_dir(self, new_lab_dir: Path):
        """Set Lab Directory for OptunaStats object
        Args:
            - new_lab_dir (Path): path to stats dir of default SQLite db file(s) for this OptunaStats object.
        
        """
        self._lab_dir = new_lab_dir
    
    def set_studies(self, new_studies: List[LabResult]):
        """Set Studies for OptunaStats object
        Args:
            - new_studies (List[LabResult]): List of all the studies (and corresponding data) needed to inspect each optuna SQLite db file.
        
        """
        self._studies = new_studies
    
    def set_precision(self, new_precision: int):
        """Set Precision for OptunaStats object
        Args:
            - new_precision (int): The value that will determine the perciseness of the loss and F1-Score values.
        
        """
        self._precision = new_precision
    
    def _section_div(self, header=None, ch="="):
        """Acts as either the header or the divider between each inspected study."""
        width = shutil.get_terminal_size(fallback=(100, 24)).columns
        width = max(1, width)

        # helper so multi-char separators still work and fit exactly
        def _fill(n):
            if n <= 0:
                return ""
            return (ch * ((n // len(ch)) + 1))[:n]

        if not header:
            return _fill(width)

        text = f" {header} "
        if len(text) >= width:
            return text[:width]

        right = width - len(text)

        return f"{text}{_fill(right)}"
        
    def _prep_study(self, study: LabResult, verbose: bool):
        """Spinup for loading the study to reduce redundency."""
        if study.db_path != None:
            db_path = study.db_path / f"{study.db_name}.db"
        elif self._lab_dir != None:
            db_path = self._lab_dir / f"{study.db_name}.db"
        else:
            raise ValueError(f"Both self._lab_dir and study.db_path for {study}, are blank! please be sure to have at least one point to a optuna db file.")
            
        try:
            return optuna.load_study(
                study_name=study.study_name,
                storage=f"sqlite:///{db_path.resolve().as_posix()}",
            )
        except Exception:
            if verbose:
                print(f"[!]Study could not be found for: {study.study_name} || {study.print_name} || {study.db_path} || {study.db_name}.\n   Removing this item!")
            self._studies.remove(study)
            raise Exception
        
    def print_all(self, mode: Literal['max', 'sum'] = '', cm_enabled = True, title: str = None, verbose: bool = False):
        """Print the results of all object present studies
        
        Args:
            - max (bool): Only gets the best trials and cm if present 
            - title (str): Is the Title of a given print segment (EX: `CNN Max Scores` & `All CNN Test Scores`)
        """
        
        if title:
            if self._test_type in ['e', 'emotion']:
                print(self._section_div(header=f'Title: (EMOTION) {title}'.upper()))
            elif self._test_type in ['i', 'intensity']:
                print(self._section_div(header=f'Title: (INTENSITY) {title}'.upper()))
        else:
            print(self._section_div())
        if self._studies == None:
            raise ValueError(f"The _studies = {self._studies}, please ensure that it has a value before printing!")
        
        data: list[list[str]] = []
        headers: str
        
        
        if mode == 'max':
            if self._class_col: 
                headers = ["Batch Size", "Test Name", "Best Trial", "Study", "Loss", "F1-Score", "Test Accuracy", "Test Percison", "Test Recall", "Test AUROC"]
            else:
                headers = ["Batch Size", "Test Name", "Best Trial", "Loss", "F1-Score", "Test Accuracy", "Test Percison", "Test Recall", "Test AUROC"]
        elif mode == 'sum':
            if self._class_col: 
                headers = ["Batch Size", "Test Name (F1 > x)", "Study", "Total Trials", ">0.3", ">0.4", ">0.5", ">0.6", ">0.7", ">0.8", ">0.9"]
            else:
                headers = ["Batch Size", "Test Name (F1 > x)", "Total Trials", ">0.3", ">0.4", ">0.5", ">0.6", ">0.7", ">0.8", ">0.9"]
        
        
        for i, study in enumerate(self._studies):
            is_last = (i == len(self._studies) - 1)
            try:
                optuna_study = self._prep_study(study, verbose)
            except Exception:
                continue
            complete_trials = [t for t in optuna_study.trials if t.state == optuna.trial.TrialState.COMPLETE and t.values is not None]
            total = len(complete_trials)


            if mode == 'max':
                max_data = []
                max_data.append(f"{study.batch_size}")
                max_data.append(f"{study.print_name}")
                
                if self._class_col:
                    if study.class_name:
                        max_data.append(f"{study.class_name}")
                    else: 
                        max_data.append(f"{study.study_name}")
                
                if not complete_trials:
                    if verbose:
                        print(f"[!] No completed trials found for: {study.study_name} || {study.print_name}")
                    continue

                # Max F1 score (values[1]); tie-breaker = lower avg_loss (values[0])
                best_f1_trial = max(complete_trials, key=lambda t: (t.values[1], -t.values[0]))

                loss, f1_score = best_f1_trial.values
                precision = f"8.{self._precision}f"
                
                max_data.append(f"{best_f1_trial.number:2}")
                max_data.append(f"{loss:{precision}}")
                max_data.append(f"{f1_score:{precision}}")

                if cm_enabled:
                    cm_list = best_f1_trial.user_attrs.get("test_cm")
                    if (self._test_type in {'emotion', 'emo', 'e'}):
                        labels = best_f1_trial.user_attrs.get("cm_labels", EMOTION_LABELS)
                    elif (self._test_type in {'intensity', 'inten' , 'i'}):
                        labels = best_f1_trial.user_attrs.get("cm_labels", INTENSITY_LABELS)
                    else:
                        raise TypeError(f"Unsupported type: {self._test_type}")        
                    
                test_accuracy = best_f1_trial.user_attrs.get("test_accuracy")
                test_precision = best_f1_trial.user_attrs.get("test_precision")
                test_recall = best_f1_trial.user_attrs.get("test_recall")
                test_auroc = best_f1_trial.user_attrs.get("test_auroc")
                
                if test_accuracy is not None:
                    max_data.append(f"{test_accuracy:{precision}}")
                if test_precision is not None:
                    max_data.append(f"{test_precision:{precision}}")
                if test_recall is not None:
                    max_data.append(f"{test_recall:{precision}}")
                if test_auroc is not None:
                    max_data.append(f"{test_auroc:{precision}}")
                
                if cm_enabled:
                    if cm_list is not None:
                        cm_list = np.asarray(cm_list)
                        print_confusion_matrix(cm_list, labels)
                    else:
                        if verbose:
                            print("[!] No stored confusion matrix for this trial (missing user_attr: test_cm)")
                
                data.append(max_data)
                
                # self._print_optuna_maxscore(optuna_study, study.print_name, cm_enabled = cm_enabled, is_last=is_last)
            
            
            elif mode == 'sum':
                # print(self._section_div(header=f"Test Name: {study.print_name}:", ch=' '))
                sum_data = []
                sum_data.append(f"{study.batch_size}")
                sum_data.append(f"{study.print_name}")
                
                if self._class_col:
                    if study.class_name:
                        sum_data.append(f"{study.class_name}")
                    else:
                        sum_data.append(f"{study.study_name}")
                
                if not complete_trials:
                    if verbose:
                        print(f"[!] No completed trials found for: {study.study_name} || {study.print_name}")
                    continue
                
                f1_scores = [t.values[1] for t in complete_trials]
                total = len(complete_trials)
                
                sum_data.append(f"{total}")
                
                for i in np.arange(0.3, 1, 0.1):
                    sum_data.append(f"{sum(1 for f in f1_scores if f > round(i, 1)):3d}" if total > 0 else f"Number of Trials with F1 > {round(i, 1)}:   0 |   0%")
                
                data.append(sum_data)
                
                # self._print_optuna_trials(optuna_study, is_last=is_last)
            
            
            else:
                self._print_optuna_score(optuna_study, study.print_name, is_last=is_last)

        
        print(tabulate(data, headers=headers, tablefmt="grid"))
        print(self._section_div(header = '(END) '))
        print('')
        
    #  Functions for live interface report stat viewing with m ore interaction
    def _load_study_safely(self, study: LabResult):
        """Load an Optuna study without mutating self._studies."""
        if study.db_path is not None:
            db_path = study.db_path / f"{study.db_name}.db"
        elif self._lab_dir is not None:
            db_path = self._lab_dir / f"{study.db_name}.db"
        else:
            return None

        try:
            return optuna.load_study(
                study_name=study.study_name,
                storage=f"sqlite:///{db_path.resolve().as_posix()}",
            )
        except Exception:
            return None


    def to_dataframe(self, mode: Literal["max", "sum"] = "max"):
        """Convert Optuna results into a pandas DataFrame for live dashboards/plots."""
        import pandas as pd

        rows = []

        for lab in list(self._studies):
            study = self._load_study_safely(lab)

            if study is None:
                continue

            complete_trials = [
                t for t in study.trials
                if t.state == optuna.trial.TrialState.COMPLETE and t.values is not None
            ]

            if not complete_trials:
                continue

            db_file = None
            model_folder = None

            if lab.db_path is not None:
                db_file = lab.db_path / f"{lab.db_name}.db"
                model_folder = lab.db_path.parent.name

            base_row = {
                "Batch Size": lab.batch_size,
                "Model": model_folder if model_folder else lab.print_name,
                "Test Name": lab.print_name,
                "Study": lab.class_name if lab.class_name else lab.study_name,
            }

            if mode == "max":
                best_trial = max(
                    complete_trials,
                    key=lambda t: (t.values[1], -t.values[0])
                )

                loss, f1_score = best_trial.values

                row = {
                    **base_row,
                    "Best Trial": best_trial.number,
                    "Loss": loss,
                    "F1-Score": f1_score,
                    "Test Accuracy": best_trial.user_attrs.get("test_accuracy"),
                    "Test Precision": best_trial.user_attrs.get("test_precision"),
                    "Test Recall": best_trial.user_attrs.get("test_recall"),
                    "Test AUROC": best_trial.user_attrs.get("test_auroc"),
                    "Completed Trials": len(complete_trials),
                    "DB File": str(db_file) if db_file else ""
                }

                for param_name, param_value in best_trial.params.items():
                    row[f"Param: {param_name}"] = param_value

                rows.append(row)
                
                
            elif mode == "sum":
                f1_scores = [t.values[1] for t in complete_trials]

                row = {
                    **base_row,
                    "Total Trials": len(complete_trials),
                }

                for threshold in np.arange(0.3, 1.0, 0.1):
                    threshold = round(float(threshold), 1)
                    row[f"> {threshold}"] = sum(
                        1 for f1 in f1_scores if f1 > threshold
                    )

                rows.append(row)

        return pd.DataFrame(rows)


    def run_live_dashboard(
        self,
        title: str = "ToneAI Live Optuna Report",
        refresh_seconds: int = 5,
    ):
        """Run a live Streamlit dashboard for Optuna report results."""
        import streamlit as st
        import plotly.express as px

        st.set_page_config(page_title=title, layout="wide")
        st.title(title)

        @st.fragment(run_every=f"{refresh_seconds}s")
        def dashboard_body():
            mode = st.radio(
                "Report Mode",
                ["max", "sum"],
                horizontal=True,
            )

            df = self.to_dataframe(mode)

            if df.empty:
                st.warning("No completed Optuna trials found yet.")
                return

            st.caption(f"Auto-refreshing every {refresh_seconds} seconds.")

            sort_options = list(df.columns)

            default_sort = "F1-Score" if "F1-Score" in sort_options else sort_options[0]

            col1, col2 = st.columns([2, 1])

            with col1:
                sort_by = st.selectbox(
                    "Sort table by",
                    sort_options,
                    index=sort_options.index(default_sort),
                )

            with col2:
                descending = st.toggle("Descending", value=True)

            df = df.sort_values(by=sort_by, ascending=not descending)

            st.subheader("Results Table")
            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True,
            )

            csv = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download CSV",
                csv,
                file_name="toneai_optuna_results.csv",
                mime="text/csv",
            )

            if mode == "max":
                graph_df = df.copy()
                graph_df["Model / Study / Batch"] = (
                    graph_df["Test Name"].astype(str)
                    + " | "
                    + graph_df["Study"].astype(str)
                    + " | B"
                    + graph_df["Batch Size"].astype(str)
                )

                st.subheader("Best F1-Score")
                fig_f1 = px.bar(
                    graph_df,
                    x="Model / Study / Batch",
                    y="F1-Score",
                    color="Test Name",
                    hover_data=[
                        "Batch Size",
                        "Study",
                        "Best Trial",
                        "Loss",
                        "Completed Trials",
                    ],
                    title="Best F1-Score by Model / Study / Batch",
                )
                fig_f1.update_layout(xaxis_tickangle=-45)
                st.plotly_chart(fig_f1, use_container_width=True)

                st.subheader("Loss vs F1-Score")
                fig_scatter = px.scatter(
                    graph_df,
                    x="Loss",
                    y="F1-Score",
                    color="Test Name",
                    size="Completed Trials",
                    hover_data=[
                        "Batch Size",
                        "Study",
                        "Best Trial",
                        "Test Accuracy",
                        "Test Precision",
                        "Test Recall",
                        "Test AUROC",
                    ],
                    title="Loss vs F1-Score",
                )
                st.plotly_chart(fig_scatter, use_container_width=True)

            elif mode == "sum":
                threshold_cols = [
                    col for col in df.columns
                    if col.startswith("> ")
                ]

                if threshold_cols:
                    graph_df = df.melt(
                        id_vars=["Batch Size", "Test Name", "Study"],
                        value_vars=threshold_cols,
                        var_name="F1 Threshold",
                        value_name="Trial Count",
                    )

                    graph_df["Model / Study / Batch"] = (
                        graph_df["Test Name"].astype(str)
                        + " | "
                        + graph_df["Study"].astype(str)
                        + " | B"
                        + graph_df["Batch Size"].astype(str)
                    )

                    st.subheader("Trials Above F1 Thresholds")
                    fig_thresholds = px.bar(
                        graph_df,
                        x="Model / Study / Batch",
                        y="Trial Count",
                        color="F1 Threshold",
                        barmode="group",
                        title="Number of Trials Above Each F1 Threshold",
                    )
                    fig_thresholds.update_layout(xaxis_tickangle=-45)
                    st.plotly_chart(fig_thresholds, use_container_width=True)

        dashboard_body()
        
        
#  Functions for CLI report stat files
def class_test_gen(optuna_db_name: str, batch_size: int, optuna_study_name: str = None, class_name: str = None) -> list[LabResult]:
    if optuna_study_name != None:
        optuna_study_name = f"n1_b{batch_size}__{optuna_study_name}"
    else:
        optuna_study_name = f"n1_b{batch_size}"
    
    return [
            LabResult(optuna_db_name, optuna_study_name, batch_size, f"Simple CNN Results", SIMPLE_CNN_LAB_PATH, class_name),
            LabResult(optuna_db_name, optuna_study_name, batch_size, f"CNN Results", CNN_LAB_PATH, class_name),
            LabResult(optuna_db_name, optuna_study_name, batch_size, f"RNN Results", RNN_LAB_PATH, class_name),
            LabResult(optuna_db_name, optuna_study_name, batch_size, f"FNN Results", FNN_LAB_PATH, class_name),
            LabResult(optuna_db_name, optuna_study_name, batch_size, f"GRU Results", GRU_LAB_PATH, class_name),
            LabResult(optuna_db_name, optuna_study_name, batch_size, f"LSTM Results", LSTM_LAB_PATH, class_name),
            LabResult(optuna_db_name, optuna_study_name, batch_size, f"Attention Results", ATTENTION_LAB_PATH, class_name),
            LabResult(optuna_db_name, optuna_study_name, batch_size, f"YamNet Results", YAMNET_LAB_PATH, class_name),
           ]


def optuna_stats_gen(test_type: Literal['e', 'emotion', 'i', 'intensity'], optuna_db_name: str, batch_sizes: list[int] = [1], study_names_ext: list[str] = None, class_names: list[str] = None) -> OptunaStats:
    labs: list[LabResult] = []
    
    for batch_size in batch_sizes:
        if study_names_ext:
            if class_names != None and len(study_names_ext) == len(class_names):
                for i in range(0, len(study_names_ext)):
                    labs.extend(class_test_gen(optuna_db_name, batch_size, study_names_ext[i], class_names[i]))
            else:
                for studyName in study_names_ext:
                    labs.extend(class_test_gen(optuna_db_name, batch_size, studyName))
        else:
            labs.extend(class_test_gen(optuna_db_name, batch_size))
            
    return OptunaStats(test_type, studies = labs, class_col = (study_names_ext != None))