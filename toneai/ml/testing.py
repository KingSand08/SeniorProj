import sys
import shutil
from pathlib import Path
import logging
from typing import List
import numpy as np
import optuna
from torch import optim, nn, manual_seed, cuda
from toneai_config import EMOTION_LABELS
from toneai.ml.loader import ToneAIDataManger
from toneai.ml.models import CNNNetwork, RNNModel
from toneai.ml.metrics import print_confusion_matrix
from toneai.ml.training import train, train_header



class LabResult:
    """Lab Result for use in OptunaStats
    
    Args:
        - db_name (str): Name of the database that will be reviewed in OptunaStats object (EXCLUDE `.db` IN NAME).
        - study_name (str): Name of the study that will be reviewed in OptunaStats object.
        - print_name (str): Name you would like to show while printed in OptunaStats functions object.
    
    """
    
    def __init__(self, db_name: str, study_name: str, print_name: str):
        self.db_name = db_name
        self.study_name = study_name
        self.print_name = print_name
    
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
        
    def __init__(self, lab_dir: Path, studies: List[LabResult], precision:int = 4):
        self._lab_dir = lab_dir
        self._studies = studies
        self._precision = precision
    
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
        
    def _prep_study(self, db_name, study_name):
        """Spinup for loading the study to reduce redundency."""
        db_path = self._lab_dir / f"{db_name}.db"
        return optuna.load_study(
            study_name=study_name,
            storage=f"sqlite:///{db_path.resolve().as_posix()}",
        )
    
    def _print_optuna_maxscore(self, study, print_name, is_last:bool=False):
        """Prints the max score of each study in self._studies and the CM if it is present (not present in older optuna dbs)."""
        # Only completed trials with objective values
        complete_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE and t.values is not None]
        print(self._section_div(header=f"Test Name: {print_name}:", ch=' '))
        
        if not complete_trials:
            print("No completed trials found.")
            print(self._section_div(ch='-'))
            return

        # Max F1 score (values[1]); tie-breaker = lower avg_loss (values[0])
        best_f1_trial = max(complete_trials, key=lambda t: (t.values[1], -t.values[0]))

        loss, f1_score = best_f1_trial.values
        precision = f"8.{self._precision}f"
        
        print(
            f"{f'[Trial {best_f1_trial.number:2}] MAX F1 SCORE':28}"
            f"\n{'Loss:':4} {loss:{precision}},        "
            f"{'F1-Score:':4} {f1_score:{precision}},"
        )
        test_accuracy = best_f1_trial.user_attrs.get("test_accuracy")
        test_precision = best_f1_trial.user_attrs.get("test_precision")
        test_recall = best_f1_trial.user_attrs.get("test_recall")
        test_auroc = best_f1_trial.user_attrs.get("test_auroc")
        
        cm_list = best_f1_trial.user_attrs.get("test_cm")
        labels = best_f1_trial.user_attrs.get("cm_labels", EMOTION_LABELS)
        
        if test_accuracy is not None:
            print(f"{'Accuracy:':4} {test_accuracy:{precision}},        ")
        if test_precision is not None:
            print(f"{'Percision:':4} {test_precision:{precision}},        ")
        if test_recall is not None:
            print(f"{'Recall:':4} {test_recall:{precision}},        ")
        if test_auroc is not None:
            print(f"{'AUROC:':4} {test_auroc:{precision}},")
        
        if cm_list is not None:
            print("+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-")
            cm_list = np.asarray(cm_list)
            print_confusion_matrix(cm_list, labels)
            print("+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-")
        else:
            print("[!] No stored confusion matrix for this trial (missing user_attr: test_cm)")
        
        if not is_last:
            print(self._section_div(ch='-'))

    def _print_optuna_score(self, study, print_name, is_last:bool=False):
        ""
        print(self._section_div(header=f"Test Name: {print_name}:", ch=' '))
        for t in study.best_trials:
            loss, f1_score = t.values
            precision = f"8.{self._precision}f"
            print(
                f"{f'[Trial {t.number:2}] BEST NUMBERS':28} "
                f"{'Loss:':4} {loss:{precision}},     "
                f"{'F1-Score:':4} {f1_score:{precision}}"
            )
        if not is_last:
            print(self._section_div(ch='-'))
    
    def print_all(self, max=False, title:str=None):
        """Print the results of all object present studies
        
        Args:
            - max (bool): Only gets the best trials and cm if present 
            - title (str): Is the Title of a given print segment (EX: `CNN Max Scores` & `All CNN Test Scores`)
        """
        if title:
            print(self._section_div(header=f'Title: {title}'.upper()))
        else:
            print(self._section_div())
        if self._studies == None:
            raise ValueError(f"The _studies = {self._studies}, please ensure that it has a value before printing!")
        for i, study in enumerate(self._studies):
            is_last = (i == len(self._studies) - 1)
            optuna_study = self._prep_study(study.db_name, study.study_name)
            if max:
                self._print_optuna_maxscore(optuna_study, study.print_name, is_last=is_last)
            else:
                self._print_optuna_score(optuna_study, study.print_name, is_last=is_last)
        print(self._section_div())
        print('')



class ToneAIOptunaTest:
    """Optuna Test Manager for Tone AI Model Tuning
    
    Abstracts away managing a new emotion test method.
    
    Args:
        - optuna_db_used_path (str): The path of the active optuna databse.
        - emotion_study_name (str): The name of the active optuna study.
        - preprocessing_data (ToneAIDataManger): ToneAIDataManger object for reffering to preprocessing data.
        - epochs (int): Number of epochs that will be used per trial.
        - stop_patience (int): Patience value that will be used for each trial.
    
    """
    
    def __init__(
        self,
        optuna_db_used_path: str,
        emotion_study_name: str,
        preprocessing_data: ToneAIDataManger,
        model_type: type[nn.Module],
        batch_size: int,
        epochs: int = None,
        stop_patience: int = None,
    ):
        optuna.logging.get_logger("optuna").addHandler(logging.StreamHandler(sys.stdout))
        self.db_path = optuna_db_used_path
        self.e_study_name = emotion_study_name
        self.edata = preprocessing_data
        self._create_emotion_study()
        self._model_type = model_type
        self._batch_size = batch_size
        if epochs:
            self._trial__epochs = epochs
        else:
            self._trial__epochs = None
        if stop_patience:
            self._stop_patience = stop_patience
        else:
            self._stop_patience = None
    
    def set_epoch_n(self, epochs: int):
        """Set the new number of epochs that will be used per trial."""
        self._trial__epochs = epochs
    
    def set_patience_n(self, stop_patience: int):
        """Set the new patience value that will be used for each trial."""
        self._stop_patience = stop_patience
        
    def set_estudy_name(self, new_name: str):
        """Set the new name of the active optuna study."""
        self._e_study_name = new_name
    
    def get_estudy_name(self):
        """Get the name of the active optuna study."""
        return self.e_study_name
    
    def set_db_path(self, new_db_path: str):
        """Set the new path of the active optuna databse."""
        self.db_path = new_db_path
    
    def get_db_path(self):
        """Get the path of the active optuna databse."""
        return self.db_path
    
    def set_preprocessing_data(self, new_preprocessing_data: ToneAIDataManger):
        """Set the ToneAIDataManger preprocessing data incase it has to be updated."""
        self.edata = new_preprocessing_data
    
    def get_preprocessing_data(self):
        """Get the ToneAIDataManger currently being used for its preprocessing data."""
        return self.edata
    
    def get_study(self):
        """Get the optuna study if it exists."""
        if self.study:
            return self.study
    
    def emotion_objective(self, trial: optuna.Trial):
        """Default objective function for emotions."""
        if self._trial__epochs == None:
            raise ValueError("[!] The number of _epochs has not been set! Please select a value between [1, inf).")
        elif self._trial__epochs <= 0:
            raise ValueError("[!] The number of _epochs is below the limit of the selectable range [1, inf).")
        
        if self._stop_patience == None:
            raise ValueError("[!] The number of _stop_patience has not been set! Please select a value between [1, inf).")
        elif self._stop_patience <= 0:
            raise ValueError("[!] The number of _stop_patience is below the limit of the selectable range [1, inf).")
        
        manual_seed(42)
        if self.edata.device == "cuda":
            cuda.manual_seed_all(42)
        
        # Suggest values of the hyperparameters using a trial object.
        BASE_LR_MIN = 1e-6
        BASE_LR_MAX = 1e-4
        
        BATCH_SCALED_BASE_LR_MIN = BASE_LR_MIN * self._batch_size
        BATCH_SCALED_BASE_LR_MAX = BASE_LR_MAX * self._batch_size
        
        lr = trial.suggest_float("lr", BATCH_SCALED_BASE_LR_MIN, BATCH_SCALED_BASE_LR_MAX, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-8, 1e-3, log=True)
        dropout_p = trial.suggest_float("dropout_p", 0.0, 0.5)
        hidden_dim = trial.suggest_categorical("hidden_dim", [64, 128, 256])
        label_smoothing = trial.suggest_float("label_smoothing", 0.0, 0.1)

        model = self._model_type(label_num=len(EMOTION_LABELS), hidden_dim=hidden_dim, dropout_p=dropout_p).to(self.edata.device)
        loss_fn_trial = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        
        opt_name = trial.suggest_categorical("optimizer", ["Adam", "AdamW", "SGD"])
        if opt_name == "SGD":
            momentum = trial.suggest_float("momentum", 0.0, 0.95)
            optimizer = optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
        elif opt_name == "AdamW":
            optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        else:
            optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

        run_config = {
            "trail.number": trial.number,
            "lr": lr,
            "weight_decay": weight_decay,
            "dropout_p": dropout_p,
            "hidden_dim": hidden_dim,
            "label_smoothing": label_smoothing,
            "optimizer": opt_name,
        }

        log_path = f"./training-logs/emotion/test-{trial.number}.log"
        print("===================================================================================================")
        print(f" >> Trial {trial.number}:")
        print("===================================================================================================")
        train_header(self.edata.train_dataloader, self.edata.val_dataloader, self.edata.test_dataloader, self._stop_patience, run_config=run_config)
        summary = train(
            model,
            self.edata.device,
            self.edata.train_dataloader,
            self.edata.val_dataloader,
            self.edata.test_dataloader,
            loss_fn_trial,
            optimizer,
            self._trial__epochs,
            metric_loader = self.edata.metrics,
            batch_size = self._batch_size,
            early_stop_patience = self._stop_patience,
            trial_num = trial.number,
        )

        print("+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-")
        print_confusion_matrix(summary['test']['cm'], EMOTION_LABELS)
        cm = summary["test"]["cm"]

        # make JSON-serializable
        if hasattr(cm, "detach"):
            cm = cm.detach().cpu().numpy()
        print("+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-")
        print("===================================================================================================")
        
        trial.set_user_attr("test_cm", cm.astype(int).tolist())
        trial.set_user_attr("test_accuracy", summary['test']['accuracy'])
        trial.set_user_attr("test_precision", summary['test']['precision'])
        trial.set_user_attr("test_recall", summary['test']['recall'])
        trial.set_user_attr("test_auroc", summary['test']['auroc'])
        
        # Optuna objectives: (min val_loss, max val_f1)
        return summary['test']['crossentropy_loss'], summary['test']['f1_score']

    def _create_emotion_study(self):
        """Default emotion creation study. Necessary when changing the db_path and/or emotion study_name."""
        # Study Creation
        self.study = optuna.create_study(
            study_name=self.e_study_name,
            storage=f"sqlite:///{self.db_path.resolve().as_posix()}.db",
            load_if_exists=True,
            directions=["minimize", "maximize"],
            sampler=optuna.samplers.TPESampler(seed=42),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=2)
        )
    
    def start_emo_testing(self, trial_n: int):
        """Starts the optuna testing in the default objective function."""
        self.study.optimize(self.emotion_objective, n_trials=trial_n)