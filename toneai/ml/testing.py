import sys
from pathlib import Path
import logging
import optuna
from torch import optim, nn
from toneai_config import EMOTION_LABELS, INTENSITY_LABELS, SEED, seed_everything
from toneai.ml.loader import ToneAIDataManger
from toneai.ml.training import train, train_header


class ToneAIOptunaTest:
    """Optuna Test Manager for Tone AI Model Tuning
    
    Abstracts away managing a new emotion/intensity test method.
    
    Args:
        - optuna_db_used_path (str): The path of the active optuna databse.
        - toneai_study_name (str): The name of the active optuna study.
        - preprocessing_data (ToneAIDataManger): ToneAIDataManger object for reffering to preprocessing data.
        - epochs (int): Number of epochs that will be used per trial.
        - stop_patience (int): Patience value that will be used for each trial.
    
    """
    
    def __init__(
        self,
        optuna_db_used_path: str,
        toneai_study_name: str,
        preprocessing_data: ToneAIDataManger,
        model_type: type[nn.Module],
        epochs: int = None,
        stop_patience: int = None,
        grad_clip_norm: float = None,
    ):
        self.logger = optuna.logging.get_logger("optuna")
        if not self.logger.handlers:
            self.logger.addHandler(logging.StreamHandler(sys.stdout))
        self.db_path = optuna_db_used_path
        self.e_study_name = toneai_study_name
        self.tdata = preprocessing_data
        self._create_toneai_study()
        self._model_type = model_type
        if epochs:
            self._trial__epochs = epochs
        else:
            self._trial__epochs = None
        if stop_patience:
            self._stop_patience = stop_patience
        else:
            self._stop_patience = None
        self._grad_clip_norm = grad_clip_norm
        
        self._labels_used = EMOTION_LABELS if self.tdata.metrics._num_classes == len(EMOTION_LABELS) else INTENSITY_LABELS
    
    def set_epoch_n(self, epochs: int):
        """Set the new number of epochs that will be used per trial."""
        self._trial__epochs = epochs
    
    def set_patience_n(self, stop_patience: int):
        """Set the new patience value that will be used for each trial."""
        self._stop_patience = stop_patience
        
    def set_grad_clip_norm(self, grad_clip_norm: float):
        """Set the new patience value that will be used for each trial."""
        self._grad_clip_norm = grad_clip_norm
        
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
        self.tdata = new_preprocessing_data
    
    def get_preprocessing_data(self):
        """Get the ToneAIDataManger currently being used for its preprocessing data."""
        return self.tdata
    
    def get_study(self):
        """Get the optuna study if it exists."""
        if self.study:
            return self.study
    
    def toneai_objective(self, trial: optuna.Trial):
        """Default objective function for emotions/intensities."""
        
        if self._trial__epochs == None:
            raise ValueError("[!] The number of _epochs has not been set! Please select a value between [1, inf).")
        elif self._trial__epochs <= 0:
            raise ValueError("[!] The number of _epochs is below the limit of the selectable range [1, inf).")
        
        if self._stop_patience == None:
            raise ValueError("[!] The number of _stop_patience has not been set! Please select a value between [1, inf).")
        elif self._stop_patience <= 0:
            raise ValueError("[!] The number of _stop_patience is below the limit of the selectable range [1, inf).")
        
        seed_everything()
        
        # Suggest values of the hyperparameters using a trial object.
        BASE_LR_MIN = 1e-6
        BASE_LR_MAX = 1e-4
        
        BATCH_SCALED_BASE_LR_MIN = BASE_LR_MIN * self.tdata.batch_size
        BATCH_SCALED_BASE_LR_MAX = BASE_LR_MAX * self.tdata.batch_size
        
        lr = trial.suggest_float("lr", BATCH_SCALED_BASE_LR_MIN, BATCH_SCALED_BASE_LR_MAX, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-8, 1e-3, log=True)
        dropout_p = trial.suggest_float("dropout_p", 0.0, 0.5)
        hidden_dim = trial.suggest_categorical("hidden_dim", [64, 128, 256])
        label_smoothing = trial.suggest_float("label_smoothing", 0.0, 0.1)

        model = self._model_type(label_num=self.tdata.metrics._num_classes, hidden_dim=hidden_dim, dropout_p=dropout_p).to(self.tdata.device)
        loss_fn_trial = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        
        # opt_name = trial.suggest_categorical("optimizer", ["Adam", "AdamW", "SGD"]) # REMOVE SGD FOR NOW
        opt_name = trial.suggest_categorical("optimizer", ["Adam", "AdamW"])
        # if opt_name == "SGD":
        #     momentum = trial.suggest_float("momentum", 0.0, 0.95)
        #     optimizer = optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
        # elif opt_name == "AdamW":
        if opt_name == "AdamW":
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

        log_path = f"./training-logs/toneai/test-{trial.number}.log"
        print("===================================================================================================")
        print(f" >> Trial {trial.number}:")
        print("===================================================================================================")
        train_header(self.tdata.train_dataloader, self.tdata.val_dataloader, self.tdata.test_dataloader, self._stop_patience, run_config=run_config)
        summary = train(
            model,
            self.tdata.device,
            self.tdata.train_dataloader,
            self.tdata.val_dataloader,
            self.tdata.test_dataloader,
            loss_fn_trial,
            optimizer,
            self._trial__epochs,
            metric_loader = self.tdata.metrics,
            batch_size = self.tdata.batch_size,
            early_stop_patience = self._stop_patience,
            trial_num = trial.number,
            grad_clip_norm = self._grad_clip_norm
        )

        # print("+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-")
        # print_confusion_matrix(summary['test']['cm'])
        cm = summary.get_test_metrics()["cm"]

        # make JSON-serializable
        if hasattr(cm, "detach"):
            cm = cm.detach().cpu().numpy()
        # print("+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-")
        print("===================================================================================================")
        
        trial.set_user_attr("test_cm", cm.astype(int).tolist())
        trial.set_user_attr("test_accuracy", summary.get_test_metrics()['accuracy'])
        trial.set_user_attr("test_precision", summary.get_test_metrics()['precision'])
        trial.set_user_attr("test_recall", summary.get_test_metrics()['recall'])
        trial.set_user_attr("test_auroc", summary.get_test_metrics()['auroc'])
        
        # Optuna objectives: (min val_loss, max val_f1)
        return summary.get_best_val_metrics()['crossentropy_loss'], summary.get_best_val_metrics()['f1_score']

    def _create_toneai_study(self):
        """Default emotion/intensity creation study. Necessary when changing the db_path and/or emotion/intensity study_name."""
        # Study Creation
        self.study = optuna.create_study(
            study_name=self.e_study_name,
            storage=f"sqlite:///{self.db_path.resolve().as_posix()}.db",
            load_if_exists=True,
            directions=["minimize", "maximize"],
            sampler=optuna.samplers.TPESampler(seed=SEED),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=2)
        )
    
    def start_emo_testing(self, trial_n: int):
        """Starts the optuna testing in the default objective function."""
        self.study.optimize(self.toneai_objective, n_trials=trial_n)