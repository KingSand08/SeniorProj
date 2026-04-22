import sys
import math
import time
from datetime import timedelta, datetime
from typing import Literal
import optuna
import torch as pt
from tqdm.auto import tqdm
from toneai.ml.metrics import ToneAIMetrics
from toneai_config import seed_everything

class ToneAITrainingResults():
    def __init__(self, trial_input: dict, best_train_metrics: dict | None, best_val_metrics: dict | None, test_metrics: dict | None, best_model_state_dict: dict | None, fin_epoch: int, model = None):
        self._trial_input = trial_input
        self._best_train_metrics = best_train_metrics
        self._best_val_metrics = best_val_metrics
        self._test_metrics = test_metrics
        self._best_model_state_dict = best_model_state_dict
        self._fin_epoch = fin_epoch
        if model != None:
            self._model = model
        else:
            self._model = None 
    
    def get_trial_input(self):
        return self._trial_input
    
    def get_best_train_metrics(self):
        return self._best_train_metrics
    
    def get_best_val_metrics(self):
        return self._best_val_metrics
        
    def get_test_metrics(self):
        return self._test_metrics
    
    def get_best_model_state_dict(self):
        return self._best_model_state_dict
    
    def get_fin_epoch(self):
        return self._fin_epoch
    
    def get_model(self):
        return self._model


def train_header(dataloader_train: pt.utils.data.DataLoader, dataloader_val: pt.utils.data.DataLoader, dataloader_test: pt.utils.data.DataLoader, early_stop_patience: int = 4, early_stop_min_delta: float = 0.0, run_config: dict = None):
    """Prints the metrics of:
        - The dataloader partitions (train/validation)
        - The early stopping details
        - (OPTIONAL) run config json file, (this is used in our Optuna Trials).
    
    """
    # Header at top of file
    print(f"run_started: {datetime.now().isoformat(timespec='seconds')}")
    print(f"metrics: loss, acc, precision, f1_macro, recall_macro, val_loss (early stop monitor)")
    print(f"early_stopping: patience={early_stop_patience}, min_delta={early_stop_min_delta}")
    if run_config is not None:
        print("run_config:")
        for k, v in run_config.items():
            print(f"  {k}: {v}")
    print("--------------------------------------------------")

    def _n_files(dl):
        return len(dl.dataset) if dl is not None else 0
        
    total_files   = _n_files(dataloader_train) + _n_files(dataloader_val)
    train_part = (_n_files(dataloader_train) / total_files) if total_files else 0.0
    val_part   = (_n_files(dataloader_val)   / total_files) if total_files else 0.0
    test_part   = (_n_files(dataloader_test)   / total_files) if total_files else 0.0
    print(f"Training for model (dataset properties of: # of files: {total_files}, Train Partition: {train_part*100:.0f}%, Val Partition: {val_part*100:.0f}% ,Test Partition: {test_part*100:.0f}%)")

def _get_warmup_scheduler(optimizer, warmup_epochs: int):
    """Linear LR warmup scheduler. Scales lr from 0 to full over warmup_epochs."""
    def lr_lambda(epoch):
        if warmup_epochs == 0:
            return 1.0
        return float(epoch + 1) / warmup_epochs if epoch < warmup_epochs else 1.0
    return pt.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)# Training Functions for a Tone AI Model Class

def _train_part_epoch(
    model:pt.nn, 
    loss_fn: pt.nn.CrossEntropyLoss, 
    optimizer: pt.optim, 
    device: pt.device, 
    dataloader_train: pt.utils.data.DataLoader, 
    metric_loader: ToneAIMetrics, 
    grad_clip_norm: float | None,
    prof: pt.profiler = None,):
    """Training Epoch of our Model
    
    Note:
        The metrics are computed and not cleared in this function. It is up to the parent function to properly 
        handle any ToneAIMetrics object for any usage and resetting. The cacluations of metrics are also expected 
        to be handled by the ToneAIMetrics object. This function does not explictly return anything, but both the 
        model and ToneAIMetrics object will be mutated.
    
    Args:
        - model (torch.nn): PyTorch based model to be trained.
        - loss_fn (torch.nn.CrossEntropyLoss): PyTorch loss function. For the means of our model it will 
            always be rossEntropy, as we are training a multiclass model.
        - optimizer (torch.optim): PyTorch Optimizer, used in training.
        - device (torch.device): PyTorch device variable, the device in which training computations will be 
            done on.
        - dataloader_train (torch.utils.data.DataLoader): PyTorch Dataloader for training data.
        - metric_loader (ToneAIMetrics): Acts as the metrics tracker and manager for training this model.
        - deprecated:: prof (torch.profiler): PyTorch Profiler for metric tracking.
    
    """
    model.train()
    for waveform,label in tqdm(dataloader_train, desc="Training Batches", leave=False):
        waveform=waveform.to(device, non_blocking=True)
        label=label.to(device, non_blocking=True)
        y_true = label.argmax(dim=1).long()
        optimizer.zero_grad()        
        logits=model(waveform)
        loss = loss_fn(logits.float(), y_true)
        
        metric_loader.set_metrics(logits, y_true, loss)
        
        # backpropogate the loss and update the gradients
        loss.backward()
        
        # Clip grad if it is enabled (for explosive loss caused by high lr)
        if grad_clip_norm is not None:
            pt.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
            
        optimizer.step()

        if prof is not None:
            prof.step()


def _eval_part_epoch(
    model:pt.nn, 
    loss_fn: pt.nn.CrossEntropyLoss, 
    device: pt.device, 
    eval_dataloader: pt.utils.data.DataLoader, 
    metric_loader: ToneAIMetrics, 
    split_name: Literal["VALIDATION", "TEST"],):
    """Evaluation Epoch of our Model (can be used as either: Testing or Validation)
    
    Note:
        The metrics are computed and not cleared in this function. It is up to the parent function to properly 
        handle any ToneAIMetrics object for any usage and resetting. The cacluations of metrics are also expected 
        to be handled by the ToneAIMetrics object. This function does not explictly return anything, except for  
        the ToneAIMetrics object, it will be mutated. The model passed will not be changed, only evaluated.
    
    Args:
        - model (torch.nn): PyTorch based model to be trained.
        - loss_fn (torch.nn.CrossEntropyLoss): PyTorch loss function. As our model is multiclass classification, 
            it will always be CrossEntropy.
        - device (torch.device): PyTorch device variable, the device in which training computations will be 
            done on.
        - eval_dataloader (torch.utils.data.DataLoader): PyTorch Dataloader used for evaluating the model.
        - metric_loader (ToneAIMetrics): Acts as the metrics tracker and manager for training this model.
        - split_name (str): The label on the tqdm loader, either VALIDATION or TEST.
    
    """
    model.eval()
    with pt.no_grad():
        for waveform, label in tqdm(eval_dataloader, desc=f"{split_name} Batches", leave=False):
            waveform = waveform.to(device, non_blocking=True)
            label = label.to(device, non_blocking=True)
            y_true = label.argmax(dim=1).long()
            
            logits = model(waveform)
            loss = loss_fn(logits.float(), y_true)
                
            metric_loader.set_metrics(logits, y_true, loss, set_val = True)


def train(
    model: pt.nn, 
    device: pt.device, 
    dataloader_train: pt.utils.data.DataLoader, 
    dataloader_val: pt.utils.data.DataLoader, 
    dataloader_test: pt.utils.data.DataLoader,
    loss_fn: pt.nn.CrossEntropyLoss, 
    optimizer: pt.optim, 
    epochs: int, 
    metric_loader: ToneAIMetrics,
    batch_size: int,
    prof = None, 
    trial_num: int = -1, 
    early_stop: bool = True,
    early_stop_patience: int = 4, 
    early_stop_min_delta: float = 0.0, 
    hard_early_stop: bool = True,
    hard_early_stop_loss_lim: float = 2.1,
    hard_early_stop_epoch_lim: int = 4,
    grad_clip_norm: float = None,
    return_model: bool = False,
) -> dict:
    """Tone AI PyTorch Training Function (Train + Evaluate)
    
    Note:
        Patience and hard stopping are both enabled by default. For more, custom data handling, you may disable them.
        The profiler and test dataloader set are currently disabled, keep note that passing an argument to it wont do 
        anything, it is marked as a future feature but very well may be removed instead.  
    
    Args:
        - model (torch.nn): PyTorch based model to be trained and evaluated.
        - device (torch.device): PyTorch device variable, the device in which training and evaluating computations 
            will be done on.
        - dataloader_train (torch.utils.data.DataLoader): PyTorch Dataloader for training data.
        - dataloader_val (torch.utils.data.DataLoader): PyTorch Dataloader used for evaluating the model after each
            training epoch.
            the model.
        - loss_fn (torch.nn.CrossEntropyLoss): PyTorch loss function. As our model is multiclass classification, 
            it will always be CrossEntropy.
        - optimizer (torch.optim): PyTorch Optimizer, used in training.
        - epochs (int): The number of epochs the model will be trained on
        - metric_loader (ToneAIMetrics): Acts as the metrics tracker and manager for training this model.
        - deprecated:: (OPTIONAL) dataloader_test  (torch.utils.data.DataLoader): PyTorch Dataloader used for evaluating 
        - (OPTIONAL) deprecated:: prof (torch.profiler): PyTorch Profiler for metric tracking.
        - (OPTIONAL OPTUNA ARG) trial_num (int): The trial number, used for better Optuna organizing/viewing.
        - (OPTIONAL) early_stop (bool): Toggle for early stopping, default is on (True).
        - (OPTIONAL) early_stop_patience (int): The early loss patience in which the hard stop will trigger.
        - (OPTIONAL) early_stop_min_delta (float): The minimum amount of improvement needed in a monitored metric for 
            the not to early stop to trigger.
        - (OPTIONAL) hard_early_stop (bool): Toggle for hard stopping, default is on (True).
        - (OPTIONAL) hard_early_stop_loss_lim (float): The maximum loss in which the hard stop will activate.
        - (OPTIONAL) hard_early_stop_epoch_lim (int): The epoch in which the hard stop will activate.
    
    Yields:
        Returns dictionary, the following are the keys and their values. The value is of either None or ToneAIMetrics
        "train"      :: best_model_state_dict, "fin_epoch": best_epoch} The best training metrics (based on the best 
                            validation metrics).
        "validation" :: the best validation metrics.
        "state"      :: the best model state, and the epoch that best validation metrics was on.
    
    """
    # Set randomness
    seed_everything()
    
    # Start epoch training/tuning timer
    training_start_time = time.time()    
    # Container for best evaluation metrics
    best_val_metrics = None
    # Container for best evaluation training metrics based on best evaluation metrics
    best_train_metrics = None
    # Container for storing the last evaluation state for later comparison
    last_val_state = None
    # Container for storing the best model state
    best_model_state_dict = None
    # For reference, useful for evaluating train tuning efforts
    best_epoch = -1
    # Patience metrics
    bad_epochs = 0

    # Build a linear warmup scheduler -- lr ramps from 0 to full value
    # over warmup_epochs, then holds steady for the rest of training
    # Defined in [https://arxiv.org/pdf/1706.02677]
    if batch_size >= 256:
        scheduler = _get_warmup_scheduler(optimizer, warmup_epochs = 5)
    
    # Training Sequence
    for cur_epoch in tqdm(range(epochs), desc="Epoch Progress", leave=False, file=sys.stderr):
        epoch_start_time = time.time()
        if trial_num != -1:
            print(f"[Trial {trial_num}] Epoch {cur_epoch+1}:")
        else:
            print(f"Epoch {cur_epoch+1}:")

        # Train Epoch Handling
        start_time = time.time()
        _train_part_epoch(model, loss_fn, optimizer, device, dataloader_train, metric_loader, grad_clip_norm, prof)
        train_m = metric_loader.get_metrics()
        metric_loader.print_self(duration=timedelta(seconds = time.time() - start_time))
        metric_loader.reset()
        
        # Verify training has not derailed
        if math.isnan(train_m['crossentropy_loss']):
            if trial_num >= 0:
                print("[!] NaN detected in training loss. Pruning trial.")
                raise optuna.exceptions.TrialPruned()
            else:
                print("[!] NaN detected in training loss. Stopping training.")
                return {"error": "Loss NaN Error"}
        
        # Evaluation Epoch Handling
        start_time = time.time()
        _eval_part_epoch(model, loss_fn, device, dataloader_val, metric_loader, split_name='VALIDATION')
        val_m = metric_loader.get_metrics()
        metric_loader.print_self(val_set_name = "VALIDATION", duration=timedelta(seconds = time.time() - start_time))
        metric_loader.reset()
        
        # Best epoch and early stop handling
        if (early_stop and (bad_epochs >= early_stop_patience)) or (hard_early_stop and (cur_epoch > hard_early_stop_epoch_lim and val_m['crossentropy_loss'] > hard_early_stop_loss_lim)) or math.isnan(val_m['crossentropy_loss']) :
            print(f"EARLY STOP ACTIVATED: no val_loss improvement for {early_stop_patience} epochs.")
            break
        elif last_val_state is not None and (val_m['crossentropy_loss'] - last_val_state['crossentropy_loss']) > early_stop_min_delta:
            bad_epochs += 1
        elif best_val_metrics is None or (best_val_metrics['crossentropy_loss'] - val_m['crossentropy_loss']) > early_stop_min_delta:
            best_val_metrics = val_m
            best_train_metrics = train_m
            best_epoch = cur_epoch + 1
            best_model_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0

        if bad_epochs > 0:
            print(f"EARLY STOP COUNTER ({bad_epochs}/{early_stop_patience})")
        
        last_val_state = val_m
        
        if batch_size >= 256:
            # Advance the warmup schedule -- during warmup this scales lr up
            # linearly each epoch; after warmup it becomes a no-op (multiplier = 1.0)
            scheduler.step()

        epoch_end_time = time.time()
        epoch_duration = timedelta(seconds=epoch_end_time - epoch_start_time)
        print(f"[{epoch_duration}][Best Epoch: {best_epoch} (val_loss: {best_val_metrics['crossentropy_loss']:.4f}) (val_f1: {best_val_metrics['f1_score']:.4f})] Epoch {cur_epoch+1} Finished")
        print("-------------------------------------------")

    # Restore best state guard
    if best_model_state_dict is not None:
        model.load_state_dict(best_model_state_dict)
        ToneAIMetrics.print(best_val_metrics, f"Restored to Best Epoch: Epoch {best_epoch}:\nBEST VALIDATION STATE:")
    else:
        print("[!] WARNING: No best model state was saved (all epochs failed/NaN). Returning current model state.")
        best_val_metrics = val_m
    
    start_time = time.time()
    _eval_part_epoch(model, loss_fn, device, dataloader_test, metric_loader, split_name='TEST')
    test_metrics = metric_loader.get_metrics(True)
    metric_loader.print_self(val_set_name = "TEST", duration=timedelta(seconds = time.time() - start_time))
    metric_loader.reset()
    
    print(f"[{timedelta(seconds=time.time() - training_start_time)}] Finished Training")
    
    if return_model:
        return ToneAITrainingResults(
            {    
                "device": device, 
                "dataloader_train": dataloader_train, 
                "dataloader_val": dataloader_val, 
                "dataloader_test": dataloader_test,
                "loss_fn": loss_fn, 
                "optimizer": optimizer, 
                "epochs": epochs, 
                "metric_loader": metric_loader,
                "batch_size": batch_size,
                "prof": prof, 
                "trial_num": trial_num, 
                "early_stop": early_stop,
                "early_stop_patience": early_stop_patience, 
                "early_stop_min_delta": early_stop_min_delta, 
                "hard_early_stop": hard_early_stop,
                "hard_early_stop_loss_lim": hard_early_stop_loss_lim,
                "hard_early_stop_epoch_lim": hard_early_stop_epoch_lim,
                "grad_clip_norm": grad_clip_norm,
            },
            best_train_metrics,
            best_val_metrics, 
            test_metrics, 
            best_model_state_dict, 
            best_epoch,
            model
        )
    else:
        return ToneAITrainingResults(
            {    
                "device": device, 
                "dataloader_train": dataloader_train, 
                "dataloader_val": dataloader_val, 
                "dataloader_test": dataloader_test,
                "loss_fn": loss_fn, 
                "optimizer": optimizer, 
                "epochs": epochs, 
                "metric_loader": metric_loader,
                "batch_size": batch_size,
                "prof": prof, 
                "trial_num": trial_num, 
                "early_stop": early_stop,
                "early_stop_patience": early_stop_patience, 
                "early_stop_min_delta": early_stop_min_delta, 
                "hard_early_stop": hard_early_stop,
                "hard_early_stop_loss_lim": hard_early_stop_loss_lim,
                "hard_early_stop_epoch_lim": hard_early_stop_epoch_lim,
                "grad_clip_norm": grad_clip_norm,
            },
            best_train_metrics,
            best_val_metrics, 
            test_metrics, 
            best_model_state_dict, 
            best_epoch,
            model
        )