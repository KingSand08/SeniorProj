import math
import time
from datetime import timedelta, datetime
import torch as pt
from tqdm.notebook import tqdm
from toneai_metrics import ToneAIMetrics
from torch import device as pt_device, nn
from torch.utils.data import DataLoader


def train_header(dataloader_train: DataLoader, dataloader_val: DataLoader, early_stop_patience: int = 4, early_stop_min_delta: float = 0.0, run_config = None):
    # Header at top of file
    print(f"run_started: {datetime.now().isoformat(timespec='seconds')}")
    print(f"metrics: loss, acc, precision, f1_macro, recall_macro, val_loss (early stop monitor)")
    print(f"early_stopping: patience={early_stop_patience}, min_delta={early_stop_min_delta}")
    if run_config is not None:
        print("run_config:")
        for k, v in run_config.items():
            print(f"  {k}: {v}")
    print("--------------------------------------------------")

    # 
    def _n_files(dl):
        return len(dl.dataset) if dl is not None else 0
        
    total_files   = _n_files(dataloader_train) + _n_files(dataloader_val)
    train_part = (_n_files(dataloader_train) / total_files) if total_files else 0.0
    val_part   = (_n_files(dataloader_val)   / total_files) if total_files else 0.0
    print(f"Training for model (dataset properties of: # of files: {total_files}, Train Partition: {train_part*100:.2f}%, Val Partition: {val_part*100:.2f}%)")


# Training Functions for CNN Tone AI Class
def _train_part_epoch(model, loss_fn, optimizer, device, dataloader_train, metric_loader, prof=None,):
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
        optimizer.step()

        if prof is not None:
            prof.step()


def _eval_part_epoch(model, loss_fn, device, eval_dataloader, metric_loader, split_name = "VAL",):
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
    model, 
    dataloader_train: DataLoader, 
    dataloader_val: DataLoader, 
    loss_fn: nn.CrossEntropyLoss, 
    optimizer: pt.optim, 
    device: pt_device, 
    epochs: int, 
    metric_loader: ToneAIMetrics, 
    prof = None, 
    train_num: int = -1, 
    early_stop: bool = True,
    early_stop_patience: int = 4, 
    early_stop_min_delta: float = 0.0, 
    hard_early_stop: bool = True,
    hard_early_stop_loss_lim: int = 2.1,
    hard_early_stop_epoch_lim: int = 4,
):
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

    # Training Sequence
    for cur_epoch in tqdm(range(epochs), desc="Epoch Progress", leave=False):
        epoch_start_time = time.time()
        if train_num != -1:
            print(f"[Train {train_num}] Epoch {cur_epoch+1}:")
        else:
            print(f"Epoch {cur_epoch+1}:")

        # Train Epoch Handling
        start_time = time.time()
        _train_part_epoch(model, loss_fn, optimizer, device, dataloader_train, metric_loader, prof)
        train_m = metric_loader.get_metrics()
        metric_loader.print_self(duration=timedelta(seconds = time.time() - start_time))
        metric_loader.reset()
        
        # Evaluation Epoch Handling
        start_time = time.time()
        _eval_part_epoch(model, loss_fn, device, dataloader_val, metric_loader)
        val_m = metric_loader.get_metrics(True)
        metric_loader.print_self(train_set = False, duration=timedelta(seconds = time.time() - start_time))
        metric_loader.reset()
        
        # Best epoch and early stop handling
        if (early_stop and (bad_epochs >= early_stop_patience)) or (hard_early_stop and (cur_epoch > hard_early_stop_epoch_lim and val_m['avg_loss'] > hard_early_stop_loss_lim)) or math.isnan(val_m['avg_loss']) :
            print(f"EARLY STOP ACTIVATED: no val_loss improvement for {early_stop_patience} epochs.")
            break
        elif last_val_state is not None and (val_m['avg_loss'] - last_val_state['avg_loss']) > early_stop_min_delta:
            bad_epochs += 1
        elif best_val_metrics is None or (best_val_metrics['avg_loss'] - val_m['avg_loss']) > early_stop_min_delta:
            best_val_metrics = val_m
            best_train_metrics = train_m
            best_epoch = cur_epoch + 1
            best_model_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0

        if bad_epochs > 0:
            print(f"EARLY STOP COUNTER ({bad_epochs}/{early_stop_patience})")
        

        last_val_state = val_m

        epoch_end_time = time.time()
        epoch_duration = timedelta(seconds=epoch_end_time - epoch_start_time)
        print(f"[{epoch_duration}][Best Epoch: {best_epoch} (val_loss: {best_val_metrics['avg_loss']:.4f}) (val_f1: {best_val_metrics['f1_score']:.4f})] Epoch {cur_epoch+1} Finished")
        print("-------------------------------------------")

    model.load_state_dict(best_model_state_dict)
    ToneAIMetrics.print(best_val_metrics, f"Restored to Best Epoch: Epoch {best_epoch}:\nBEST VALIDATION STATE:")
            
    print(f"[{timedelta(seconds=time.time() - training_start_time)}] Finished Training")
    
    return {"train": best_train_metrics, "validation": best_val_metrics, "state": best_model_state_dict, "fin_epoch": best_epoch}