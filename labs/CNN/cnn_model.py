import os
import time
from datetime import timedelta, datetime
import torch as pt
from torch import nn
from torchsummary import summary
from ignite.metrics import ConfusionMatrix
# from sklearn.metrics import accuracy_score, f1_score, recall_score
import numpy as np
from tqdm.notebook import tqdm


class CNNNetwork(nn.Module):
    # CNN Tone AI Class for Emotions and Intensity
    def __init__(self, label_num: int, hidden_dim: int = 128, dropout_p: float = 0.0):
        super().__init__()
        self.conv1=nn.Sequential(
            nn.Conv2d(in_channels=1,out_channels=16,kernel_size=3,stride=1,padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )
        self.conv2=nn.Sequential(
            nn.Conv2d(in_channels=16,out_channels=32,kernel_size=3,stride=1,padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )
        self.conv3=nn.Sequential(
            nn.Conv2d(in_channels=32,out_channels=64,kernel_size=3,stride=1,padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )
        self.conv4=nn.Sequential(
            nn.Conv2d(in_channels=64,out_channels=128,kernel_size=3,stride=1,padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )
        self.flatten=nn.Flatten()
        self.linear1=nn.Linear(in_features=128*5*9,out_features=hidden_dim)
        self.dropout=nn.Dropout(dropout_p)
        self.linear2=nn.Linear(in_features=hidden_dim,out_features=label_num)

    def forward(self, x):
        x=self.conv1(x)
        x=self.conv2(x)
        x=self.conv3(x)
        x=self.conv4(x)
        x=self.flatten(x)
        x=self.linear1(x)
        x=self.dropout(x)
        logits=self.linear2(x)
        return logits



def _format_cm(cm: pt.Tensor, class_names=None) -> str:
    cm = cm.detach().cpu()
    n = cm.shape[0]
    names = class_names if class_names is not None else [str(i) for i in range(n)]

    # widen left column if labels are longer than 12 chars
    left_w = max(12, max(len(str(x)) for x in names) + 2)

    is_float = pt.is_floating_point(cm)

    lines = []
    header = "target\\pred".ljust(left_w) + " ".join([str(name).rjust(8) for name in names])
    lines.append(header)

    for i, name in enumerate(names):
        if is_float:
            row = " ".join([f"{float(v):8.3f}" for v in cm[i]])
        else:
            row = " ".join([str(int(v)).rjust(8) for v in cm[i]])
        lines.append(str(name).ljust(left_w) + row)

    return "\n".join(lines)




# Training Functions for CNN Tone AI Class
def train_single_epoch(
    model, 
    loss_fn, 
    optimizer, 
    device, 
    dataloader, 
    metrics, 
    prof=None,
):
    model.train()
    for waveform,label in tqdm(dataloader, desc="Training Batches", leave=False):
        waveform=waveform.to(device, non_blocking=True)
        label=label.to(device, non_blocking=True)
        target = label.argmax(dim=1).long()

        optimizer.zero_grad()
        # calculate loss and preds
        # Enables autocasting for the forward pass (model + loss)
        
        logits=model(waveform)
        loss = loss_fn(logits.float(), target)

        metrics["avg_loss"].update(loss.detach())
        metrics["accuracy"].update(logits, target)
        metrics["precision"].update(logits, target)
        metrics["f1_score"].update(logits, target)
        metrics["recall"].update(logits, target)
        
        # backpropogate the loss and update the gradients
        loss.backward()
        optimizer.step()

        if prof is not None:
            prof.step()
    
    epoch_res = {
        "loss": float(metrics["avg_loss"].compute().item()),
        "acc": float(metrics["accuracy"].compute().item()),
        "precision": float(metrics["precision"].compute().item()),
        "f1": float(metrics["f1_score"].compute().item()),
        "recall": float(metrics["recall"].compute().item()),
    }
    for m in metrics.values():
        m.reset()
    return epoch_res


def _eval_epoch(
    model, 
    loss_fn, 
    device, 
    eval_dataloader, 
    metrics, 
    split_name="VAL"
):
    model.eval()

    with pt.no_grad():
        for waveform, label in tqdm(eval_dataloader, desc=f"{split_name} Batches", leave=False):
            waveform = waveform.to(device, non_blocking=True)
            label = label.to(device, non_blocking=True)
            target = label.argmax(dim=1).long()
            
            
            logits=model(waveform)
            loss = loss_fn(logits.float(), target)
        
            metrics["avg_loss"].update(loss.detach())
            metrics["accuracy"].update(logits, target)
            metrics["precision"].update(logits, target)
            metrics["f1_score"].update(logits, target)
            metrics["recall"].update(logits, target)
            metrics["confusion_matrix"].update((logits, target))
            
        eval_epoch_res = {
            "loss": float(metrics["avg_loss"].compute().item()),
            "acc": float(metrics["accuracy"].compute().item()),
            "precision": float(metrics["precision"].compute().item()),
            "f1": float(metrics["f1_score"].compute().item()),
            "recall": float(metrics["recall"].compute().item()),
        }
        
        cm = metrics["confusion_matrix"].compute()
        
        for m in metrics.values():
            m.reset()
        
        return eval_epoch_res, cm


def train(
    model, 
    dataloader, 
    loss_fn, 
    optimizer, 
    device, 
    epochs, 
    metrics, 
    prof=None, 
    dataloader_val=None, 
    dataloader_test=None,
    log_path=None,
    run_config=None,
    early_stop_patience=4,
    early_stop_min_delta=0.0,
    train_num:int = -1,
    class_names=None,
    hard_early_stop = True,
    hard_early_stop_loss_lim = 2.1,
    hard_early_stop_epoch_lim = 4,
):
    training_start_time = time.time()
    history = []

    # Logging Setup
    log_fh = None
    if log_path is not None:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        log_fh = open(log_path, "w", encoding="utf-8")
    
    def _log(msg: str):
        print(msg)
        if log_fh is not None:
            log_fh.write(msg + "\n")
            log_fh.flush()
    
    # Header at top of file
    _log(f"run_started: {datetime.now().isoformat(timespec='seconds')}")
    _log(f"metrics: loss, acc, precision, f1_macro, recall_macro, val_loss (early stop monitor)")
    _log(f"early_stopping: patience={early_stop_patience}, min_delta={early_stop_min_delta}")
    if run_config is not None:
        _log("run_config:")
        for k, v in run_config.items():
            _log(f"  {k}: {v}")
    _log("--------------------------------------------------")

    # 
    def _n_files(dl):
        return len(dl.dataset) if dl is not None else 0
        
    total_files   = _n_files(dataloader) + _n_files(dataloader_val) + _n_files(dataloader_test)
    train_part = (_n_files(dataloader) / total_files) if total_files else 0.0
    val_part   = (_n_files(dataloader_val)   / total_files) if total_files else 0.0
    test_part  = (_n_files(dataloader_test)  / total_files) if total_files else 0.0
    _log(f"Training for model (dataset properties of: # of files: {total_files}, Train Partition: {train_part*100:.2f}%, Test Partition: {test_part*100:.2f}%, Val Partition: {val_part*100:.2f}%)")
    
    # Early stopping state (val_loss)
    best_val_loss = float("inf")
    best_val_f1_at_best_loss = None
    best_val_state = None
    best_train_state_at_best_val_state = None 
    best_cm = None
    best_epoch = None
    best_state = None
    bad_epochs = 0
    last_val_state = None

    # Training Sequence
    for cur_epoch in tqdm(range(epochs), desc="Epoch Progress", leave=False):
        epoch_start_time = time.time()
        if train_num != -1:
            _log(f"[Train {train_num}] Epoch {cur_epoch+1}:")
        else:
            _log(f"Epoch {cur_epoch+1}:")

        # Train Epoch Handling
        start_time = time.time()
        train_m = train_single_epoch(model, loss_fn, optimizer, device, dataloader, metrics, prof)
        end_time = time.time()
        duration = timedelta(seconds=end_time - start_time)
        _log(f"[{str(duration).split('.')[0]}] TRAINING SET     | Acc: {train_m['acc']*100:.2f}% | Precision: {train_m['precision']:.3f}  | Recall Score: {train_m['recall']:.3f} | F1-Score: {train_m['f1']:.3f} | Loss: {train_m['loss']:.4f}")

        # Evaluation Epoch Handling
        if dataloader_val is not None:
            start_time = time.time()
            val_m, cm = _eval_epoch(model, loss_fn, device, dataloader_val, metrics, split_name="VAL")
            end_time = time.time()
            duration = timedelta(seconds=end_time - start_time)
            _log(f"[{str(duration).split('.')[0]}] VALIDATION SET   | Acc: {val_m['acc']*100:.2f}% | Precision: {val_m['precision']:.3f} | Recall Score: {val_m['recall']:.3f} | F1-Score: {val_m['f1']:.3f} | Loss: {val_m['loss']:.4f}")
            
            val_loss = float(val_m["loss"])
                
            if best_val_state is None or (best_val_state["loss"] - val_loss) > early_stop_min_delta:
                best_val_state = val_m
                best_cm = cm
                best_train_state_at_best_val_state = train_m
                best_epoch = cur_epoch + 1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad_epochs = 0
            elif last_val_state is not None and (val_loss - last_val_state["loss"]) > early_stop_min_delta:
                bad_epochs += 1

            if bad_epochs > 0:
                _log(f"EARLY STOP COUNTER ({bad_epochs}/{early_stop_patience})")
            
            if hard_early_stop and ((bad_epochs >= early_stop_patience) or (cur_epoch > hard_early_stop_epoch_lim and val_m["loss"] > hard_early_stop_loss_lim)):
                _log(f"EARLY STOP ACTIVATED: no val_loss improvement for {early_stop_patience} epochs.")
                break

            last_val_state = val_m

        epoch_end_time = time.time()
        epoch_duration = timedelta(seconds=epoch_end_time - epoch_start_time)
        _log(f"[{epoch_duration}][Best Epoch: {best_epoch} (val_loss: {best_val_state['loss']:.4f}) (val_f1: {best_val_state['f1']:.4f})] Epoch {cur_epoch+1} Finished")
        _log("-------------------------------------------")

    if best_state is not None:
        model.load_state_dict(best_state)
        _log(f"Restored to Best Epoch: Epoch {best_epoch}:\nBEST VALIDATION STATE:\nBest Acc: {best_val_state['acc']*100:.2f}% | Best Precision: {best_val_state['precision']:.3f} | Best Recall Score: {best_val_state['recall']:.3f} | Best F1-Score: {best_val_state['f1']:.3f} | Best Loss: {best_val_state['loss']:.4f}\nBEST TRAINING STATE:\nBest Acc: {best_train_state_at_best_val_state['acc']*100:.2f}% | Best Precision: {best_train_state_at_best_val_state['precision']:.3f} | Best Recall Score: {best_train_state_at_best_val_state['recall']:.3f} | Best F1-Score: {best_train_state_at_best_val_state['f1']:.3f} | Best Loss: {best_train_state_at_best_val_state['loss']:.4f}")
            
    summary = {
        "best_epoch": best_epoch,
        "best_val_acc": best_val_state["acc"] if dataloader_val is not None else None,
        "best_val_precision": best_val_state["precision"] if dataloader_val is not None else None,
        "best_val_f1": best_val_state["f1"] if dataloader_val is not None else None,
        "best_val_recall": best_val_state["recall"] if dataloader_val is not None else None,
        "best_val_loss": best_val_state["loss"] if dataloader_val is not None else None,
        "best_train_acc": best_train_state_at_best_val_state["acc"],
        "best_train_precision": best_train_state_at_best_val_state["precision"],
        "best_train_f1": best_train_state_at_best_val_state["f1"],
        "best_train_recall": best_train_state_at_best_val_state["recall"],
        "best_train_loss": best_train_state_at_best_val_state["loss"],
    }
    
    row = {"epoch": cur_epoch + 1, "train": train_m}
    row["train"] = train_m
    if dataloader_val is not None:
        row["val"] = val_m
    history.append(row)

    training_end_time = time.time()
    training_duration = timedelta(seconds=training_end_time - training_start_time)
    _log(f"[{training_duration}] Finished Training")

    _log("+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-")
    # Confusion Matrix
    if best_cm is not None:
        _log("CONFUSION MATRIX (raw counts):")
        _log(_format_cm(best_cm, class_names=class_names))
        _log("------------------------------------------------------")
        
        cm_recall = ConfusionMatrix.normalize(best_cm, average="recall")
        _log("CONFUSION MATRIX (normalized by recall; rows sum to 1):")
        _log(_format_cm(cm_recall, class_names=class_names))
        _log("------------------------------------------------------")
        
        cm_precision = ConfusionMatrix.normalize(best_cm, average="precision")
        _log("CONFUSION MATRIX (normalized by precision; cols sum to 1):")
        _log(_format_cm(cm_precision, class_names=class_names))
    _log("+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-")

    # Close log    
    if log_fh is not None:
        log_fh.close()

    return history, summary