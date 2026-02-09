import math
import os
import time
from datetime import timedelta, datetime
import torch as pt
from torchsummary import summary
from sklearn.metrics import confusion_matrix, precision_recall_curve,  auc, roc_auc_score#, accuracy_score, f1_score, recall_score
import numpy as np
from tqdm.notebook import tqdm
import seaborn as sns
import matplotlib.pyplot as plt
from ignite.metrics import ConfusionMatrix


# Training Functions for CNN Tone AI Class
def _train_part_epoch(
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


def _eval_part_epoch(
    model, 
    loss_fn, 
    device, 
    eval_dataloader, 
    metrics, 
    split_name = "VAL",
    advanced_metrics = False,
):
    model.eval()

    with pt.no_grad():
        for waveform, label in tqdm(eval_dataloader, desc=f"{split_name} Batches", leave=False):
            waveform = waveform.to(device, non_blocking=True)
            label = label.to(device, non_blocking=True)
            y_true = label.argmax(dim=1).long()
            
            logits = model(waveform)
            loss = loss_fn(logits.float(), y_true)
        
            y_pred = logits.argmax(dim=1).long()
        
            metrics["avg_loss"].update(loss.detach())
            metrics["accuracy"].update(logits, y_true)
            metrics["precision"].update(logits, y_true)
            metrics["f1_score"].update(logits, y_true)
            metrics["recall"].update(logits, y_true)
            metrics["cm"].update(logits, y_true)
        
        # if advanced_metrics:
        #     # y_true_np = pt.cat(y_true.detach().cpu().numpy())
        #     # y_score_np = pt.softmax(logits, dim=1).detach().cpu().numpy()
        #     # y_pred_np = pt.cat(y_pred.detach().cpu().numpy())
            
        #     # roc_score = roc_auc_score(y_true_np, y_score_np, multi_class='ovr', average="macro")
        #     # pr_recall, pr_precision, pr_threshold = precision_recall_curve(y_true_np, y_score_np)
        #     # auc_score = auc(pr_recall, pr_precision)
            
        #     # cm = metrics["confusion_matrix"].compute()
        #     # cm = confusion_matrix(y_true_np, y_pred_np, labels=list(range(logits.shape[1])))            
        # else:
        #     cm = None
        #     # roc_score = None
        #     # auc_score = None
    
    
    eval_res = {
        "loss": float(metrics["avg_loss"].compute().item()),
        "acc": float(metrics["accuracy"].compute().item()),
        "precision": float(metrics["precision"].compute().item()),
        "f1": float(metrics["f1_score"].compute().item()),
        "recall": float(metrics["recall"].compute().item()),
        # "roc_score": roc_score,
        # "auc_score": auc_score,
        "cm": metrics["cm"].compute().detach().cpu().numpy()
,
        }
    
    for m in metrics.values():
        m.reset()
    
    return eval_res


def train(
model, 
    dataloader_train,
    dataloader_val,
    loss_fn, 
    optimizer, 
    device, 
    epochs, 
    metrics, 
    class_names,
    prof = None,
    run_config = None,
    train_num:int = -1,
    early_stop_patience = 4,
    early_stop_min_delta = 0.0,
    hard_early_stop = True,
    hard_early_stop_loss_lim = 2.1,
    hard_early_stop_epoch_lim = 4,
    advanced_metrics = False
):
    training_start_time = time.time()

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
    
    # Early stopping state (val_loss)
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
            print(f"[Train {train_num}] Epoch {cur_epoch+1}:")
        else:
            print(f"Epoch {cur_epoch+1}:")

        # Train Epoch Handling
        start_time = time.time()
        train_m = _train_part_epoch(model, loss_fn, optimizer, device, dataloader_train, metrics, prof)
        end_time = time.time()
        duration = timedelta(seconds=end_time - start_time)
        print(f"[{str(duration).split('.')[0]}] TRAINING SET     | Acc: {train_m['acc']*100:.2f}% | Precision: {train_m['precision']:.3f}  | Recall Score: {train_m['recall']:.3f} | F1-Score: {train_m['f1']:.3f} | Loss: {train_m['loss']:.4f}")

        # Evaluation Epoch Handling
        start_time = time.time()
        val_m = _eval_part_epoch(model, loss_fn, device, dataloader_val, metrics, advanced_metrics=advanced_metrics)
        end_time = time.time()
        duration = timedelta(seconds=end_time - start_time)
        val_print = f"[{str(duration).split('.')[0]}] VALIDATION SET   | Acc: {val_m['acc']*100:.2f}% | Precision: {val_m['precision']:.3f} | Recall Score: {val_m['recall']:.3f} | F1-Score: {val_m['f1']:.3f} | Loss: {val_m['loss']:.4f}"
        if advanced_metrics:
            # val_print_adv = " AUC: {auc_score:.4f} | ROC: {roc_score:.4f}"
            val_print_adv = ""
        print(val_print, val_print_adv)
        
        val_loss = float(val_m["loss"])
            
        if (hard_early_stop and (bad_epochs >= early_stop_patience)) or (cur_epoch > hard_early_stop_epoch_lim and val_m["loss"] > hard_early_stop_loss_lim) or math.isnan(val_m["loss"]) :
            print(f"EARLY STOP ACTIVATED: no val_loss improvement for {early_stop_patience} epochs.")
            break
        elif last_val_state is not None and (val_loss - last_val_state["loss"]) > early_stop_min_delta:
            bad_epochs += 1
        elif best_val_state is None or (best_val_state["loss"] - val_loss) > early_stop_min_delta:
            best_val_state = val_m
            if advanced_metrics:
                best_cm = val_m["cm"]
            best_train_state_at_best_val_state = train_m
            best_epoch = cur_epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0

        if bad_epochs > 0:
            print(f"EARLY STOP COUNTER ({bad_epochs}/{early_stop_patience})")
        

        last_val_state = val_m

        epoch_end_time = time.time()
        epoch_duration = timedelta(seconds=epoch_end_time - epoch_start_time)
        print(f"[{epoch_duration}][Best Epoch: {best_epoch} (val_loss: {best_val_state['loss']:.4f}) (val_f1: {best_val_state['f1']:.4f})] Epoch {cur_epoch+1} Finished")
        print("-------------------------------------------")

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"Restored to Best Epoch: Epoch {best_epoch}:\nBEST VALIDATION STATE:\nBest Acc: {best_val_state['acc']*100:.2f}% | Best Precision: {best_val_state['precision']:.3f} | Best Recall Score: {best_val_state['recall']:.3f} | Best F1-Score: {best_val_state['f1']:.3f} | Best Loss: {best_val_state['loss']:.4f}\nBEST TRAINING STATE:\nBest Acc: {best_train_state_at_best_val_state['acc']*100:.2f}% | Best Precision: {best_train_state_at_best_val_state['precision']:.3f} | Best Recall Score: {best_train_state_at_best_val_state['recall']:.3f} | Best F1-Score: {best_train_state_at_best_val_state['f1']:.3f} | Best Loss: {best_train_state_at_best_val_state['loss']:.4f}")
            
    training_end_time = time.time()
    training_duration = timedelta(seconds=training_end_time - training_start_time)
    print(f"[{training_duration}] Finished Training")

    print("+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-")
    # Confusion Matrix
    if advanced_metrics and best_cm is not None:
        cmn = best_cm.astype('float') / best_cm.sum(axis=1)[:, np.newaxis]
        fig, ax = plt.subplots(figsize=(10,10))
        sns.heatmap(cmn, annot=True, fmt='.2f', xticklabels=class_names, yticklabels=class_names)
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.show(block=False)
    print("+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-")
    
    return {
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
    
    

def train_old(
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
        train_m = _train_part_epoch(model, loss_fn, optimizer, device, dataloader, metrics, prof)
        end_time = time.time()
        duration = timedelta(seconds=end_time - start_time)
        _log(f"[{str(duration).split('.')[0]}] TRAINING SET     | Acc: {train_m['acc']*100:.2f}% | Precision: {train_m['precision']:.3f}  | Recall Score: {train_m['recall']:.3f} | F1-Score: {train_m['f1']:.3f} | Loss: {train_m['loss']:.4f}")

        # Evaluation Epoch Handling
        if dataloader_val is not None:
            start_time = time.time()
            val_m, cm = _eval_part_epoch(model, loss_fn, device, dataloader_val, metrics, split_name="VAL")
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
