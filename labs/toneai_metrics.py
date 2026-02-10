from datetime import timedelta
from torch import device as pt_device
from torchmetrics import ( MeanMetric, Accuracy, Precision, Recall, F1Score, AUROC )
from torchmetrics.classification import MulticlassConfusionMatrix as TMConfusionMatrix

import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt


class ToneAIMetrics():    
    def __init__(self, num_classes: int, device: pt_device, val_only_metrics: set = {"cm", "auroc"}, metrics_disabled: dict = None, dataset_name:str = "Undefined",):
        self._dataset_name = dataset_name
        self._num_classes = num_classes
        self._val_only_metrics: set = val_only_metrics
        self._metric_string: list = []
        self._metrics = {
            "avg_loss": MeanMetric().to(device),
            "accuracy": Accuracy(task="multiclass", num_classes=self._num_classes).to(device),
            "precision": Precision(task="multiclass", num_classes=self._num_classes).to(device),
            "recall": Recall(task="multiclass", num_classes=self._num_classes, average="macro").to(device),
            "f1_score": F1Score(task="multiclass", num_classes=self._num_classes, average="macro").to(device),
            "cm": TMConfusionMatrix(num_classes=self._num_classes).to(device).to(device),
            "auroc": AUROC(task="multiclass", num_classes=self._num_classes).to(device),
        }

        if metrics_disabled:
            for k, enabled in metrics_disabled.items():
                if not enabled: # for each false flag remove it
                    del self._metrics[k]
                if k in self._val_only_metrics:
                    self._val_only_metrics.remove(k)

    
    def set_metrics(self, logits, y_true, loss, set_val = False):
        for k in self._metrics:
            if k == "avg_loss":
                self._metrics["avg_loss"].update(loss.detach())
            if (set_val and k in self._val_only_metrics) or (k not in self._val_only_metrics):
                self._metrics[k].update(logits, y_true)
            
    def get_metrics(self, get_val = False):
        res: dict = {}
        for k in self._metrics:
            if get_val and k in self._val_only_metrics:
                if k == "cm":
                    res[k] = self._metrics["cm"].compute().detach().cpu().numpy()
                else:
                    res[k] = float(self._metrics[k].compute().item())
            elif k not in self._val_only_metrics:
                res[k] = float(self._metrics[k].compute().item())
        self._set_metric_strings(res) 
        return res
    
    def print_self(self, train_set:bool = True, duration:timedelta = None):
        if len(self._metric_string) <= 0:
            print("Nothing to print.")
            return
                
        print(f"[{str(duration).split('.')[0] if duration else 'UNAVAILABLE'}] {('TRAINING' if train_set else 'VALIDATION'):<10} SET {''.join(self._metric_string)}")
        
            
    def reset(self):
        for metric in self._metrics.values():
            metric.reset()
        
    def _set_metric_strings(self, metric_results):
        self._metric_string.clear()
        ToneAIMetrics._set_metric_list(metric_results, self._metric_string)
    
    @staticmethod
    def _set_metric_list(val_dict: dict, val_list: list):
        if 'accuracy' in val_dict: val_list.append(f" | Acc: {val_dict['accuracy']*100:.2f}")
        if 'precision' in val_dict: val_list.append(f" | Precision: {val_dict['precision']*100:.2f}")
        if 'recall' in val_dict: val_list.append(f" | Recall Score: {val_dict['recall']*100:.2f}")
        if 'f1_score' in val_dict: val_list.append(f" | F1-Score: {val_dict['f1_score']*100:.2f}")
        if 'avg_loss' in val_dict: val_list.append(f" | Loss: {val_dict['avg_loss']*100:.2f}")
        if 'auroc' in val_dict: val_list.append(f" | AUROC: {val_dict['auroc']*100:.2f}")
    
    
    @staticmethod
    def print(val_dict: dict, prefix: str = None):
        print_list = []
        ToneAIMetrics._set_metric_list(print_list, val_dict)
        print(f"{prefix}{''.join(print_list)}")
        
def print_confusion_matrix(cm, class_names):
    cmn = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    fig, ax = plt.subplots(figsize=(10,10))
    sns.heatmap(cmn, annot=True, fmt='.2f', xticklabels=class_names, yticklabels=class_names)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.show(block=False)
    