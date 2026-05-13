from datetime import timedelta
from torch import device as pt_device
from torchmetrics import ( Accuracy, Precision, Recall, F1Score, AUROC )
from torchmetrics.classification import MulticlassConfusionMatrix as TMConfusionMatrix

import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt


class ToneAIMetrics():
    """Tracks and formats metrics for ToneAI training/validation loops.

    This class wraps multiple `torchmetrics` objects and provides a consistent API
    to update, compute, reset, and print results. It also supports "validation-only"
    metrics (e.g., confusion matrix, AUROC), which are only updated/computed when
    explicitly requested.

    Notes:
        Valid metric keys created by default are:

        - ``"crossentropy_loss"``: The provided CrossEntropyLoss from pytorch.nn module.
        - ``"accuracy"``: Multiclass accuracy.
        - ``"precision"``: Multiclass precision (default averaging behavior of torchmetrics).
        - ``"recall"``: Multiclass recall (macro).
        - ``"f1_score"``: Multiclass F1 (macro).
        - ``"cm"``: Multiclass confusion matrix (counts).
        - ``"auroc"``: Multiclass AUROC.

        If a key is removed by ``metrics_disabled``, it will not be updated,
        computed, or printed.

    Args:
        - num_classes (int): Number of classes for multiclass classification.
        - device (torch.device): Target device for metric state (e.g., CPU, CUDA, MPS).
        - val_only_metrics (set[str], optional): Metric keys that should only be
            updated/computed for validation passes. Defaults to ``{"cm", "auroc"}``.
        - metrics_disabled (dict[str, bool], optional): Mapping of metric keys to a
            boolean flag indicating whether that metric is enabled. Any key with a
            value of ``False`` will be removed from internal tracking.
            Example: ``{"auroc": False, "cm": False}``.
        - dataset_name (str, optional): Friendly label used for reporting/logging.
            Defaults to ``"Undefined"``.

    Attributes:
        - _dataset_name (str): Friendly label for the dataset.
        - _num_classes (int): Number of classes.
        - _val_only_metrics (set[str]): Keys of metrics restricted to validation.
        - _metric_string (list[str]): Cached formatted strings for printing.
        - _metrics (dict[str, torchmetrics.Metric]): Internal metric registry.
    
    """
    def __init__(self, num_classes: int, device: pt_device, val_only_metrics: set = {"cm", "auroc"}, metrics_disabled: dict = None, dataset_name:str = "Undefined",):
        self._dataset_name = dataset_name
        self._num_classes = num_classes
        self._val_only_metrics: set = val_only_metrics
        self._metric_string: list = []
        self._crossentropy_loss: float | None = None
        self._metrics = {
            "accuracy": Accuracy(task="multiclass", num_classes=self._num_classes).to(device),
            "precision": Precision(task="multiclass", num_classes=self._num_classes).to(device),
            "recall": Recall(task="multiclass", num_classes=self._num_classes, average="macro").to(device),
            "f1_score": F1Score(task="multiclass", num_classes=self._num_classes, average="macro").to(device),
            "cm": TMConfusionMatrix(num_classes=self._num_classes).to(device).to(device),
            "auroc": AUROC(task="multiclass", num_classes=self._num_classes).to(device),
        }
        self.device = device

        if metrics_disabled:
            for k, enabled in metrics_disabled.items():
                if not enabled: # for each false flag remove it
                    del self._metrics[k]
                if k in self._val_only_metrics:
                    self._val_only_metrics.remove(k)

    
    def set_metrics(self, logits, y_true, loss, set_val = False):
        """Updates tracked metrics with a new batch of predictions/targets.

        Notes:
            ``_crossentropy_loss`` is always updated when present.
            Validation-only metrics are only updated when ``set_val=True``.
        
        Args:
            - logits (torch.Tensor): Model outputs of shape ``(N, C)``.
            - y_true (torch.Tensor): Ground-truth class indices of shape ``(N,)``.
            - loss (torch.Tensor): Scalar loss for the batch. For stability, this
                method records ``loss.detach()`` for ``_crossentropy_loss``.
            - set_val (bool, optional): If ``True``, also update metrics listed in
                ``val_only_metrics`` (e.g., confusion matrix, AUROC). If ``False``,
                only update non-validation-only metrics. Defaults to ``False``.
            
        """
        self._crossentropy_loss = loss.detach().item()
        for k in self._metrics:
            if (set_val and k in self._val_only_metrics) or (k not in self._val_only_metrics):
                self._metrics[k].update(logits, y_true)
            
    def get_metrics(self, get_val = False):
        """Computes and returns current metric values.

        Args:
            get_val (bool, optional): If ``True``, compute and include metrics listed
                in ``val_only_metrics``. If ``False``, only include non-validation-only
                metrics. Defaults to ``False``.

        Returns:
            dict: A mapping of metric key to computed value.
            - For most metrics: a Python ``float``.
            - For ``"cm"``: a NumPy array of shape ``(C, C)`` (confusion matrix).

        """
        res: dict = {}
        for k in self._metrics:
            if get_val and k in self._val_only_metrics:
                if k == "cm":
                    res[k] = self._metrics["cm"].compute().detach().cpu().numpy()
                else:
                    res[k] = float(self._metrics[k].compute().item())
            elif k not in self._val_only_metrics:
                res[k] = float(self._metrics[k].compute().item())
        res["crossentropy_loss"] = self._crossentropy_loss
        self._set_metric_strings(res) 
        return res
    
    def print_self(self, val_set_name:str = 'TRAIN', duration:timedelta = None):
        """Prints the most recently computed metric summary.

        Notes:
            This uses the cached strings generated in :meth:`get_metrics`. If you
            have not called :meth:`get_metrics` yet, there may be nothing to print.

        Args:
            - train_set (bool, optional): If ``True``, label output as training metrics.
                If ``False``, label output as validation metrics. Defaults to ``True``.
            - duration (datetime.timedelta, optional): Optional elapsed time for the
                epoch/phase. If provided, it is printed as ``HH:MM:SS``. Defaults to None.

        """
        if len(self._metric_string) <= 0:
            print("Nothing to print.")
            return
                
        print(f"[{str(duration).split('.')[0] if duration else 'UNAVAILABLE'}] {(val_set_name):<10} SET {''.join(self._metric_string)}")
        
            
    def reset(self):
        """Resets all tracked metric states back to their initial values.

        Call this at the start of each epoch (or whenever you want to clear state)
        to avoid mixing metrics across epochs.

        """
        for metric in self._metrics.values():
            metric.reset()
        self._crossentropy_loss = None
        
    def _set_metric_strings(self, metric_results):
        """Builds cached printable metric strings from computed metric values.

        Args:
            - metric_results (dict): Output dictionary produced by :meth:`get_metrics`.

        """
        self._metric_string.clear()
        ToneAIMetrics._set_metric_list(metric_results, self._metric_string)
    
    @staticmethod
    def _set_metric_list(val_dict: dict, val_list: list):
        """Appends formatted metric strings into a target list.

        Notes:
            Metrics are formatted as percentages (``value * 100``) to match training
            log conventions.


        Args:
            - val_dict (dict): Dictionary of computed metrics.
            - val_list (list[str]): List to append formatted metric strings into.
        
        """
        if 'accuracy' in val_dict: val_list.append(f" | Acc: {val_dict['accuracy']*100:.2f}")
        if 'precision' in val_dict: val_list.append(f" | Precision: {val_dict['precision']:.4f}")
        if 'recall' in val_dict: val_list.append(f" | Recall Score: {val_dict['recall']:.4f}")
        if 'f1_score' in val_dict: val_list.append(f" | F1-Score: {val_dict['f1_score']:.4f}")
        if 'crossentropy_loss' in val_dict: val_list.append(f" | Loss: {val_dict['crossentropy_loss']:.6f}")
        if 'auroc' in val_dict: val_list.append(f" | AUROC: {val_dict['auroc']:.4f}")
    
    
    @staticmethod
    def print(val_dict: dict, prefix: str = None):
        """Prints a one-line metric summary from a metrics dictionary.

        Notes:
            This is a convenience helper for printing without instantiating the class.
            It formats metrics using the same rules as :meth:`print_self`.

        Args:
            - val_dict (dict): Dictionary of metric values (same format as returned by
                :meth:`get_metrics`).
            - prefix (str, optional): Optional string prefix (e.g., ``"[VAL] "``).
                Defaults to None.
        
        """
        print_list = []
        ToneAIMetrics._set_metric_list(print_list, val_dict)
        print(f"{prefix}{''.join(print_list)}")
        
def print_confusion_matrix(cm, class_names, print_raw:bool = False):
    """Plots a normalized confusion matrix as a Seaborn heatmap.

    This function normalizes the confusion matrix by row (true class) so that each
    row sums to 1.0, then renders the result as a heatmap.

    Notes:
        The plot is shown with ``block=False`` to avoid blocking execution in some
        interactive environments.

    Args:
        - cm (np.ndarray): Confusion matrix of shape ``(C, C)`` containing integer counts.
        - class_names (list[str]): Names of classes in order, length ``C``.

    Returns:
        None

    """
    row_sums = cm.sum(axis=1, keepdims=True)
    cmn = np.divide(cm.astype(float), row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)

    fig, ax = plt.subplots(figsize=(10, 10))
    sns.heatmap(cmn, annot=True, fmt=".3f", xticklabels=class_names, yticklabels=class_names)
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.show()

    if print_raw:
        print("\nRaw CM row sums (true-class counts):")
        for i, name in enumerate(class_names):
            print(f"{name:<15}: {int(row_sums[i, 0])}")

def print_split_class_counts(ds_emotion, subset, class_names, split_name="SPLIT"):
    """Prints the classes within a given ToneAIDataset."""
    # subset is torch.utils.data.Subset
    idx = np.array(subset.indices)
    y = ds_emotion.audio_labels.to_numpy().argmax(axis=1)
    counts = np.bincount(y[idx], minlength=len(class_names))

    print(f"[{split_name}] class counts:")
    for i, name in enumerate(class_names):
        print(f"{i:2d} {name:<15} -> {int(counts[i])}")