import shutil
import optuna
import numpy as np

class LabResult:
    def __init__(self, db_name, study_name, print_name):
        self.db_name = db_name
        self.study_name = study_name
        self.print_name = print_name

class OptunaStats:
    def __init__(self, lab_dir, studies:LabResult, precision="4"):
        self._lab_dir = lab_dir
        if studies:
            self._studies = studies
        else:
            self._studies = None
        self._percision = precision
    
    def set_studies(self, studies:list[dict[str, str]]):
        self._percision = studies
    
    def set_percision(self, new_precision):
        self._percision = new_precision
    
    def _section_div(self, header=None, ch="="):
        # fallback helps when stdout is redirected / IDE console weirdness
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
            return text[:width]  # avoid overflow on tiny terminals

        remaining = width - len(text)
        left = 'Test Name:'
        right = remaining - len(left)

        return f"{left}{text}{_fill(right)}"
        
    def _prep_study(self, db_name, study_name):
        db_path = self._lab_dir / f"optuna_{db_name}.db"

        return optuna.load_study(
            study_name=study_name,
            storage=f"sqlite:///{db_path.resolve().as_posix()}",
        )
    
    def _print_optuna_maxscore(self, study, print_name, is_last:bool=False):
        # Only completed trials with objective values
        complete_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE and t.values is not None]
        if not complete_trials:
            print(self._section_div(header=f"{print_name}:", ch='-'))
            print("No completed trials found.")
            print(self._section_div(ch='-'))
            return

        # Max F1 score (values[1]); tie-breaker = lower avg_loss (values[0])
        best_f1_trial = max(complete_trials, key=lambda t: (t.values[1], -t.values[0]))

        avg_loss, f1_score = best_f1_trial.values
        percision = f"8.{self._percision}f"

        print(self._section_div(header=f"{print_name}:", ch=' '))
        print(
            f"{f'[Trial {best_f1_trial.number:2}] MAX F1 SCORE':28} "
            f"{'Avg Loss:':4} {avg_loss:{percision}},     "
            f"{'F1-Score:':4} {f1_score:{percision}}"
        )
        if not is_last:
            print(self._section_div(ch='-'))

    def _print_optuna_score(self, study, print_name, is_last:bool=False):
        print(self._section_div(header=f"{print_name}:", ch=' '))
        for t in study.best_trials:
            avg_loss, f1_score = t.values
            percision = f"8.{self._percision}f"
            print(
                f"{f'[Trial {t.number:2}] BEST NUMBERS':28} "
                f"{'Avg Loss:':4} {avg_loss:{percision}},     "
                f"{'F1-Score:':4} {f1_score:{percision}}"
            )
        if not is_last:
            print(self._section_div(ch='-'))
    
    def print_all(self, max=False, title:str=None):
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
        
def print_split_class_counts(ds_emotion, subset, class_names, split_name="SPLIT"):
    # subset is torch.utils.data.Subset
    idx = np.array(subset.indices)
    y = ds_emotion.audio_labels.to_numpy().argmax(axis=1)
    counts = np.bincount(y[idx], minlength=len(class_names))

    print(f"[{split_name}] class counts:")
    for i, name in enumerate(class_names):
        print(f"{i:2d} {name:<15} -> {int(counts[i])}")