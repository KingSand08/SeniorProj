import os
import optuna

def print_best_optuna_scores(db_name, study_name, print_name, space: bool = True):
    study = optuna.create_study(
        study_name=study_name,
        storage=f"sqlite:///{db_name}.db",
        load_if_exists=True,
        directions=["minimize", "maximize"],
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=2)
    )

    print("=" * 50)
    print(f"{print_name}:")

    for t in study.best_trials:
        avg_loss, f1_score = t.values  # [minimize, maximize]
        print(
            f"{'BEST NUMBERS':15} "
            f"{'Avg Loss:':10} {avg_loss:7.4f},     "
            f"{'F1-Score:':10} {f1_score:7.4f}"
        )

    print("=" * 50)
    if space:
        print()


print_best_optuna_scores('optuna_emotion_n1', 'optuna_emotion_cnn', 'Emotion Normalization')
print_best_optuna_scores('optuna_emotion_n2', 'optuna_emotion_cnn', 'Emotion Partition Normalization')
print_best_optuna_scores('optuna_emotion_n3', 'optuna_emotion_cnn', 'Emotion Insured Equal Partition Normalization')