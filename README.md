# When Does Rollback Help?

A controlled experiment on one question: when validation loss stops improving,
does it help to **go back to the best weights** before lowering the learning
rate?

`ReduceLROnPlateau` lowers the learning rate and continues from the current
weights. The rollback scheduler restores the best weights first, then lowers
the learning rate.

📄 **[Read the full report (5 pages)](report/rollback_lr_scheduler_report.pdf)**

## Short answer

**Rollback lowers validation loss when a network overfits, and makes no clear
difference when it does not.** It is not a better scheduler in general.

![The more the baseline overfits, the more rollback lowers the loss](report/figures/overfitting_vs_gain.png)

## Results

Fashion-MNIST, 10 paired seeds per row. *Overfitting* is how far the baseline's
validation loss climbs above its best value by the end of training.

| Network | Overfitting | ReduceLROnPlateau | Rollback | Seeds won by rollback |
|---|---:|---:|---:|---:|
| Small ANN | 0.5% | 0.3063 | 0.3069 | 5/10 |
| Small CNN | 2.2% | 0.2218 | 0.2209 | 6/10 |
| Big ANN, more dropout | 3.2% | 0.2751 | 0.2736 | 7/10 |
| **Big ANN** | **18.4%** | 0.2921 | **0.2810** | **10/10** |
| **Medium CNN** | **49.0%** | 0.2118 | **0.1930** | **10/10** |

Values are mean best validation loss. The first three differences are too small
to tell apart from zero.

- **Why it helps:** with more dropout, the same big network overfitted less, and
  about 86% of rollback's gain disappeared.
- **Accuracy is a different story:** the effect was small and went both ways,
  −0.25 points on the big ANN and +0.18 points on the medium CNN.
- **Dropout worked better:** on the big ANN, `ReduceLROnPlateau` with more
  dropout beat rollback with the original dropout.
- **On a larger task** (SegFormer, steel defect segmentation), the model barely
  overfitted and rollback gave no measurable gain.

## Is this a new method?

No. I developed the scheduler independently, but the method already existed: the
[Sockeye](https://arxiv.org/abs/1712.05690) translation toolkit has offered it
since 2017, and
[Denkowski & Neubig (2017)](https://aclanthology.org/W17-3203/) used the same
basic step. The contribution here is the **test**: the same training with and
without the restore step, and a link between its gain and overfitting. The
report covers the earlier work.

## Using the scheduler

```python
from RollbackLROnPlateau import RollbackLROnPlateau

scheduler = RollbackLROnPlateau(
    model, optimizer,
    patience=3, factor=0.25, max_rollbacks=4,
    reset_optimizer=False,   # restore the optimizer state too
)

for epoch in range(num_epochs):
    train_one_epoch(...)
    val_loss = validate(...)
    scheduler.step(val_loss)
```

It also supports scores that should go up (`mode="max"`), a `GradScaler`
(`extra_states=(scaler,)`), keeping the best state on disk (`snapshot_path`),
and resuming with `state_dict()`.

## What is in this folder

```text
rollback_lr_scheduler/
├── RollbackLROnPlateau.py     current scheduler
├── report/                    main report, its source and figures
├── v1/                        first experiment, kept as it was
└── v2/                        corrected experiment
    ├── rollback_overfitting_test.ipynb       ANN
    ├── rollback_overfitting_test_cnn.ipynb   CNN
    └── results/               history of every run (all_runs.csv)
```

### Why there are two versions

The **v1** result favoured rollback, but it had problems:

- With `reset_optimizer=False`, the scheduler could bring back an old learning
  rate and an altered optimizer state.
- Rollback restarted early stopping and the baseline did not, so rollback
  trained for longer.

**v2** fixes both. It uses equal training length, matched schedulers, shared
seeds and a decision rule set before the runs. v1 is kept with its old scheduler
and report, so its results can be traced. Use v2 for conclusions.

## Running it

1. Get Fashion-MNIST as CSV files (`fashion-mnist_train.csv` and
   `fashion-mnist_test.csv`), for example from
   [Kaggle](https://www.kaggle.com/datasets/zalando-research/fashionmnist). The
   dataset is not included here.
2. Set `DATA_DIR` in the first code cell of a v2 notebook.
3. Run the notebook from inside `v2/`. It trains every run again and saves one CSV
   file per run in `v2/results/`. If you stop and restart, finished runs are
   skipped. The histories behind the report are already in `all_runs.csv`.

Needs PyTorch, NumPy, pandas, scikit-learn and Matplotlib. The CNN notebook needs
a CUDA GPU.
