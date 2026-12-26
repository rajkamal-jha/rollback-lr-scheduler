"""
RollbackLROnPlateau: restore the best checkpoint, then reduce the learning rate.

When the monitored metric stops improving, `ReduceLROnPlateau` lowers the
learning rate and continues from the current weights. This scheduler first
goes back to the best weights seen so far, then lowers the learning rate.

Usage
-----
    scheduler = RollbackLROnPlateau(model, optimizer, patience=5, factor=0.3)

    for epoch in range(num_epochs):
        train_one_epoch(...)
        val_loss = validate(...)
        event = scheduler.step(val_loss)
        if event["rollback"]:
            print("restored epoch", event["restored_epoch"])

Comparing with ReduceLROnPlateau
--------------------------------
PyTorch cuts after `patience + 1` bad epochs, this class after `patience`.
For a fair comparison, use:

    ReduceLROnPlateau(optimizer, patience=patience - 1, factor=factor,
                      threshold=threshold, threshold_mode="abs", min_lr=min_lr)
"""

import math

import torch


def _copy_state(obj, device=None):
    """Copy a (nested) state dict without sharing memory with the original."""
    if torch.is_tensor(obj):
        obj = obj.detach()
        return obj.clone() if device is None else obj.to(device, copy=True)
    if isinstance(obj, dict):
        return {k: _copy_state(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_copy_state(v, device) for v in obj)
    return obj


class RollbackLROnPlateau:
    """
    Args:
        model: model to restore.
        optimizer: optimizer whose learning rate is controlled.
        mode: "min" for a loss, "max" for a score such as accuracy or Dice.
        factor: learning-rate multiplier at each cut, between 0 and 1.
        patience: number of epochs without improvement before a cut.
        threshold: smallest absolute change that counts as an improvement.
        min_lr: lower bound on the learning rate (one value, or one per group).
        max_rollbacks: after this many rollbacks, only the LR is reduced.
        reset_optimizer: True clears the optimizer state at a rollback,
            False restores the state saved with the best weights.
        extra_states: other objects to save and restore with the model, such
            as a GradScaler. Each needs state_dict() and load_state_dict().
        snapshot_device: where the best state is kept. "cpu" saves GPU memory,
            None keeps each tensor on its own device.
        snapshot_path: if given, the best state is kept in this file instead
            of in memory.
        verbose: print a line at each cut.
    """

    def __init__(
        self,
        model,
        optimizer,
        factor=0.25,
        patience=6,
        threshold=1e-4,
        min_lr=1e-6,
        max_rollbacks=4,
        reset_optimizer=True,
        mode="min",
        extra_states=(),
        snapshot_device="cpu",
        snapshot_path=None,
        verbose=True,
    ):
        if mode not in ("min", "max"):
            raise ValueError("mode must be 'min' or 'max'")
        if not 0.0 < factor < 1.0:
            raise ValueError("factor must be between 0 and 1")
        if patience < 1:
            raise ValueError("patience must be at least 1")

        n_groups = len(optimizer.param_groups)
        if isinstance(min_lr, (list, tuple)):
            if len(min_lr) != n_groups:
                raise ValueError(f"min_lr needs {n_groups} values")
            self.min_lrs = list(min_lr)
        else:
            self.min_lrs = [min_lr] * n_groups

        self.model = model
        self.optimizer = optimizer
        self.factor = factor
        self.patience = patience
        self.threshold = threshold
        self.max_rollbacks = max_rollbacks
        self.reset_optimizer = reset_optimizer
        self.mode = mode
        self.extra_states = tuple(extra_states)
        self.snapshot_device = snapshot_device
        self.snapshot_path = snapshot_path
        self.verbose = verbose

        self.best = math.inf if mode == "min" else -math.inf
        self.best_epoch = None
        self.bad_epochs = 0
        self.rollback_count = 0
        self.last_epoch = -1
        self._snapshot = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def step(self, metric, epoch=None):
        """Call once per epoch, after validation."""
        metric = float(metric)
        self.last_epoch = self.last_epoch + 1 if epoch is None else epoch

        event = {
            "improved": False,
            "rollback": False,
            "lr_changed": False,
            "restored_epoch": None,
        }

        if self._is_better(metric):
            self.best = metric
            self.best_epoch = self.last_epoch
            self.bad_epochs = 0
            self._save_snapshot()
            event["improved"] = True
            return event

        # A NaN or infinite metric also counts as a bad epoch.
        self.bad_epochs += 1
        if self.bad_epochs < self.patience:
            return event

        self.bad_epochs = 0
        if not self._can_reduce_lr():
            return event

        if self.best_epoch is not None and self.rollback_count < self.max_rollbacks:
            self._restore_snapshot()
            self.rollback_count += 1
            event["rollback"] = True
            event["restored_epoch"] = self.best_epoch

        changes = self._reduce_lr()
        event["lr_changed"] = True

        if self.verbose:
            action = (
                f"rollback {self.rollback_count}/{self.max_rollbacks} "
                f"to epoch index {self.best_epoch} (best {self.best:.6f})"
                if event["rollback"]
                else "LR reduction only"
            )
            lrs = ", ".join(f"{old:.2e} -> {new:.2e}" for old, new in changes)
            print(f"[RollbackLROnPlateau] {action} | LR {lrs}")

        return event

    def state_dict(self):
        """State needed to resume training, including the best snapshot.

        With snapshot_path, the snapshot stays in that file: keep the file.
        """
        return {
            "best": self.best,
            "best_epoch": self.best_epoch,
            "bad_epochs": self.bad_epochs,
            "rollback_count": self.rollback_count,
            "last_epoch": self.last_epoch,
            "snapshot": self._snapshot,
        }

    def load_state_dict(self, state):
        self.best = state["best"]
        self.best_epoch = state["best_epoch"]
        self.bad_epochs = state["bad_epochs"]
        self.rollback_count = state["rollback_count"]
        self.last_epoch = state["last_epoch"]
        self._snapshot = _copy_state(state["snapshot"])

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _is_better(self, metric):
        if not math.isfinite(metric):
            return False
        if self.mode == "min":
            return metric < self.best - self.threshold
        return metric > self.best + self.threshold

    def _save_snapshot(self):
        state = {
            "model": self.model.state_dict(),
            "optimizer": None if self.reset_optimizer else self.optimizer.state_dict(),
            "extra": [obj.state_dict() for obj in self.extra_states],
        }
        if self.snapshot_path is not None:
            torch.save(state, self.snapshot_path)
            return
        # Free the old snapshot first, so two copies never exist at once.
        self._snapshot = None
        self._snapshot = _copy_state(state, self.snapshot_device)

    def _restore_snapshot(self):
        if self.snapshot_path is not None:
            state = torch.load(self.snapshot_path, map_location="cpu", weights_only=True)
        else:
            state = self._snapshot

        self.model.load_state_dict(state["model"])

        if self.reset_optimizer:
            self.optimizer.state.clear()
        else:
            # The saved optimizer state also holds the LR from the best epoch.
            # Keep the current LR, or repeated rollbacks would undo earlier cuts.
            current_lrs = [g["lr"] for g in self.optimizer.param_groups]
            # Load a copy: the optimizer can keep the tensors it is given and
            # update them in place, which would change the saved snapshot.
            self.optimizer.load_state_dict(_copy_state(state["optimizer"]))
            for group, lr in zip(self.optimizer.param_groups, current_lrs):
                group["lr"] = lr

        for obj, saved in zip(self.extra_states, state["extra"]):
            obj.load_state_dict(_copy_state(saved))

    def _can_reduce_lr(self):
        return any(
            g["lr"] > min_lr
            for g, min_lr in zip(self.optimizer.param_groups, self.min_lrs)
        )

    def _reduce_lr(self):
        changes = []
        for group, min_lr in zip(self.optimizer.param_groups, self.min_lrs):
            old = group["lr"]
            # min(old, ...) so a group already below min_lr is never raised.
            group["lr"] = min(old, max(old * self.factor, min_lr))
            changes.append((old, group["lr"]))
        return changes