"""Restore text-only Qwen checkpoints whose unused vision branch has no Adam slots."""

from contextlib import contextmanager


@contextmanager
def inactive_vision_template(model, checkpoint_keys):
    """Keep optimizer groups intact, excluding only wholly absent vision state.

    DCP initializes a fresh optimizer for every requires-grad parameter, whereas
    Adam never initialized unused vision parameters in the saved text-only run.
    Temporarily suppress those template slots; restore requires_grad afterwards.
    Model tensors and all other optimizer keys still use strict DCP loading.
    """
    changed = []
    keys = set(checkpoint_keys)
    if getattr(model.config, "model_type", None) != "qwen3_5":
        yield []
        return
    try:
        for name, parameter in model.named_parameters():
            if not name.startswith("model.visual.") or not parameter.requires_grad:
                continue
            prefix = f"app.optimizers.state.{name}."
            if any(key.startswith(prefix) for key in keys):
                continue  # Partial state must fail strict loading, not be skipped.
            parameter.requires_grad_(False)
            changed.append((name, parameter))
        yield [name for name, _ in changed]
    finally:
        for _, parameter in changed:
            parameter.requires_grad_(True)


def install_text_checkpoint_restore():
    from torch.distributed.checkpoint import FileSystemReader
    from torch.optim import Adam, AdamW

    from prime_rl.trainer.ckpt import CheckpointManager

    original = CheckpointManager.load_from_path

    def load(self, path, model, optimizers, scheduler, progress, dataloader=None):
        if self.skip_optimizer or not optimizers or getattr(model.config, "model_type", None) != "qwen3_5":
            return original(self, path, model, optimizers, scheduler, progress, dataloader)
        keys = FileSystemReader(path).read_metadata().state_dict_metadata
        if "app.optimizer_codec" in keys:
            # The codec inventories its own slots and checks live requires_grad flags.
            return original(self, path, model, optimizers, scheduler, progress, dataloader)
        prefix = "app.optimizers.state."
        if any(key.startswith(f"{prefix}model.language_model.") for key in keys):
            # This campaign trains the dense Qwen language backbone on every text
            # update. Legacy DCP has no independent inventory for a lost parameter.
            adam_parameters = {
                id(parameter)
                for optimizer in optimizers
                if isinstance(getattr(optimizer, "base_optimizer", optimizer), (Adam, AdamW))
                for group in optimizer.param_groups
                for parameter in group["params"]
            }
            from prime_rl.trainer.optimizer_checkpoint import _parameter_aliases

            saved = {key[len(prefix) :].rsplit(".", 1)[0] for key in keys if key.startswith(prefix)}
            aliases = _parameter_aliases(model)
            for parameter in model.parameters():
                if not parameter.requires_grad or id(parameter) not in adam_parameters:
                    continue
                names = aliases.get(id(parameter), [])
                text_names = [name for name in names if name.startswith("model.language_model.")]
                if text_names and saved.isdisjoint(names):
                    raise ValueError(f"Missing dense text Adam checkpoint state for {text_names[0]}")
        with inactive_vision_template(model, keys) as inactive:
            if inactive:
                self.logger.info(
                    f"Restoring text checkpoint with {len(inactive)} unused vision parameters without Adam state"
                )
            return original(self, path, model, optimizers, scheduler, progress, dataloader)

    CheckpointManager.load_from_path = load
