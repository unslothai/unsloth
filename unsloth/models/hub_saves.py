# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Files that Trainer's own list leaves out of the uploads during training (`push_to_hub = True`)."""

import functools
import os
import shutil


def copy_for_hub(trainer, checkpoint_folder, names):
    """Copies `names` from the checkpoint into the folder that is uploaded. False: skip this upload."""
    # Only the main process has push_in_progress.
    if not trainer.is_world_process_zero() or trainer.args.hub_strategy == "end":
        return True
    running = trainer.push_in_progress is not None and not trainer.push_in_progress.is_done()
    if running and not trainer.args.hub_always_push:
        # Trainer asks again: an upload that ends in between would go out with the previous head.
        return False
    for name in names:
        saved = os.path.join(checkpoint_folder, name)
        if os.path.isfile(saved):
            shutil.copy(saved, os.path.join(trainer.args.output_dir, name))
    return True


def upload_mtp_head_during_training():
    """A LoRA checkpoint keeps the trained MTP head in files of its own beside the adapter."""
    from transformers import Trainer

    original = Trainer._push_from_checkpoint
    if getattr(original, "_unsloth_uploads_mtp_head", False):
        return

    @functools.wraps(original)
    def _push_from_checkpoint(self, checkpoint_folder):
        from ..save import _attached_mtp_head
        if _attached_mtp_head(self.model) is not None and not copy_for_hub(
            self, checkpoint_folder, ("mtp_head.safetensors", "mtp_head.json")
        ):
            return
        return original(self, checkpoint_folder)

    _push_from_checkpoint._unsloth_uploads_mtp_head = True
    Trainer._push_from_checkpoint = _push_from_checkpoint
