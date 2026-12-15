# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""patch_functions rewrites comments in a trainer's __init__ with `#` regexes. A `#` inside a string
literal (TRL 1.x warnings carry "(peft#3340)" and docs URL anchors) must not be treated as a comment."""

import importlib.util
import sys
import textwrap


# Shaped after TRL 1.20 GRPOTrainer.__init__ / SDPOTrainer.__init__.
_TRL_SOURCE = """
class HashTrainer:
    def __init__(self, model, args):
        self.args = args
        self.use_vllm = args.use_vllm
        # A real comment (with brackets) that patch_functions rewrites.
        self.warning = (
            "PEFT<0.20.0 can't add a frozen reference adapter (peft#3340), so the reference log probs "
            "are computed from the base model (adapters disabled). "
        )
        self.url = "(see https://huggingface.co/docs/trl/main/en/paper_index#group-sequence-policy-optimization)."
        self.fmt = f"{args.loss_type} (see #anchor)"
        if self.use_vllm:
            # A whole-line comment (stripped).
            self.vllm_note = "(see https://huggingface.co/docs/trl/main/en/paper_index#sleep-mode)."  # trailing
            self.vllm_mode = args.vllm_mode
        else:
            self.vllm_mode = None
"""


def _patched_source(tmp_path, vllm_string = True):
    from unsloth.models.rl import patch_functions

    trl_source = textwrap.dedent(_TRL_SOURCE)
    if not vllm_string:
        trl_source = trl_source.replace("#sleep-mode", "")
    path = tmp_path / f"hash_trainer_source_{int(vllm_string)}.py"
    path.write_text(trl_source)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return patch_functions(module.HashTrainer, "hash_trainer", "HashTrainer", [], [])


def test_hash_inside_warning_strings_keeps_brackets(tmp_path):
    # Reached on TRL 1.20 GRPO / RLOO / DPO / KTO: the source still compiles, but the old comment
    # rewrite turned "(peft#3340), ... (adapters disabled)" into "(peft#3340], ... [adapters disabled]".
    source = _patched_source(tmp_path, vllm_string = False)
    compile(source, "UnslothHashTrainer", "exec")
    assert "(peft#3340), so the reference log probs" in source
    assert "(adapters disabled). " in source
    assert "paper_index#group-sequence-policy-optimization)." in source
    assert "# A real comment [with brackets] that patch_functions rewrites." in source


def test_hash_inside_strings_survives_comment_rewrites(tmp_path):
    source = _patched_source(tmp_path)
    assert source is not None
    compile(source, "UnslothHashTrainer", "exec")

    for literal in (
        '"PEFT<0.20.0 can\'t add a frozen reference adapter (peft#3340), so the reference log probs "',
        '"are computed from the base model (adapters disabled). "',
        '"(see https://huggingface.co/docs/trl/main/en/paper_index#group-sequence-policy-optimization)."',
        'f"{args.loss_type} (see #anchor)"',
        '"(see https://huggingface.co/docs/trl/main/en/paper_index#sleep-mode)."',
    ):
        assert literal in source, literal

    # Real comments are still handled as before.
    assert "# A real comment [with brackets] that patch_functions rewrites." in source
    assert "A whole-line comment" not in source
    assert "# trailing" not in source
    assert "\x00" not in source


def test_mask_offsets_survive_form_feed_and_line_separator():
    from unsloth.models.rl import _HASH_IN_STRING, _mask_hash_in_strings
    for sep in ("\x0c", "\u2028"):
        source = f'a = "x{sep}y"\nb = "p#q"  # c\n'
        masked = _mask_hash_in_strings(source)
        assert masked == source.replace("p#q", f"p{_HASH_IN_STRING}q"), repr(masked)
