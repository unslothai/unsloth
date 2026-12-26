# SPDX-License-Identifier: AGPL-3.0-only

import re
import textwrap


def _rl_source() -> str:
    import inspect
    from unsloth.models import rl
    return inspect.getsource(rl)


def _config_post_snippet() -> str:
    src = _rl_source()
    match = re.search(r"RLConfig_post = \(\n(.*?)\n    \)\n", src, re.S)
    assert match is not None, "RLConfig_post assignment not found"
    return eval("(\n" + match.group(1) + "\n)", {"__builtins__": {}})


class _Config:
    def __init__(
        self,
        gradient_checkpointing = True,
        kwargs = None,
    ):
        self.gradient_checkpointing = gradient_checkpointing
        self.gradient_checkpointing_kwargs = kwargs


def _run_post(config):
    snippet = textwrap.dedent(_config_post_snippet())
    body = "def _post(self):\n" + textwrap.indent(snippet, "    ")
    ns = {}
    exec(compile(body, "<RLConfig_post>", "exec"), ns)
    ns["_post"](config)
    return config


def test_a_config_that_never_set_the_kwargs_gets_reentrant_pinned():
    # transformers would otherwise fill in use_reentrant=False.
    config = _run_post(_Config(kwargs = None))
    assert config.gradient_checkpointing_kwargs == {"use_reentrant": True}


def test_an_explicit_false_is_overridden():
    config = _run_post(_Config(kwargs = {"use_reentrant": False}))
    assert config.gradient_checkpointing_kwargs == {"use_reentrant": True}


def test_other_checkpoint_kwargs_are_preserved():
    config = _run_post(_Config(kwargs = {"determinism_check": "none"}))
    assert config.gradient_checkpointing_kwargs == {
        "determinism_check": "none",
        "use_reentrant": True,
    }


def test_a_config_asking_for_context_fn_is_left_alone():
    # torch raises on `context_fn`/`debug` unless use_reentrant=False.
    sentinel = object()
    config = _run_post(_Config(kwargs = {"use_reentrant": False, "context_fn": sentinel}))
    assert config.gradient_checkpointing_kwargs == {
        "use_reentrant": False,
        "context_fn": sentinel,
    }


def test_a_config_asking_for_debug_is_left_alone():
    config = _run_post(_Config(kwargs = {"use_reentrant": False, "debug": True}))
    assert config.gradient_checkpointing_kwargs == {"use_reentrant": False, "debug": True}


def test_a_falsy_debug_does_not_block_the_pin():
    config = _run_post(_Config(kwargs = {"debug": False}))
    assert config.gradient_checkpointing_kwargs == {"debug": False, "use_reentrant": True}


def test_checkpointing_off_is_left_completely_alone():
    config = _run_post(_Config(gradient_checkpointing = False, kwargs = None))
    assert config.gradient_checkpointing_kwargs is None


def test_the_pin_is_not_gated_on_a_trl_version():
    src = _rl_source()
    match = re.search(r"RLConfig_post = \(\n(.*?)\n    \)\n", src, re.S)
    assert match is not None
    preceding = src[: match.start()]
    tail = preceding[-600:]
    assert 'Version("0.27.0")' not in tail, (
        "RLConfig_post is gated on a TRL version again; older TRL leaves "
        "gradient_checkpointing_kwargs as None and transformers then picks "
        "use_reentrant=False for it"
    )


def test_the_snippet_pins_true_rather_than_deleting_the_key():
    snippet = _config_post_snippet()
    assert "use_reentrant'] = True" in snippet or '"use_reentrant"] = True' in snippet, snippet
    assert "del " not in snippet, (
        "deleting the key is not enough: a config that never set it leaves "
        "None, and transformers substitutes False"
    )


class _RenamedConfig(_Config):
    def __init__(self, kwargs = None):
        super().__init__(kwargs = kwargs)
        self.activation_checkpointing_kwargs = kwargs


def test_the_pin_reaches_activation_checkpointing_kwargs():
    config = _run_post(_RenamedConfig(kwargs = None))
    assert config.activation_checkpointing_kwargs == {"use_reentrant": True}
    assert config.gradient_checkpointing_kwargs == {"use_reentrant": True}
