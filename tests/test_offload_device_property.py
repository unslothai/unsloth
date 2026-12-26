"""While embed_tokens is offloaded, model.device must report the decoder device, not the CPU."""

import ast, os
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VISION = os.path.join(HERE, "unsloth", "models", "vision.py")


def _load_pinner():
    src = open(VISION, encoding = "utf-8").read()
    mod = ast.parse(src)
    for node in mod.body:
        if isinstance(node, ast.FunctionDef) and node.name == "_pin_device_to_decoder":
            ns = {"torch": torch}
            exec(ast.get_source_segment(src, node), ns)
            return ns["_pin_device_to_decoder"]
    raise AssertionError("_pin_device_to_decoder not found in vision.py")


pin = _load_pinner()
# "meta" cannot stand in for the accelerator: it means an unplaced parameter, which the pinner skips.
# Without CUDA the decoder is tagged "cuda" and _Base.parameters reports the tag as its device.
DECODER = "cuda"
_REAL = torch.cuda.is_available()


class _Placed:
    """A parameter seen through a placement tag; only .device is read by the pinner."""

    def __init__(self, param, device):
        self._param, self.device = param, torch.device(device)

    def __getattr__(self, name):
        return getattr(self._param, name)


class _Base(nn.Module):
    """Stands in for transformers' ModuleUtilsMixin.device: first parameter wins."""

    @property
    def device(self):
        return next(self.parameters()).device

    def parameters(self, recurse = True):
        for param in super().parameters(recurse):
            tag = param.__dict__.get("_test_device")
            yield param if tag is None else _Placed(param, tag)


def _move(module, device):
    if device == "cuda" and not _REAL:
        for param in module.parameters():
            param._test_device = device
    else:
        for param in module.parameters():
            param.__dict__.pop("_test_device", None)
        module.to(device)


def _model(cls, decoder_device = DECODER):
    model = cls()
    model.embed_tokens = nn.Embedding(32, 8)
    model.layer = nn.Linear(8, 8, bias = False)
    _move(model.layer, decoder_device)
    return model


def test_reports_decoder_device_while_offloaded():
    class _M(_Base):
        pass

    model = _model(_M)
    assert model.device.type == "cpu", "embedding must be first, or the repro is not reproduced"
    assert pin(model) is True
    assert model.device.type == DECODER, model.device


def test_untouched_model_of_same_class_is_unaffected():
    # The property lives on the class, so a non-offloaded instance must keep the stock answer.
    class _M(_Base):
        pass

    pin(_model(_M))
    assert _model(_M).device.type == "cpu"


def test_whole_model_on_cpu_falls_back():
    class _M(_Base):
        pass

    model = _model(_M, decoder_device = "cpu")
    pin(model)
    assert model.device.type == "cpu", model.device


def test_follows_a_later_move():
    class _M(_Base):
        pass

    model = _model(_M, decoder_device = "cpu")
    pin(model)
    _move(model.layer, DECODER)
    assert model.device.type == DECODER, model.device


def test_flag_adds_no_parameters_or_state():
    class _M(_Base):
        pass

    model = _model(_M)
    before = list(model.state_dict())
    pin(model)
    assert list(model.state_dict()) == before
    assert [n for n, _ in model.named_parameters()] == ["embed_tokens.weight", "layer.weight"]


def test_repeated_pin_is_idempotent():
    class _M(_Base):
        pass

    model = _model(_M)
    pin(model)
    pin(model)
    assert model.device.type == DECODER, model.device


def test_an_unplaced_meta_parameter_is_never_reported():
    # A meta parameter is one the loader has not placed yet; reporting it would send inputs to meta.
    class _M(_Base):
        pass

    model = _M()
    model.embed_tokens = nn.Embedding(32, 8)
    model.pending = nn.Linear(8, 8, bias = False).to("meta")
    model.layer = nn.Linear(8, 8, bias = False)
    _move(model.layer, DECODER)
    assert pin(model) is True
    assert model.device.type == DECODER, model.device

    only_meta = _M()
    only_meta.embed_tokens = nn.Embedding(32, 8)
    only_meta.pending = nn.Linear(8, 8, bias = False).to("meta")
    pin(only_meta)
    assert only_meta.device.type == "cpu", only_meta.device


def test_class_without_device_property_is_left_alone():
    class _M(nn.Module):
        pass

    assert pin(_model(_M)) is False


def test_a_trained_embedding_reports_the_decoder_without_counting_as_offloaded():
    # get_peft_model with embed_tokens trained leaves the original table first and on the CPU.
    class _M(_Base):
        pass

    model = _model(_M)
    assert pin(model, "_unsloth_embedding_on_cpu") is True
    assert model.device.type == DECODER, model.device
    assert not hasattr(model, "_unsloth_embedding_offloaded")


if __name__ == "__main__":
    test_reports_decoder_device_while_offloaded()
    print("[PASS] offloaded model reports the decoder device")
    test_untouched_model_of_same_class_is_unaffected()
    print("[PASS] non-offloaded instance of the same class unaffected")
    test_whole_model_on_cpu_falls_back()
    print("[PASS] all-cpu model falls back to the stock answer")
    test_follows_a_later_move()
    print("[PASS] a later .to() move is followed")
    test_flag_adds_no_parameters_or_state()
    print("[PASS] no extra parameters or state_dict keys")
    test_repeated_pin_is_idempotent()
    print("[PASS] repeated pin is idempotent")
    test_an_unplaced_meta_parameter_is_never_reported()
    print("[PASS] an unplaced meta parameter is never reported")
    test_class_without_device_property_is_left_alone()
    print("[PASS] a class with no device property is left alone")
    print("OK: model.device reports the decoder device while the embedding is offloaded")
