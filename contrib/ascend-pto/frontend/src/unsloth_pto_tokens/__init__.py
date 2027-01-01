"""Optional token generation on a model, with lazy Ascend backend discovery."""


def generate_tokens(
    model,
    input_ids,
    *,
    controller = None,
    **generation_kwargs,
):
    """Use the model's existing generate unless its prepared token-only controller is supplied.

    Controller construction, source-qualified kernels, quantization and device admission
    are provided by the optional backend. This entry never imports a device extension
    or changes the model when the backend is absent.
    """
    if controller is None:
        return model.generate(input_ids, **generation_kwargs)
    if getattr(controller, "model", None) is not model:
        raise ValueError("the decoder controller belongs to a different model")
    generate = getattr(controller, "generate_tokens", None)
    if generate is None:
        return model.generate(input_ids, **generation_kwargs)
    return generate(input_ids, **generation_kwargs)
