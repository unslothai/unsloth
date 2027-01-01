from collections import Counter
import types


def install(
    model,
    rt,
    groups = ("norm", "mlp"),
):
    """Replace only selected modules in this model; uninstall restores each method."""
    groups = tuple(groups)
    if (
        not groups
        or len(set(groups)) != len(groups)
        or any(g not in ("norm", "mlp") for g in groups)
    ):
        raise ValueError("unsupported operator groups")
    family = getattr(model.config, "model_type", None)
    contracts = {
        "qwen3": ("Qwen3RMSNorm", "Qwen3MLP", 4),
        "qwen2": ("Qwen2RMSNorm", "Qwen2MLP", 2),
        "llama": ("LlamaRMSNorm", "LlamaMLP", 2),
    }
    if family not in contracts:
        raise ValueError("unsupported operator architecture")
    norm_name, mlp_name, norms_per_layer = contracts[family]
    inherited = object()
    records = []
    counts = Counter()
    for module in model.modules():
        if type(module).__name__ == norm_name and "norm" in groups:
            if module.weight.requires_grad:
                raise ValueError("trainable RMSNorm weights not supported")
            original = module.forward

            def norm_forward(
                m,
                x,
                _original = original,
            ):
                if not rt.active():
                    rt.counts["native_bypass_norm"] += 1
                    return _original(x)
                return Norm.apply(x.contiguous(), m.weight, m.variance_epsilon, rt)

            records.append(
                (
                    module,
                    vars(module).get("forward", inherited),
                    types.MethodType(norm_forward, module),
                )
            )
            counts["norm_modules"] += 1
        elif type(module).__name__ == mlp_name and "mlp" in groups:
            original = module.forward

            def mlp_forward(
                m,
                x,
                _original = original,
            ):
                if not rt.active():
                    rt.counts["native_bypass_mlp"] += 1
                    return _original(x)
                return m.down_proj(SiluUp.apply(m.gate_proj(x), m.up_proj(x), rt))

            records.append(
                (
                    module,
                    vars(module).get("forward", inherited),
                    types.MethodType(mlp_forward, module),
                )
            )
            counts["mlp_modules"] += 1
    expected = {
        key: value
        for key, value in (
            ("norm_modules", norms_per_layer * model.config.num_hidden_layers + 1),
            ("mlp_modules", model.config.num_hidden_layers),
        )
        if key.split("_")[0] in groups
    }
    if counts != expected:
        raise ValueError(f"unsupported {family} module coverage {counts}")

    def assign(module, method):
        if method is inherited:
            if "forward" in vars(module):
                del module.forward
        else:
            module.forward = method

    def switch(enabled):
        touched = []
        try:
            for module, original, wrapper in records:
                touched.append((module, vars(module).get("forward", inherited)))
                assign(module, wrapper if enabled else original)
        except BaseException:
            for module, previous in reversed(touched):
                assign(module, previous)
            raise

    switch(True)
    selection = {"enabled": True, "closed": False}

    def set_enabled(enabled):
        if selection["closed"]:
            raise RuntimeError("operator selection already uninstalled")
        enabled = bool(enabled)
        if enabled == selection["enabled"]:
            return
        if not enabled:
            rt.drain()
        switch(enabled)
        selection["enabled"] = enabled

    def uninstall():
        if selection["closed"]:
            return
        rt.drain()
        if selection["enabled"]:
            switch(False)
        selection["enabled"] = False
        selection["closed"] = True

    uninstall.set_enabled = set_enabled
    uninstall.selection = selection
    return uninstall, dict(counts)
