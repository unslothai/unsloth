"""Shape routing shared by CPU admission and device runtime."""


def select_route(
    b,
    h,
    kv,
    s,
    d = 128,
):
    if any(type(x) is not int for x in (b, h, kv, s, d)):
        raise ValueError("integer attention dimensions required")
    if d == 64:
        if b in (1, 2, 4) and (h, kv) in ((14, 2), (9, 3), (15, 5)) and 1 <= s <= 2048:
            return "head64"
        raise ValueError("unsupported D64 model geometry or sequence length")
    if (
        any(type(x) is not int for x in (b, h, kv, s, d))
        or b not in (1, 2, 4)
        or not 1 <= s <= 8192
        or d != 128
        or not 1 <= kv <= 8
        or not 1 <= h <= 64
        or h % kv
        or (h // kv not in (2, 4, 5, 8) and (h, kv) != (12, 2))
        or ((h, kv) == (12, 2) and s > 2048)
    ):
        raise ValueError(
            "streaming requires B1/B2/B4, D128, S1..8192 and supported Qwen3 GQA geometry"
        )
    return "short" if (h, kv) == (32, 8) and s <= 768 else "general"
