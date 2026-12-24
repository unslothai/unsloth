# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""A small random NemoChonk checkpoint in the released layout, and a second implementation of the model in float64
that reads it one token at a time and shares no code with unsloth/models/nemochonk."""

import json
import math
import os

import torch
from safetensors.torch import load_file, save_file

PARAMS = json.loads(
    r"""{"dim": 3072, "n_layers": 72, "head_dim": 256, "hidden_dim": 12288, "n_heads": 16, "n_kv_heads": 1, "rope_theta": 10000.0, "norm_eps": 1e-05, "vocab_size": 262144, "tied_embeddings": false, "max_position_embeddings": 1048576, "ragged_attention": null, "nope": "nope", "softmax_tanh_gating": null, "llama_4_scaling": null, "q_lora_rank": null, "qk_rope_head_dim": null, "qk_nope_head_dim": null, "kv_lora_rank": null, "v_head_dim": null, "ssmax_scaling": false, "lerope": false, "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128, "rope_head_dim": 0, "match_nope": true, "ssmax_scaling": false, "norm_eps": 1e-06, "sharing": "off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off", "fp8_indexer": true, "fp8_kv_cache": true}, "yarn": null, "kv_sharing": null, "moe": {"expert_parallel": 1, "expert_model_parallel": 1, "route_every_n": 1, "first_k_dense_replace": 0, "num_experts": 512, "num_experts_per_tok": 10, "num_expert_groups": 1, "num_expert_groups_per_tok": 1, "routed_scale": 3.16, "expert_hidden_dim": 4096, "num_shared_experts": 1, "expert_latent_dim": 768, "expert_latent_rms_norm": true, "shortcut_moe_pos1": true, "experts_fake_quant": "mxfp4", "renorm_strategy": "NORMALIZED_SIGMOID", "use_load_balancing_bias": true, "router_bias_space": "score"}, "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-", "layer_naming_convention": "megatron", "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16.0, "unemb_logits_in_fp32": true, "gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "output_gate": "mamba2", "decay": {"activation": "softplus", "lower_bound": null}, "num_householder": 3}, "residual": {"residual_discount": null, "wide_residual": {"num_residuals": 3, "wide_embedding": false, "write_init_scale": 0.01, "retention": {"init": 0.999, "max_forget": 0.1}}}, "quantization": {"qscheme_act": "BLOCK", "qformat_weight": "fp8_e4m3", "qdynamic_act": true, "qscheme_weight": "BLOCK", "use_ue8m0_for_qscales": true, "block_size_out": 1, "block_size_in": 32, "quantize_kv_a": false, "qformat_act": "fp8_e4m3", "quantize_attn_projections": true, "quantize_indexer_q_projection": true}}"""
)


def params(
    dim = 64,
    experts = 8,
    topk = 3,
    pattern = "M-M*EME*E",
    idx_topk = 12,
    heads = 2,
):
    p = json.loads(json.dumps(PARAMS))
    p.update(
        dim = dim,
        n_layers = len(pattern),
        head_dim = 32,
        hidden_dim = 96,
        n_heads = 4,
        hybrid_layer_pattern = pattern,
        vocab_size = p["vocab_size"],
    )
    p["dsa"].update(topk = idx_topk, sharing = ",".join("full" if c == "*" else "off" for c in pattern))
    p["moe"].update(
        num_experts = experts, num_experts_per_tok = topk, expert_hidden_dim = 128, expert_latent_dim = 32
    )
    p["gdp"].update(n_qk_heads = heads, n_v_heads = heads)
    return p


def make(
    out,
    p,
    seed = 0,
):
    torch.manual_seed(seed)
    B = torch.bfloat16
    t = {}
    d = p["dim"]
    g = p["gdp"]
    h, r = g["n_qk_heads"], g["num_householder"]
    dk, dv = g["qk_head_dim"], g["v_head_dim"]
    m = p["moe"]

    def W(
        n,
        o,
        i,
        s = 1.0,
    ):
        t[n] = (torch.randn(o, i) * s / i**0.5).to(B)

    def V(n, x):
        t[n] = x.to(B)

    def norm(n, k):
        V(n, 1 + 0.2 * torch.randn(k))

    def fp8(n, o, i):
        W(n + ".weight", o, i)
        a = t[n + ".weight"].float().view(o, i // 32, 32).abs().amax(-1)
        t[n + ".qscale_weight"] = torch.exp2(torch.ceil(torch.log2(a / 448)))

    W("tok_embeddings.weight", p["vocab_size"], d, d**0.5)
    W("output.weight", p["vocab_size"], d)
    norm("norm.weight", d)
    V("wide_residual_readout.read_logit", torch.randn(3))
    from_mixer = None
    for s, c in enumerate(p["hybrid_layer_pattern"]):
        L = f"layers.{s}."
        if c in "M*":
            from_mixer = s
            norm(L + "attention_norm.weight", d)
            V(L + "attention_connection.reader.read_logit", torch.randn(3))
            V(L + "attention_connection.writer.write_logit", torch.randn(3))
            V(L + "attention_connection.writer.discount.retention_logit", torch.randn(3) * 3)
        if c == "M":
            A = L + "attention."
            W(A + "wq.weight", h * dk, d)
            W(A + "wk.weight", h * r * dk, d)
            W(A + "wv.weight", h * r * dv, d)
            W(A + "wo_gate.weight", h * dv, d)
            W(A + "wo.weight", d, h * dv)
            W(A + "w_beta.weight", h * r, d)
            W(A + "w_decay.weight", h, d)
            V(A + "decay.A_log", torch.randn(h))
            V(A + "decay.dt_bias", torch.randn(h) - 3)
            norm(A + "o_norm.weight", h * dv)
            for x, k in (("q", h * dk), ("k", h * r * dk), ("v", h * r * dv)):
                V(A + x + "_conv1d.weight", torch.randn(k, 4) * 0.6)
        if c == "*":
            A = L + "attention."
            H = p["n_heads"] * p["head_dim"]
            ih, idim = p["dsa"]["n_heads"], p["dsa"]["head_dim"]
            fp8(A + "wq", H, d)
            fp8(A + "wk", p["head_dim"], d)
            fp8(A + "wv", p["head_dim"], d)
            fp8(A + "wo", d, H)
            fp8(A + "indexer.wq_b", ih * idim, d)
            W(A + "indexer.wk.weight", idim, d)
            W(A + "indexer.weights_proj.weight", ih, d)
            for n, k in (("q_input_norm", d), ("k_norm", idim)):
                norm(A + f"indexer.{n}.weight", k)
                V(A + f"indexer.{n}.bias", torch.randn(k) * 0.1)
        if c in "-E":
            # the release stores an MoE under its mixer's index, a dense MLP under its own
            L = f"layers.{from_mixer if c=='E' else s}."
            norm(L + "ffn_norm.weight", d)
            V(L + "ffn_connection.reader.read_logit", torch.randn(3))
            V(L + "ffn_connection.writer.write_logit", torch.randn(3))
            V(L + "ffn_connection.writer.discount.retention_logit", torch.randn(3) * 3)
        if c == "-":
            fp8(L + "ffn.ffn.w1", p["hidden_dim"], d)
            fp8(L + "ffn.ffn.w2", d, p["hidden_dim"])
        if c == "E":
            I, Z, E = m["expert_hidden_dim"], m["expert_latent_dim"], m["num_experts"]
            fp8(L + "shared_experts.w1", I, d)
            fp8(L + "shared_experts.w2", d, I)
            W(L + "gate.weight", E, d, 3.0)
            t[L + "router_biases"] = torch.randn(E) * 0.05
            W(L + "routed_expert_down_proj.weight", Z, d)
            W(L + "routed_expert_up_proj.weight", d, Z)
            norm(L + "routed_expert_norm.weight", Z)
            norm(L + "shortcut_moe_pre_norm.weight", d)
            V(L + "shortcut_moe_reader.read_logit", torch.randn(3))
            for e in range(E):
                for w, o, i in (("w1", I, Z), ("w2", Z, I)):
                    t[L + f"experts.{e}.{w}.weight"] = torch.randint(
                        0, 256, (o, i // 2), dtype = torch.uint8
                    )
                    t[L + f"experts.{e}.{w}.weight_scale"] = torch.randint(
                        121, 124, (o, i // 32), dtype = torch.uint8
                    )
    os.makedirs(out, exist_ok = True)
    json.dump(p, open(out + "/params.json", "w"), indent = 1)
    save_file({k: v.contiguous() for k, v in t.items()}, out + "/consolidated.safetensors")


F4 = [0, 0.5, 1, 1.5, 2, 3, 4, 6]
F4 = torch.tensor(F4 + [-x for x in F4], dtype = torch.float64)


def mx(w, s):
    n = torch.stack([w & 15, w >> 4], -1).flatten(1).long()
    return F4[n] * torch.exp2(s.double() - 127).repeat_interleave(32, 1)


def run(
    path,
    ids,
    grid = True,
):
    p = json.load(open(path + "/params.json"))
    T = load_file(path + "/consolidated.safetensors")

    def w(n):
        x = T[n].double()
        q = n[:-6] + "qscale_weight"
        if grid and n.endswith(".weight") and q in T:
            s = T[q].repeat_interleave(32, 1)
            x = ((T[n].float() / s).to(torch.float8_e4m3fn).float() * s).double()
        return x

    sg = torch.sigmoid
    eps = p["norm_eps"]
    clamp = p["squared_relu_tanh_clamp_scale"]
    rms = lambda x, g: g * x / torch.sqrt((x * x).mean() + eps)
    ln = lambda x, a, b, e: a * (x - x.mean()) / torch.sqrt(((x - x.mean()) ** 2).mean() + e) + b
    act = lambda x: torch.clamp(clamp * torch.tanh(x / clamp), min = 0) ** 2
    unit = lambda x: x / torch.sqrt((x * x).sum(-1, keepdim = True) + 1e-6)
    pat = p["hybrid_layer_pattern"]
    g = p["gdp"]
    h, r, dk, dv = g["n_qk_heads"], g["num_householder"], g["qk_head_dim"], g["v_head_dim"]
    m = p["moe"]
    st = {}
    out = []
    for tok in ids:
        e = w("tok_embeddings.weight")[tok]
        S = [e.clone() for _ in range(3)]
        read = lambda n: sum(sg(w(n)[i]) * S[i] for i in range(3))

        def write(c, u):
            nonlocal S
            keep = 1 - p["residual"]["wide_residual"]["retention"]["max_forget"] * sg(
                -w(c + ".writer.discount.retention_logit")
            )
            gain = 2 * sg(w(c + ".writer.write_logit"))
            S = [S[i] * keep[i] + gain[i] * u for i in range(3)]

        s = 0
        while s < len(pat):
            L = f"layers.{s}."
            moe = s + 1 < len(pat) and pat[s + 1] == "E"
            dense = s + 1 < len(pat) and pat[s + 1] == "-"
            if moe:
                sc = rms(
                    read(L + "shortcut_moe_reader.read_logit"),
                    w(L + "shortcut_moe_pre_norm.weight"),
                )
            x = rms(
                read(L + "attention_connection.reader.read_logit"), w(L + "attention_norm.weight")
            )
            A = L + "attention."
            if pat[s] == "M":
                raw = [w(A + f"w{c}.weight") @ x for c in "qkv"]
                z = st.setdefault(
                    s,
                    {
                        "win": [[torch.zeros_like(a) for a in raw]] * 3,
                        "M": torch.zeros(h, dv, dk, dtype = torch.float64),
                    },
                )
                win = z["win"] + [raw]
                z["win"] = win[1:]
                q, k, v = [
                    torch.nn.functional.silu(
                        sum(w(A + f"{c}_conv1d.weight")[:, j] * win[j][i] for j in range(4))
                    )
                    for i, c in enumerate("qkv")
                ]
                q, k, v = unit(q.view(h, dk)), unit(k.view(h, r, dk)), v.view(h, r, dv)
                beta = sg(w(A + "w_beta.weight") @ x).view(h, r)
                dec = torch.exp(
                    -torch.exp(w(A + "decay.A_log"))
                    * torch.log1p(torch.exp(w(A + "w_decay.weight") @ x + w(A + "decay.dt_bias")))
                )
                o = []
                for a in range(h):
                    M = z["M"][a] * dec[a]
                    for j in range(r):
                        M = M + beta[a, j] * torch.outer(v[a, j] - M @ k[a, j], k[a, j])
                    z["M"][a] = M
                    o.append(M @ q[a] / math.sqrt(dk))
                gate = torch.nn.functional.silu(w(A + "wo_gate.weight") @ x)
                o = torch.stack([o[a] * gate[a * dv : (a + 1) * dv] for a in range(h)])
                o = (o / torch.sqrt((o * o).mean(-1, keepdim = True) + eps)).flatten() * w(
                    A + "o_norm.weight"
                )
                u = w(A + "wo.weight") @ o
            else:
                z = st.setdefault(s, {"k": [], "v": [], "i": []})
                D = p["dsa"]
                H, hd = p["n_heads"], p["head_dim"]
                z["k"].append(w(A + "wk.weight") @ x)
                z["v"].append(w(A + "wv.weight") @ x)
                I = A + "indexer."
                z["i"].append(
                    ln(
                        w(I + "wk.weight") @ x,
                        w(I + "k_norm.weight"),
                        w(I + "k_norm.bias"),
                        D["norm_eps"],
                    )
                )
                iq = (
                    w(I + "wq_b.weight")
                    @ ln(x, w(I + "q_input_norm.weight"), w(I + "q_input_norm.bias"), D["norm_eps"])
                ).view(D["n_heads"], -1)
                iw = w(I + "weights_proj.weight") @ x
                n = len(z["k"])
                pick = list(range(n))
                if n > D["topk"]:
                    sc_ = [
                        float(
                            sum(
                                iw[a] * max(float(iq[a] @ z["i"][j]), 0.0)
                                for a in range(D["n_heads"])
                            )
                        )
                        for j in range(n)
                    ]
                    pick = sorted(range(n), key = lambda j: -sc_[j])[: D["topk"]]
                K, Vv = (
                    torch.stack([z["k"][j] for j in pick]),
                    torch.stack([z["v"][j] for j in pick]),
                )
                q = (w(A + "wq.weight") @ x).view(H, hd)
                u = w(A + "wo.weight") @ torch.cat(
                    [torch.softmax(K @ q[a] / math.sqrt(hd), 0) @ Vv for a in range(H)]
                )
            write(L + "attention_connection", u)
            s += 1
            if dense or moe:
                C = L if moe else f"layers.{s}."
                y = rms(read(C + "ffn_connection.reader.read_logit"), w(C + "ffn_norm.weight"))
                if dense:
                    u = w(C + "ffn.ffn.w2.weight") @ act(w(C + "ffn.ffn.w1.weight") @ y)
                else:
                    u = w(C + "shared_experts.w2.weight") @ act(
                        w(C + "shared_experts.w1.weight") @ y
                    )
                    pr = sg(w(C + "gate.weight") @ sc)
                    top = sorted(
                        range(m["num_experts"]),
                        key = lambda j: -float(pr[j] + w(C + "router_biases")[j]),
                    )[: m["num_experts_per_tok"]]
                    tot = sum(pr[j] for j in top)
                    l = w(C + "routed_expert_down_proj.weight") @ sc
                    mix = 0
                    for j in top:
                        E = C + f"experts.{j}."
                        mix = mix + pr[j] / tot * m["routed_scale"] * (
                            mx(T[E + "w2.weight"], T[E + "w2.weight_scale"])
                            @ act(mx(T[E + "w1.weight"], T[E + "w1.weight_scale"]) @ l)
                        )
                    u = u + w(C + "routed_expert_up_proj.weight") @ rms(
                        mix, w(C + "routed_expert_norm.weight")
                    )
                write(C + "ffn_connection", u)
                s += 1
        out.append(
            w("output.weight") @ rms(read("wide_residual_readout.read_logit"), w("norm.weight"))
        )
    return torch.stack(out)
