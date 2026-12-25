# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""PrefixGrouper layout for prompts that hold media: rows share a prefix only when their row_key is equal, and
the layout returns the source (row, column) of every flat token for per-token side inputs (CPU)."""

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch

_UTILS = Path(__file__).resolve().parents[1] / "unsloth" / "utils"


def _load():
    pkg_name = "_pg_row_key_test_pkg"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(_UTILS)]
        sys.modules[pkg_name] = pkg
    for name in ("prefix_grouper_kernel", "prefix_grouper"):
        full = f"{pkg_name}.{name}"
        if full not in sys.modules:
            spec = importlib.util.spec_from_file_location(full, _UTILS / f"{name}.py")
            module = importlib.util.module_from_spec(spec)
            sys.modules[full] = module
            spec.loader.exec_module(module)
    return sys.modules[f"{pkg_name}.prefix_grouper"]


pg = _load()
PAD = 0
BUILDERS = [pg.build_group_layout, pg._build_group_layout_reference]


def _rows(
    prompts,
    completions,
    left_packed = True,
):
    """Rows [prompt | completion], one per (prompt, completion) pair; returns ids, left-pad counts, width."""
    P = max(len(p) for p in prompts)
    C = max(len(c) for c in completions)
    ids = torch.full((len(prompts), P + C), PAD, dtype = torch.long)
    lp = torch.zeros(len(prompts), dtype = torch.long)
    for r, (p, c) in enumerate(zip(prompts, completions)):
        row = list(p) + list(c)
        if left_packed:
            ids[r, : len(row)] = torch.tensor(row)
            lp[r] = P - len(p)
        else:  # TRL's layout: prompt left-padded, completion right-padded
            ids[r, P - len(p) : P] = torch.tensor(p)
            ids[r, P : P + len(c)] = torch.tensor(c)
    return ids, lp, C


@pytest.mark.parametrize("build", BUILDERS)
def test_equal_tokens_split_by_row_key(build):
    """Four rows with one prompt's tokens: two images -> two groups, each prefix stored once."""
    prompt = [5, 9, 9, 9, 6]
    ids, lp, C = _rows([prompt] * 4, [[11, 12], [13], [14, 15, 16], [17]])
    plain = build(ids, C, PAD, 2, lp, apply_tokr_gate = False)
    assert plain.group_sizes == (1, (4,))
    keyed = build(ids, C, PAD, 2, lp, apply_tokr_gate = False, row_key = torch.tensor([0, 0, 1, 1]))
    assert keyed.group_sizes == (2, (2, 2))
    assert keyed.prefix_rows.tolist() == [0, 2]
    assert keyed.flat_ids.shape[1] == 2 * len(prompt) + 7
    # Equal keys change nothing.
    same = build(
        ids, C, PAD, 2, lp, apply_tokr_gate = False, row_key = torch.zeros(4, dtype = torch.long)
    )
    assert torch.equal(same.flat_ids, plain.flat_ids) and same.group_sizes == plain.group_sizes


@pytest.mark.parametrize("build", BUILDERS)
@pytest.mark.parametrize("left_packed", [True, False])
def test_source_map_reads_back_the_stream(build, left_packed):
    """src_rows / src_cols index the input rows token for token, and prefix_rows the rows the prefixes came from."""
    g = torch.Generator().manual_seed(0)
    prompts, comps, keys = [], [], []
    for k, plen in enumerate([7, 3, 5]):
        prompt = torch.randint(1, 40, (plen,), generator = g).tolist()
        for _ in range(3):
            prompts.append(prompt)
            comps.append(
                torch.randint(
                    1, 40, (int(torch.randint(1, 6, (1,), generator = g)),), generator = g
                ).tolist()
            )
            keys.append(k)
    perm = torch.randperm(len(prompts), generator = g).tolist()  # TRL shuffles rows at GA > 1
    prompts, comps, keys = (
        [prompts[i] for i in perm],
        [comps[i] for i in perm],
        [keys[i] for i in perm],
    )
    ids, lp, C = _rows(prompts, comps, left_packed)
    real = ids != PAD
    if not left_packed:
        lp = torch.zeros_like(lp)  # the builder then starts each prompt at its first real column
    lay = build(
        ids, C, PAD, 3, lp, apply_tokr_gate = False, real_mask = real, row_key = torch.tensor(keys)
    )
    assert lay is not None and lay.group_sizes == (3, (3, 3, 3))
    assert torch.equal(ids[lay.src_rows, lay.src_cols], lay.flat_ids[0])
    assert bool(real[lay.src_rows, lay.src_cols].all())
    # Every completion token is in the stream once, every prompt once per group.
    prompt_len = {k: len(p) for p, k in zip(prompts, keys)}
    assert lay.flat_ids.shape[1] == sum(prompt_len.values()) + sum(len(c) for c in comps)
    # Targets agree with the source map.
    assert torch.equal(lay.src_rows[lay.tgt_flat], lay.tgt_rows)
    assert torch.equal(lay.src_cols[lay.tgt_flat], lay.tgt_cols)
    # A prefix row is the first row of its group, and its prefix tokens come from that row.
    first = {}
    for r, k in enumerate(keys):
        first.setdefault(k, r)
    assert sorted(lay.prefix_rows.tolist()) == sorted(first.values())


def test_fast_and_reference_builders_agree_with_row_key():
    g = torch.Generator().manual_seed(1)
    for trial in range(40):
        n_groups = int(torch.randint(1, 4, (1,), generator = g))
        G = int(torch.randint(2, 5, (1,), generator = g))
        prompt = torch.randint(
            1, 40, (int(torch.randint(1, 9, (1,), generator = g)),), generator = g
        ).tolist()
        prompts, comps, keys = [], [], []
        for k in range(n_groups):
            for _ in range(G):
                prompts.append(prompt)  # same tokens in every group: only the key separates them
                comps.append(
                    torch.randint(
                        1, 40, (int(torch.randint(1, 7, (1,), generator = g)),), generator = g
                    ).tolist()
                )
                keys.append(k)
        ids, lp, C = _rows(prompts, comps)
        key = torch.tensor(keys)
        ref = pg._build_group_layout_reference(
            ids, C, PAD, G, lp, apply_tokr_gate = False, row_key = key
        )
        got = pg.build_group_layout(ids, C, PAD, G, lp, apply_tokr_gate = False, row_key = key)
        for name in (
            "flat_ids",
            "position_ids",
            "tgt_rows",
            "tgt_cols",
            "tgt_pred",
            "tgt_flat",
            "src_rows",
            "src_cols",
            "prefix_rows",
        ):
            assert torch.equal(getattr(ref, name), getattr(got, name)), (trial, name)
        assert ref.group_sizes == got.group_sizes == (n_groups, tuple([G] * n_groups))


def test_zoo_capability_flag():
    assert getattr(pg.build_group_layout, "_unsloth_row_key", False) is True
