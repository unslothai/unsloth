// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { NodeConfig } from "../../types";
import { withDraftNames } from "../../utils/draft-names";
import { applyRenameToConfigs } from "./reference-sync";

type Configs = Record<string, NodeConfig>;

/** One run of name edits: `result` came from `base`, so the next key can start from `base` again. */
export type NameEdit = { base: Configs; result: Configs };

/**
 * Gives blocks the names the user typed, together with every reference to them.
 * An empty name, or one another block has, stays a draft: references could not find their way back.
 */
export function applyBlockNames(
  base: Configs,
  names: Record<string, string>,
): { configs: Configs; nameDrafts: Record<string, string> } {
  const renamed = Object.keys(names).filter(
    (id) => base[id] && base[id].name !== names[id],
  );
  const shown = Object.values(withDraftNames(base, names)).filter(
    // Payloads never carry a source block's name, so it takes none.
    (config) => config.kind !== "seed",
  );
  const uses = new Map<string, number>();
  for (const config of shown) {
    const name = config.name.trim();
    uses.set(name, (uses.get(name) ?? 0) + 1);
  }
  let ready = renamed.filter(
    (id) => names[id].trim() && uses.get(names[id].trim()) === 1,
  );
  // A block that cannot take its new name yet still holds its old one.
  for (let count = -1; count !== ready.length; ) {
    count = ready.length;
    const held = new Set(
      renamed
        .filter((id) => !ready.includes(id))
        .map((id) => base[id].name.trim()),
    );
    ready = ready.filter((id) => !held.has(names[id].trim()));
  }

  let configs = base;
  // Through a placeholder, so two blocks can swap names.
  for (const id of ready) {
    configs = applyRenameToConfigs(configs, base[id].name, `\0${id}`);
  }
  for (const id of ready) {
    configs = applyRenameToConfigs(configs, `\0${id}`, names[id]);
    configs = { ...configs, [id]: { ...configs[id], name: names[id] } };
  }
  return {
    configs,
    nameDrafts: Object.fromEntries(
      renamed.filter((id) => !ready.includes(id)).map((id) => [id, names[id]]),
    ),
  };
}
