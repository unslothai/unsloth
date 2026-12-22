// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type ConnectionAccess = {
  keys: { id: number; name: string; key_prefix: string; models: string[] }[];
  models: Record<string, { connection: string; model: string }>;
};

export function connectedModelRows(
  access: ConnectionAccess | undefined,
  keyId: string,
  query: string,
  open: boolean,
) {
  const keys = access?.keys ?? [];
  const selected =
    keys.find((key) => String(key.id) === keyId) ??
    (!keyId && keys.length === 1 ? keys[0] : undefined);
  const enabled = new Set(selected?.models);
  const models = access?.models ?? {};
  const published = new Set(
    keys.flatMap((key) => key.models.filter((id) => models[id])),
  );
  // Keep stale grants visible and removable even if the server is disabled.
  const ids = open ? [...new Set([...Object.keys(models), ...enabled])] : [];
  const filter = query.trim().toLowerCase();
  const visible = ids.filter((id) =>
    [models[id]?.connection, models[id]?.model, id].some((s) =>
      s?.toLowerCase().includes(filter),
    ),
  );

  return { keys, selected, published, models, ids, visible, enabled };
}
