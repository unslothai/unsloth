// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type PreviewRuntimeManifest = {
  files: Record<string, { url: string; bytes: number; version: string }>;
  modules: Record<string, string>;
  tailwind: string;
};

export type FetchBytes = (url: string) => Promise<Uint8Array>;

const REACT_FILE = "react";

export function createRuntimeLoader(manifest: PreviewRuntimeManifest, fetchBytes: FetchBytes) {
  const pending = new Map<string, Promise<string>>();
  const order = Object.keys(manifest.files).filter((name) => name !== manifest.tailwind);

  const resolve = (deps: readonly string[]): { names: string[]; unknown: string[] } => {
    const wanted = new Set<string>([REACT_FILE]);
    const unknown: string[] = [];
    for (const dep of deps) {
      const name = Object.hasOwn(manifest.modules, dep) ? manifest.modules[dep] : undefined;
      if (name) wanted.add(name);
      else if (!unknown.includes(dep)) unknown.push(dep);
    }
    return { names: order.filter((name) => wanted.has(name)), unknown };
  };

  const fetchFile = async (name: string): Promise<string> => {
    const file = manifest.files[name];
    if (!file) throw new Error(`Unknown preview library "${name}"`);
    const bytes = await fetchBytes(file.url);
    // A bad path can return index.html (0x3c is '<'); never inline it.
    if (bytes.byteLength !== file.bytes || bytes[0] === 0x3c) {
      throw new Error(`Preview library "${name}" didn't load correctly`);
    }
    return new TextDecoder().decode(bytes);
  };

  const load = (name: string): Promise<string> => {
    let entry = pending.get(name);
    if (!entry) {
      entry = fetchFile(name);
      // Forget failures so Run again retries.
      entry.catch(() => pending.delete(name));
      pending.set(name, entry);
    }
    return entry;
  };

  const unknownImports = (deps: readonly string[]): string[] => {
    const available = Object.keys(manifest.modules).sort().join(", ");
    return resolve(deps).unknown.map((dep) => `${JSON.stringify(dep)} isn't available in previews. Available: ${available}`);
  };

  return {
    resolve,
    unknownImports,
    load,
    available: Object.keys(manifest.modules),
    tailwind: manifest.tailwind,
  };
}
