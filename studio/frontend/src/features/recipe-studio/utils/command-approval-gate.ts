// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const COMMAND_PROBLEM = "recipe_command_approval";

export type ImportedCommand = {
  name: string;
  command: string;
  args: string[];
  /** Names only; the values stay in the recipe. */
  env: string[];
  approval: string;
};

const PLAIN_PART = /^[\w@%+=:,./-]+$/;
const HIDDEN_CHARS = /[\p{Cc}\p{Cf}\p{Zl}\p{Zp}]/gu;

/** The command as one line; hidden and text-direction characters are spelled out. */
export function formatCommand(item: ImportedCommand): string {
  return [item.command, ...item.args]
    .map((part) =>
      PLAIN_PART.test(part)
        ? part
        : JSON.stringify(part).replace(
            HIDDEN_CHARS,
            (char) => `\\u{${char.codePointAt(0)?.toString(16)}}`,
          ),
    )
    .join(" ");
}

async function waitingCommands(
  response: Response,
): Promise<ImportedCommand[] | null> {
  if (response.status !== 409) return null;
  try {
    const { detail } = (await response.clone().json()) as {
      detail?: { code?: string; commands?: ImportedCommand[] };
    };
    return detail?.code === COMMAND_PROBLEM ? (detail.commands ?? null) : null;
  } catch {
    return null;
  }
}

export function createCommandGate(deps: {
  ask: (commands: ImportedCommand[]) => Promise<boolean>;
  approve: (approvals: string[]) => Promise<void>;
  refusal: () => string;
}) {
  /** Null when the user declines. */
  async function confirm(
    request: () => Promise<Response>,
  ): Promise<Response | null> {
    const response = await request();
    const commands = await waitingCommands(response);
    if (!commands) return response;
    if (!(await deps.ask(commands))) return null;
    await deps.approve(commands.map((item) => item.approval));
    return request();
  }

  return {
    confirm,
    async send(request: () => Promise<Response>): Promise<Response> {
      const response = await confirm(request);
      if (!response) throw new Error(deps.refusal());
      return response;
    },
  };
}
