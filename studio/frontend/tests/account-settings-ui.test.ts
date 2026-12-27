// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import {
  loadWithStubs,
  stubJsxRuntime,
  type StubElement,
} from "./helpers/module-stubs.ts";
import { en } from "../src/i18n/locales/en.ts";
import { SETTINGS_SEARCH_INDEX } from "../src/features/settings/settings-search.ts";

const tabUrl = new URL(
  "../src/features/settings/tabs/accounts-tab.tsx",
  import.meta.url,
);
const tick = () => new Promise<void>((resolve) => setImmediate(resolve));
function nodes(node: unknown): StubElement[] {
  if (Array.isArray(node)) return node.flatMap(nodes);
  if (!node || typeof node !== "object" || !("props" in node)) return [];
  const element = node as StubElement;
  return [element, ...nodes(element.props.children)];
}
function content(node: unknown): string {
  if (typeof node === "string") return node;
  if (Array.isArray(node)) return node.map(content).join(" ");
  if (node && typeof node === "object" && "props" in node)
    return content((node as StubElement).props.children);
  return "";
}
function translate(key: string, values: Record<string, string> = {}) {
  const message = key
    .split(".")
    .reduce<unknown>(
      (value, part) => (value as Record<string, unknown>)[part],
      en,
    ) as string;
  return message.replace(
    /\{([^}]+)\}/g,
    (_match, name: string) => values[name] ?? "",
  );
}
type TabOptions = {
  stallRefresh?: boolean;
  accounts?: Record<string, unknown>[];
  localProfile?: { displayName: string; avatarDataUrl: string | null };
  ownerPasswordPending?: boolean;
  statusError?: boolean;
};
function tab(
  owner = true,
  mutationError: string | null = null,
  options: TabOptions = {},
) {
  const states: unknown[] = [];
  const effects: (() => void)[] = [];
  let cursor = 0;
  const calls: string[] = [];
  let releaseRefresh: (() => void) | null = null;
  const accounts = options.accounts ?? [
    {
      account_id: "owner",
      username: "unsloth",
      role: "owner",
      is_active: true,
      created_at: "2026-09-01T12:00:00Z",
    },
    {
      account_id: "alice-id",
      username: "alice",
      role: "user",
      is_active: true,
      created_at: "2026-09-01T12:00:00Z",
    },
  ];
  const setup = {
    account_id: "alice-id",
    username: "alice",
    setup_code: "one-time-secret",
    expires_at: "2026-09-06T13:00:00Z",
  };
  const api = loadWithStubs<{ AccountsTab: () => StubElement | null }>(tabUrl, {
    "react/jsx-runtime": stubJsxRuntime(),
    react: {
      useRef: (initial: unknown) => ({ current: initial }),
      useState: (initial: unknown) => {
        const index = cursor++;
        if (!(index in states)) states[index] = initial;
        return [
          states[index],
          (value: unknown) => {
            states[index] = value;
          },
        ];
      },
      useEffect: (effect: () => void) => {
        effects.push(effect);
      },
    },
    "@/features/auth": {
      useIsAccountOwner: () => owner,
      fetchAuthStatus: async () => {
        if (options.statusError) throw new Error("Status unavailable");
        return { requires_password_change: options.ownerPasswordPending ?? false };
      },
    },
    "@/features/profile": {
      UserAvatar: "UserAvatar",
      useUserProfileStore: (select: (state: unknown) => unknown) =>
        select(options.localProfile ?? { displayName: "", avatarDataUrl: null }),
    },
    "../components/change-password-dialog": {
      ChangePasswordDialog: "ChangePasswordDialog",
      useOwnPasswordPending: () => [options.ownerPasswordPending ?? false, () => {}],
    },
    "@hugeicons/core-free-icons": {},
    "@/lib/hugeicons-derived": {},
    "@/lib/folder-icons": {},
    "@hugeicons/react": { HugeiconsIcon: "Icon" },
    "@/lib/tick-icon": {},
    "@/lib/copy-icon": { Copy01Icon: {} },
    "@/lib/utils": {
      cn: (...values: unknown[]) => values.filter(Boolean).join(" "),
    },
    "@/components/ui/spinner": { Spinner: "Spinner" },
    "@/components/ui/switch": { Switch: "Switch" },
    "../components/managed-provider-urls-section": {
      ManagedProviderUrlsSection: "ManagedProviderUrlsSection",
    },
    "@/components/ui/dropdown-menu": Object.fromEntries(
      [
        "DropdownMenu",
        "DropdownMenuContent",
        "DropdownMenuItem",
        "DropdownMenuSeparator",
        "DropdownMenuTrigger",
      ].map((name) => [name, name]),
    ),
    "@/components/ui/button": { Button: "Button" },
    "@/components/ui/input": { Input: "Input" },
    "@/components/ui/label": { Label: "Label" },
    "@/components/ui/textarea": { Textarea: "Textarea" },
    "@/components/ui/alert-dialog": Object.fromEntries(
      [
        "AlertDialog",
        "AlertDialogAction",
        "AlertDialogCancel",
        "AlertDialogContent",
        "AlertDialogDescription",
        "AlertDialogFooter",
        "AlertDialogHeader",
        "AlertDialogTitle",
      ].map((name) => [name, name]),
    ),
    "@/lib/copy-to-clipboard": {
      copyToClipboard: async (value: string) => {
        calls.push(`copy:${value}`);
        return true;
      },
    },
    "@/i18n": { useT: () => translate, useLocale: () => "en" },
    "@/components/ui/dialog": Object.fromEntries(
      [
        "Dialog",
        "DialogContent",
        "DialogHeader",
        "DialogTitle",
        "DialogDescription",
        "DialogFooter",
      ].map((name) => [name, name]),
    ),
    "../api/accounts": {
      ACCOUNT_PERMISSIONS: ["mcp", "training", "export"],
      setAccountPermissions: async (
        accountId: string,
        permissions: Record<string, boolean>,
      ) => {
        calls.push(`permissions:${accountId}:${JSON.stringify(permissions)}`);
        accounts[1].permissions = { ...accounts[1].permissions, ...permissions };
        return accounts[1];
      },
      fetchAccounts: async () => {
        calls.push("list");
        if (options.stallRefresh && calls.filter((c) => c === "list").length > 1) {
          await new Promise<void>((resolve) => {
            releaseRefresh = resolve;
          });
        }
        return accounts;
      },
      createAccount: async (username: string) => {
        calls.push(`create:${username}`);
        return setup;
      },
      regenerateSetupCode: async (accountId: string) => {
        calls.push(`regenerate:${accountId}`);
        if (mutationError) throw new Error(mutationError);
        return { ...setup, setup_code: "regenerated-secret" };
      },
      setAccountActive: async (accountId: string, active: boolean) => {
        calls.push(`active:${accountId}:${active}`);
        accounts[1].is_active = active;
      },
      deleteAccount: async (accountId: string) => {
        calls.push(`delete:${accountId}`);
        accounts.splice(1);
      },
      setOwnerLoginAlias: async (alias: string | null) => {
        calls.push(`alias:${alias}`);
        const stored = alias?.trim().toLowerCase() || null;
        accounts[0].login_alias = stored;
        return stored;
      },
      renameAccount: async (accountId: string, username: string) => {
        calls.push(`rename:${accountId}:${username}`);
        if (mutationError) throw new Error(mutationError);
        accounts[1].username = username.trim().toLowerCase();
      },
      setAccountModelAllowlist: async (
        accountId: string,
        allowlist: string[] | null,
      ) => {
        calls.push(`models:${accountId}:${JSON.stringify(allowlist)}`);
        accounts[1].model_allowlist = allowlist;
      },
    },
  });
  const render = () => {
    cursor = 0;
    const wrapper = api.AccountsTab();
    return wrapper ? (wrapper.type as () => StubElement)() : null;
  };
  return {
    render,
    calls,
    releaseRefresh: () => releaseRefresh?.(),
    initialize: async () => {
      render();
      for (const effect of effects.splice(0)) effect();
      await tick();
      return render();
    },
  };
}
const confirm = async (tree: unknown) => {
  const action = nodes(tree).find((node) => node.type === "AlertDialogAction");
  assert.ok(action);
  (action.props.onClick as (event: unknown) => void)({ preventDefault() {} });
  await tick();
};
const click = async (tree: unknown, label: string) => {
  const button = nodes(tree).find(
    (node) =>
      (node.type === "Button" || node.type === "DropdownMenuItem") &&
      content(node).trim() === label,
  );
  assert.ok(button, label);
  ((button.props.onSelect ?? button.props.onClick) as () => void)();
  await tick();
};

test("managed accounts mount no Accounts panel and send no list request", async () => {
  const ui = tab(false);
  assert.equal(await ui.initialize(), null);
  assert.deepEqual(ui.calls, []);
});

test("owner lists accounts without administrative actions on the owner row", async () => {
  const ui = tab();
  const tree = await ui.initialize();
  const ownerRow = nodes(tree).find(
    (node) => node.props["data-testid"] === "account-unsloth",
  );
  assert.ok(ownerRow);
  const trigger = nodes(ownerRow).filter((node) => node.type === "Button");
  assert.equal(trigger.length, 1);
  assert.equal(content(trigger[0]).trim(), "");
  assert.deepEqual(
    nodes(ownerRow)
      .filter((node) => node.type === "DropdownMenuItem")
      .map((node) => content(node).trim()),
    ["Change password"],
  );
  assert.match(content(tree), /Installation owner/);
});

test("the owner row's password item opens the dialog, as Set password while the seeded one stands", async () => {
  for (const pending of [false, true]) {
    const ui = tab(true, null, { ownerPasswordPending: pending });
    const tree = await ui.initialize();
    const dialog = () => nodes(ui.render()).find((node) => node.type === "ChangePasswordDialog");
    assert.equal(dialog()?.props.open, false);
    assert.equal(dialog()?.props.initial, pending);
    await click(tree, pending ? "Set password" : "Change password");
    assert.equal(dialog()?.props.open, true);
  }
});

test("create shows a copyable expiring setup code once and regeneration replaces it", async () => {
  const ui = tab();
  let tree = await ui.initialize();
  await click(tree, "Create account");
  tree = ui.render();
  assert.equal(
    nodes(tree).find((node) => node.type === "Dialog")?.props.open,
    true,
  );
  const input = nodes(tree).find(
    (node) => node.props.id === "new-account-username",
  );
  (input?.props.onChange as (event: unknown) => void)({
    target: { value: "alice" },
  });
  tree = ui.render();
  const form = nodes(tree).find((node) => node.type === "form");
  (form?.props.onSubmit as (event: unknown) => void)({ preventDefault() {} });
  await tick();
  tree = ui.render();
  assert.ok(ui.calls.includes("create:alice"));
  assert.match(content(tree), /one-time-secret/);
  assert.match(content(tree), /Expires/);
  assert.match(content(tree), /60 minutes/);
  await click(tree, "Copy setup code");
  assert.ok(ui.calls.includes("copy:one-time-secret"));
  await click(ui.render(), "Done");
  assert.doesNotMatch(content(ui.render()), /one-time-secret/);
  await click(ui.render(), "Regenerate setup code");
  assert.ok(!ui.calls.some((call) => call.startsWith("regenerate:")));
  await confirm(ui.render());
  assert.ok(ui.calls.includes("regenerate:alice-id"));
  assert.match(content(ui.render()), /regenerated-secret/);
});

test("creating an account completes the existing initial-password dialog first", async () => {
  const ui = tab(true, null, { ownerPasswordPending: true });
  let tree = await ui.initialize();
  await click(tree, "Create account");
  tree = ui.render();
  const password = nodes(tree).find((node) => node.type === "ChangePasswordDialog");
  assert.equal(password?.props.open, true);
  assert.equal(password?.props.initial, true);
  assert.equal(password?.props.forAccountCreation, true);
  assert.equal(nodes(tree).find((node) => node.type === "Dialog")?.props.open, false);
  assert.ok(!ui.calls.some((call) => call.startsWith("create:")));
  (password?.props.onOpenChange as (open: boolean) => void)(false);
  assert.equal(nodes(ui.render()).find((node) => node.type === "Dialog")?.props.open, false);
  await click(ui.render(), "Create account");
  const retry = nodes(ui.render()).find((node) => node.type === "ChangePasswordDialog");
  (retry?.props.onOpenChange as (open: boolean) => void)(false);
  (retry?.props.onDone as () => void)();
  assert.equal(nodes(ui.render()).find((node) => node.type === "Dialog")?.props.open, true);
  assert.ok(!ui.calls.some((call) => call.startsWith("create:")));
});

test("unavailable password status leaves account creation closed and retryable", async () => {
  const ui = tab(true, null, { statusError: true });
  await ui.initialize();
  for (let i = 0; i < 2; i++) {
    await click(ui.render(), "Create account");
    const tree = ui.render();
    assert.equal(nodes(tree).find((node) => node.type === "Dialog")?.props.open, false);
    assert.match(content(tree), /Status unavailable/);
    assert.ok(!ui.calls.some((call) => call.startsWith("create:")));
  }
});

test("regenerating a setup code names what it destroys before it runs", async () => {
  const ui = tab();
  await click(await ui.initialize(), "Regenerate setup code");
  const tree = ui.render();
  assert.match(content(tree), /Reset alice's password\?/);
  assert.match(content(tree), /revokes their API keys/);
  const dialog = nodes(tree).find((node) => node.type === "AlertDialog");
  assert.ok(dialog);
  (dialog.props.onOpenChange as (open: boolean) => void)(false);
  await tick();
  assert.ok(!ui.calls.some((call) => call.startsWith("regenerate:")));
  assert.doesNotMatch(content(ui.render()), /regenerated-secret/);
});

test("activation controls follow state and delete requires a named retirement confirmation", async () => {
  const ui = tab();
  let tree = await ui.initialize();
  await click(tree, "Disable");
  assert.ok(ui.calls.includes("active:alice-id:false"));
  await click(ui.render(), "Enable");
  assert.ok(ui.calls.includes("active:alice-id:true"));
  await click(ui.render(), "Delete account");
  tree = ui.render();
  assert.ok(!ui.calls.some((call) => call.startsWith("delete:")));
  assert.match(content(tree), /Delete alice\?/);
  assert.match(content(tree), /revokes alice's sessions/);
  assert.match(content(tree), /renamed aside, never deleted/);
  await confirm(tree);
  assert.ok(ui.calls.includes("delete:alice-id"));
});

test("accounts that have not finished setup say so and point at a new setup code", async () => {
  const row = (username: string, setup_status: string | null, is_active = true) => ({
    account_id: `${username}-id`,
    username,
    role: username === "unsloth" ? "owner" : "user",
    is_active,
    created_at: "2026-09-01T12:00:00Z",
    setup_status,
  });
  const ui = tab(true, null, {
    accounts: [
      row("unsloth", null),
      row("waiting", "pending"),
      row("expired", "expired"),
      row("spent", "password_not_set"),
      row("done", null),
      row("off", "expired", false),
    ],
  });
  const tree = await ui.initialize();
  const text = (username: string) =>
    content(nodes(tree).find((node) => node.props["data-testid"] === `account-${username}`));
  const status = en.settings.accounts;
  assert.ok(text("waiting").includes(status.setupPending));
  assert.ok(text("waiting").includes(status.setupWaiting));
  assert.ok(text("expired").includes(status.setupPending));
  assert.ok(text("expired").includes(status.setupExpired));
  assert.ok(text("spent").includes(status.setupPending));
  assert.ok(text("spent").includes(status.setupPasswordNotSet));
  for (const username of ["waiting", "expired", "spent"]) {
    assert.ok(!text(username).includes(status.active));
  }
  for (const username of ["unsloth", "done"]) {
    assert.ok(text(username).includes(status.active));
    assert.ok(!text(username).includes(status.setupPending));
  }
  assert.ok(text("off").includes(status.inactive));
  assert.ok(!text("off").includes(status.setupPending));
  assert.ok(!text("off").includes(status.setupExpired));
});

test("desktop password control reaches managed accounts and the owner copy names the mode", () => {
  const general = readFileSync(
    new URL("../src/features/settings/tabs/general-tab.tsx", import.meta.url),
    "utf8",
  );
  assert.match(general, /\{isTauri && isOwner \? null : \(/);
  const remote = readFileSync(
    new URL(
      "../src/features/settings/components/remote-access-section.tsx",
      import.meta.url,
    ),
    "utf8",
  );
  assert.match(remote, /const multi = useLoginMode\(\) === "multi";/);
  assert.doesNotMatch(
    remote,
    /description="Remote browsers sign in as unsloth/,
  );
});

test("Accounts is registered, searchable, and filtered from managed navigation and deferred panels", () => {
  assert.deepEqual(SETTINGS_SEARCH_INDEX.accounts, [
    "settings.accounts.title",
    "settings.accounts.create",
    "settings.general.managedProviderUrls.sectionTitle",
    "settings.general.managedProviderUrls.enableLabel",
  ]);
  const dialog = readFileSync(
    new URL("../src/features/settings/settings-dialog.tsx", import.meta.url),
    "utf8",
  );
  const store = readFileSync(
    new URL(
      "../src/features/settings/stores/settings-dialog-store.ts",
      import.meta.url,
    ),
    "utf8",
  );
  assert.match(store, /"accounts"/);
  assert.match(dialog, /import\("\.\/tabs\/accounts-tab"\)/);
  assert.match(dialog, /settingsTabVisible\(tab\.id, isOwner\)/);
  assert.match(dialog, /resolveSettingsTab\(deferredTab, isOwner\)/);
  assert.equal((dialog.match(/visibleTabs\.map/g) ?? []).length, 1);
  assert.match(dialog, /tabs: visibleTabs\.filter\(\(tab\) => group\.ids\.includes\(tab\.id\)\)/);
});

test("a failed reset keeps the confirmation open and shows the error inside it", async () => {
  const ui = tab(true, "The account could not be reset");
  await click(await ui.initialize(), "Regenerate setup code");
  await confirm(ui.render());
  const tree = ui.render();
  const dialog = nodes(tree).find((node) => node.type === "AlertDialog");
  assert.equal(dialog?.props.open, true);
  const alert = nodes(dialog).find((node) => node.props.role === "alert");
  assert.equal(content(alert), "The account could not be reset");
  const action = nodes(dialog).find(
    (node) => node.type === "AlertDialogAction",
  );
  assert.equal(action?.props.disabled, false);
});

test("accounts show creation dates and username search ignores case and surrounding spaces", async () => {
  const ui = tab();
  const tree = await ui.initialize();
  assert.equal(
    nodes(tree).find((node) => node.type === "time")?.props.dateTime,
    "2026-09-01T12:00:00Z",
  );
  const search = nodes(tree).find(
    (node) => node.props["aria-label"] === "Search accounts",
  );
  assert.ok(search);
  (search.props.onChange as (event: unknown) => void)({
    target: { value: "  ALIce  " },
  });
  const filtered = nodes(ui.render());
  assert.ok(
    filtered.some((node) => node.props["data-testid"] === "account-alice"),
  );
  assert.ok(
    !filtered.some((node) => node.props["data-testid"] === "account-unsloth"),
  );
  (search.props.onChange as (event: unknown) => void)({
    target: { value: "missing" },
  });
  assert.match(content(ui.render()), /No matching accounts/);
  assert.doesNotMatch(content(ui.render()), /No other accounts yet/);
});

test("a one-time setup code can always be dismissed, even while its refresh is still in flight", async () => {
  // Dismissal must not be gated on busy.
  const ui = tab(true, null, { stallRefresh: true });
  let tree = await ui.initialize();
  await click(tree, "Create account");
  const input = nodes(ui.render()).find(
    (node) => node.props.id === "new-account-username",
  );
  assert.ok(input);
  (input.props.onChange as (event: unknown) => void)({
    target: { value: "bob" },
  });
  const form = nodes(ui.render()).find((node) => node.type === "form");
  assert.ok(form);
  (form.props.onSubmit as (event: unknown) => void)({ preventDefault() {} });
  await tick();
  await tick();

  tree = ui.render();
  assert.match(content(tree), /one-time-secret/, "the code should be showing");
  const done = nodes(tree).find(
    (node) => node.type === "Button" && content(node).trim() === "Done",
  );
  assert.ok(done);
  assert.notEqual(done.props.disabled, true, "Done must stay usable");
  (done.props.onClick as () => void)();
  await tick();
  assert.doesNotMatch(content(ui.render()), /one-time-secret/);

  const ui2 = tab(true, null, { stallRefresh: true });
  let tree2 = await ui2.initialize();
  await click(tree2, "Create account");
  const input2 = nodes(ui2.render()).find(
    (node) => node.props.id === "new-account-username",
  );
  (input2!.props.onChange as (event: unknown) => void)({
    target: { value: "bob" },
  });
  const form2 = nodes(ui2.render()).find((node) => node.type === "form");
  (form2!.props.onSubmit as (event: unknown) => void)({ preventDefault() {} });
  await tick();
  await tick();
  tree2 = ui2.render();
  assert.match(content(tree2), /one-time-secret/);
  const dialog = nodes(tree2).find((node) => node.type === "Dialog");
  (dialog!.props.onOpenChange as (open: boolean) => void)(false);
  await tick();
  assert.doesNotMatch(content(ui2.render()), /one-time-secret/);
  ui.releaseRefresh();
  ui2.releaseRefresh();
});

test("an account the API reports without a creation date shows a dash, not the epoch", async () => {
  const ui = tab(true, null, {
    accounts: [
      {
        account_id: "owner",
        username: "unsloth",
        role: "owner",
        is_active: true,
        created_at: null,
      },
      {
        account_id: "alice-id",
        username: "alice",
        role: "user",
        is_active: true,
        created_at: "2026-09-01T12:00:00Z",
      },
    ],
  });
  const tree = await ui.initialize();
  const ownerRow = nodes(tree).find(
    (node) => node.props["data-testid"] === "account-unsloth",
  );
  assert.ok(ownerRow);
  assert.equal(content(nodes(ownerRow).find((node) => node.type === "time")), "—");
  assert.doesNotMatch(content(tree), /1970/);
  const aliceRow = nodes(tree).find(
    (node) => node.props["data-testid"] === "account-alice",
  );
  assert.match(
    content(nodes(aliceRow!).find((node) => node.type === "time")),
    /2026/,
    "a real timestamp must still render",
  );
});

test("model access edits one account's allowlist and an empty list restores every model", async () => {
  const view = tab();
  let tree = await view.initialize();
  assert.ok(!content(tree).includes(en.settings.accounts.modelAccessLimited));
  await click(tree, en.settings.accounts.modelAccess);
  tree = view.render();
  assert.ok(
    content(tree).includes(
      translate("settings.accounts.modelAccessTitle", { username: "alice" }),
    ),
  );
  const textarea = () => nodes(view.render()).find((node) => node.type === "Textarea");
  const submit = async () => {
    const form = nodes(view.render()).find(
      (node) =>
        node.type === "form" &&
        nodes(node.props.children).some((child) => child.type === "Textarea"),
    );
    assert.ok(form);
    (form.props.onSubmit as (event: unknown) => void)({ preventDefault() {} });
    await tick();
    await tick();
  };
  (textarea()!.props.onChange as (event: unknown) => void)({
    target: { value: " unsloth/* \nGoogle/gemma-3-1b-it, " },
  });
  await submit();
  tree = view.render();
  assert.ok(content(tree).includes(en.settings.accounts.modelAccessLimited));
  await click(tree, en.settings.accounts.modelAccess);
  assert.equal(textarea()!.props.value, "unsloth/*\nGoogle/gemma-3-1b-it");
  (textarea()!.props.onChange as (event: unknown) => void)({ target: { value: "  " } });
  await submit();
  assert.deepEqual(
    view.calls.filter((call) => call.startsWith("models:")),
    [
      'models:alice-id:["unsloth/*","Google/gemma-3-1b-it"]',
      "models:alice-id:null",
    ],
  );
  assert.ok(!content(view.render()).includes(en.settings.accounts.modelAccessLimited));
});

test("permissions toggle one account's switches and a turned-off one is shown on the row", async () => {
  const view = tab();
  let tree = await view.initialize();
  assert.ok(!content(tree).includes(en.settings.accounts.permissionsLimited));
  await click(tree, en.settings.accounts.permissions);
  tree = view.render();
  assert.ok(
    content(tree).includes(
      translate("settings.accounts.permissionsTitle", { username: "alice" }),
    ),
  );
  const switches = () => nodes(view.render()).filter((node) => node.type === "Switch");
  assert.deepEqual(
    switches().map((node) => [node.props.id, node.props.checked]),
    [
      ["account-permission-mcp", true],
      ["account-permission-training", true],
      ["account-permission-export", true],
    ],
  );
  (switches()[0].props.onCheckedChange as (value: boolean) => void)(false);
  const form = nodes(view.render()).find(
    (node) =>
      node.type === "form" &&
      nodes(node.props.children).some((child) => child.type === "Switch"),
  );
  assert.ok(form);
  (form.props.onSubmit as (event: unknown) => void)({ preventDefault() {} });
  await tick();
  await tick();
  assert.deepEqual(
    view.calls.filter((call) => call.startsWith("permissions:")),
    ['permissions:alice-id:{"mcp":false,"training":true,"export":true}'],
  );
  tree = view.render();
  assert.ok(content(tree).includes(en.settings.accounts.permissionsLimited));
  await click(tree, en.settings.accounts.permissions);
  assert.equal(switches()[0].props.checked, false);
});

test("rename edits one account's sign-in name and keeps the dialog open on a refusal", async () => {
  const submit = async (view: ReturnType<typeof tab>, value: string) => {
    const input = () =>
      nodes(view.render()).find((node) => node.props.id === "rename-account-username");
    assert.equal(input()!.props.value, "alice");
    (input()!.props.onChange as (event: unknown) => void)({ target: { value } });
    const form = nodes(view.render()).find(
      (node) =>
        node.type === "form" &&
        nodes(node.props.children).some((child) => child.props.id === "rename-account-username"),
    );
    (form!.props.onSubmit as (event: unknown) => void)({ preventDefault() {} });
    await tick();
    await tick();
  };
  const view = tab();
  await click(await view.initialize(), en.settings.accounts.rename);
  assert.ok(
    content(view.render()).includes(
      translate("settings.accounts.renameTitle", { username: "alice" }),
    ),
  );
  await submit(view, " Alicia ");
  assert.deepEqual(
    view.calls.filter((call) => call.startsWith("rename:")),
    ["rename:alice-id: Alicia "],
  );
  const renameDialog = (tree: unknown) =>
    nodes(tree).find(
      (node) =>
        node.type === "Dialog" &&
        content(node).includes(en.settings.accounts.renameDescription),
    );
  const tree = view.render();
  assert.equal(renameDialog(tree)?.props.open, false);
  assert.ok(nodes(tree).some((node) => node.props["data-testid"] === "account-alicia"));

  const refused = tab(true, "Username is unavailable");
  await click(await refused.initialize(), en.settings.accounts.rename);
  await submit(refused, "bob");
  const after = refused.render();
  assert.equal(renameDialog(after)?.props.open, true);
  assert.ok(content(renameDialog(after)).includes("Username is unavailable"));
});

test("rows show each profile name and avatar with the name to sign in with", async () => {
  const ui = tab(true, null, {
    accounts: [
      {
        account_id: "owner",
        username: "unsloth",
        role: "owner",
        is_active: true,
        created_at: "2026-09-01T12:00:00Z",
        login_alias: "riley",
        display_name: "Riley",
        avatar_url: "data:image/png;base64,AAAA",
      },
      {
        account_id: "alice-id",
        username: "alice",
        role: "user",
        is_active: true,
        created_at: "2026-09-01T12:00:00Z",
      },
    ],
  });
  const tree = await ui.initialize();
  const ownerRow = nodes(tree).find((node) => node.props["data-testid"] === "account-unsloth");
  const avatar = nodes(ownerRow).find((node) => node.type === "UserAvatar");
  assert.deepEqual([avatar?.props.name, avatar?.props.imageUrl], ["Riley", "data:image/png;base64,AAAA"]);
  assert.match(content(ownerRow), /Riley/);
  assert.match(content(ownerRow), /Signs in as riley or unsloth/);
  const aliceRow = nodes(tree).find((node) => node.props["data-testid"] === "account-alice");
  const aliceAvatar = nodes(aliceRow).find((node) => node.type === "UserAvatar");
  assert.deepEqual([aliceAvatar?.props.name, aliceAvatar?.props.imageUrl], ["alice", null]);
  assert.match(content(aliceRow), /Signs in as alice/);
  const input = nodes(tree).find((node) => node.props.id === "owner-sign-in-name");
  assert.equal(input?.props.value, "riley");
});

test("the owner sets a sign-in name and an empty one falls back to unsloth", async () => {
  const ui = tab();
  let tree = await ui.initialize();
  assert.match(content(tree), /Signs in as unsloth/);
  const type = (value: string) => {
    const input = nodes(tree).find((node) => node.props.id === "owner-sign-in-name");
    (input?.props.onChange as (event: unknown) => void)({ target: { value } });
    tree = ui.render();
  };
  const submit = async () => {
    await click(tree, "Save name");
    tree = ui.render();
  };
  type("Riley");
  await submit();
  assert.ok(ui.calls.includes("alias:Riley"));
  assert.match(content(tree), /Signs in as riley or unsloth/);
  type("");
  await submit();
  assert.ok(ui.calls.includes("alias:"));
  assert.match(content(tree), /Signs in as unsloth/);
  assert.doesNotMatch(content(tree), /riley or unsloth/);
});

test("the owner row matches the sidebar's local profile before the server copy and offers a password change", async () => {
  const ui = tab(true, null, {
    localProfile: { displayName: " Riley ", avatarDataUrl: "data:image/png;base64,LOCAL" },
  });
  const tree = await ui.initialize();
  const ownerRow = nodes(tree).find((node) => node.props["data-testid"] === "account-unsloth");
  const avatar = nodes(ownerRow).find((node) => node.type === "UserAvatar");
  assert.deepEqual([avatar?.props.name, avatar?.props.imageUrl], ["Riley", "data:image/png;base64,LOCAL"]);
  assert.match(content(ownerRow), /Riley/);
  assert.match(content(ownerRow), /Installation owner/);
  const aliceRow = nodes(tree).find((node) => node.props["data-testid"] === "account-alice");
  assert.ok(!content(aliceRow).includes("Change password"));
  assert.equal(nodes(aliceRow).find((node) => node.type === "UserAvatar")?.props.imageUrl, null);
});
