# MCP in Unsloth Studio

## Apps, MCP & Skills

Everything a chat can use is in **Settings → Apps, MCP & Skills**, on three tabs: **Apps**,
**MCP servers** and **Skills**. The MCP servers tab also lists the servers Unsloth sets up for
you, such as Blender, Roblox Studio, Unreal Engine, Unity, Godot and Figma.

Pick an app on the **Apps** tab to connect it. The **MCP servers** and **Skills** tabs each have a
button to add your own, and so does the **Add** menu.

**Add MCP** opens a form with a paste box on top. To fill it in yourself, for a server on this
computer, give it a name and the program that starts it, such as `python3 /path/to/server.py`: a
whole command line is split into the program and its arguments. The folder and environment variables
are optional. For a remote server, choose **Remote address** and enter its address and sign-in.
**Add** connects once and says why if it cannot.

The paste box reads what a guide gives you, and **Open a config file** reads a file:

- JSON or TOML from Claude Desktop, Cursor, VS Code, Zed, opencode, Windsurf, Gemini or Codex
- a command, such as `npx -y @playwright/mcp@latest`, or an app's address
- a GitHub, npm or PyPI link, whose README is read for the setup. It is never filled in from this
  computer's environment variables

Pasting saves and runs nothing. A card shows the command and the full name of the package it
downloads, and waits for **Connect**: check the name, since a lookalike can use a familiar one. If a
command has a gap such as `/path/to/folder` or `YOUR_API_KEY`, Studio asks for it. A config with
several servers opens as a list. A setup read from GitHub also has to be trusted with a tick first.
Adding an app you already have, under the same name and address, replaces its saved key.

**New skill** opens a form with a name, when to use it, and the instructions. **From GitHub** (a link
or `owner/repo`) and **From a file** bring in skills that already exist.

You can also ask in a chat: "connect Linear" or a pasted config shows a card with what will
be added. Nothing is saved or started until you press the button on the card, and a key typed
there goes to Unsloth Studio, never to the model. To use a second account of a service, open the
app and choose **Add another account**.

Saved keys, headers and addresses that contain a key are encrypted in Unsloth Studio's database.
A local program starts when a chat first uses one of its tools, and stops after an hour unused.
If it had to restart, the model is told that whatever the program held open is gone.

The switch beside an app controls whether it is available across chats. The **MCP** and
**Skills** menus in the composer pick what the current chat uses; ticking an app or skill turns it on.
Type `@` or `/` in an empty message to search the same list, or `:` and two letters to paste a
skill's text into the message.
Choosing one app while none is on starts with that app alone. New chats start with the
choice you made last, except one made in a temporary chat, so an app connected later
starts unticked once you have picked apps. The project and
assistant can further restrict the selection. Apps excluded by those settings appear
as **Outside this chat**.

### Skills in a project

A project's **Settings** tab switches skills on or off for that project's chats only. A skill you
leave alone follows its switch in Settings, including one you add later, and **Use default** puts
it back. A skill that is off in Settings can be on in one project. In a project chat, the skill
ticks in the composer change the project, not Settings.

When the project's working folder has skills in `.agents/skills` or `.claude/skills`, the same
place offers them. They stay out of chats until you turn them on, because they tell the model
what to do and may come from someone else's repository. A folder skill is used before one of
yours with the same name, links that lead out of the folder are refused, and choosing another
folder turns them off again. API keys cannot change any of this.

**Clear app data** in an app's **⋯** menu, or **Clear all app data** at the bottom of the page,
deletes the saved list of tools, closes the open connection (a program on this computer stops, and
starts again when next used) and sets tools on **Allow** back to asking. The app, its permission,
its other settings and its sign-in stay; **Sign out** or **Remove app** end those.

### Permissions

Each app has a permission, used in chats set to **Approve for me**:

| Permission | What runs without asking |
|---|---|
| **Ask before changes** (default) | Tools that only read. Anything that may change something asks. |
| **Always ask** | Nothing. |
| **Always allow** | Every tool. |

A single tool can be set to **Allow**, **Ask** or **Off**. **Always allow** on an approval
card saves the same choice for that tool. A tool counts as changing something by its name
(`send_`, `create_`, `delete_` and so on) or when the server marks it destructive or
not read-only. A server's own read-only mark never overrides the name. Moving an app to another address drops
**Always allow**, and API keys cannot change permissions. Unsloth's own tools, the
editors below and Google Workspace keep the approvals they already had.

### Adding from other apps

**From your other apps** lists servers already set up in Claude Code, Claude, Cursor
or Codex on the computer running Studio. The list appears only to the owner in a local
Studio session with Remote and LAN access off. Studio respects the Codex profile in
`CODEX_HOME` and the Claude Code profile in `CLAUDE_CONFIG_DIR` when configured.
Claude Code entries show their source project and start disabled when scoped to one.
Enabling one in Settings makes it available across chats. Studio does not link an
external project to a Studio project automatically.

**Connect** checks that the entry still matches the card and tests token-based connections
before saving. If the source changed, review the refreshed card and connect again. A
warning about one entry can appear alongside other usable entries. A pasted config may
use `${NAME}`, `${NAME:-default}` or `${env:NAME}` under the same local conditions.
The values come from the environment Studio was started in.

Local API clients must pass the card's `revision` from `GET /api/mcp/servers/import/local/scan`
with `source` and `names` to `POST /api/mcp/servers/import/local`. For a batch, send
`revisions` instead, mapping each selected name to its revision from the same source.
A missing or stale revision returns HTTP 409. Scan again before retrying.

For detected OAuth services, review **OAuth client settings** to register the callback
and supply a client secret if needed. Studio can use a detected client ID and leaves
the source application's secret in place. **Back** cancels a pending sign-in from
a detected app. You can close the provider window if it remains open.

Studio re-reads a remote server's tool list in the background once it is ten minutes old,
so a tool added on the provider's side shows up on the following message. A chat keeps one
connection per signed-in connector instead of reconnecting for every tool call (Slack and
Google Workspace still reconnect, to check the granted permissions each time). An older
server that only speaks SSE is detected on the first connection, whatever its address.
When a tool call fails because a connector needs a sign-in, the chat shows a **Sign in**
button at that call.

Open an app to choose its tools. A tool that is off is unavailable to the model and to
embedded MCP apps. **Select none** and **Select all** cover the current list, including
app-only tools and, when available, the resource reader. Restrictions on temporarily
missing tools are kept. Codex imports preserve disabled tools and any explicit tool
allowlist. Newly discovered tools outside that allowlist remain unavailable.

For a custom connector with one saved header, choosing **None** removes the header on
save. To change several headers, the folder a local program starts in, or image fields, open **All settings**.

Checking a connection lists capabilities without running a tool. GitHub uses a
fine-grained personal access token. **Replace token** checks the new token before updating
the server, keeping its project references and tool settings.

### Sign in

**Sign in** opens the provider in a new window, which returns to
`/api/mcp/servers/oauth/callback` at the Studio address you opened. If the provider needs
an OAuth client, register the exact redirect URL Studio shows; a new Studio address may
need another redirect URL. Wait for Studio to exchange the code and list the tools.
**Copy link** gives the same sign-in page for another browser or device.

A custom connector left on **OAuth 2.0** whose server asks for no sign-in is saved without
one. When a provider does not register apps automatically, Studio opens **Advanced** so you
can enter the client ID and secret of an OAuth app you created with that provider. Servers
that identify apps by their address, such as Home Assistant, need neither. Enter Home
Assistant's address as its own network settings show it.

Each connector's web sign-in is stored separately on the backend, even when two servers
share a URL. Cancelling an account switch keeps the previous sign-in. A migrated legacy
login's old credentials are removed once the last legacy server at that URL has switched
or been removed. If the provider revokes access, choose **Sign in** again. Web sign-ins
saved by earlier development builds may need a new sign-in.

### Google Workspace

Open **Settings → Apps, MCP & Skills → Google Workspace**. If your operator has supplied
a client, click **Connect** beside an app. Otherwise, set up one client for all
six services. Studio requests access separately for each app.

1. Choose **Google Cloud** to open [Google's personal setup](https://developers.google.com/workspace/guides/configure-mcp-servers).
   Leave **Use this client for an AI-powered agent** enabled.
2. On desktop or when Studio is open at HTTP localhost or a loopback IP,
   select **Desktop app**. Google handles the local return address. For a remote
   HTTPS installation, choose **Web application** and register the exact redirect
   URL Studio displays. A changed hostname requires an updated URL.
3. Paste the client JSON in Studio, drop the file onto the setup panel or choose
   **Import client JSON**. Studio extracts the client ID and secret. Select **Connect**
   beside an app and sign in with the account that created the personal client.

For a shared installation, use a web client with your own stable HTTPS domain
and configure the Google Cloud audience and consent screen. The **Advanced**
section links to project creation and API settings. For an app in testing, add
the users as test users.

Studio requests Gmail read and draft access, read-only Drive and Calendar access, and
editing access for Sheets, Docs and Slides, plus offline access so the backend can refresh
tokens without a browser.

Use each app’s switch to turn it on or off in chat. Select the app to manage its tools.
**Change → Save** replaces the shared client and signs out every service using it. Operators can set both `UNSLOTH_GOOGLE_MCP_CLIENT_ID` and
`UNSLOTH_GOOGLE_MCP_CLIENT_SECRET` on the backend to provide a client for all users. These
credentials apply only to the catalog's Google endpoints.

### Slack

Open **Settings → Apps, MCP & Skills → Slack**. Studio uses Slack's hosted MCP server. Each
Studio account signs in to Slack separately. The OAuth exchange runs on your Studio
backend, with no Unsloth-hosted OAuth service.

**Personal setup**

1. Choose **Create Slack app**. Slack opens in a new tab. Pick a workspace and
   create the prefilled internal app. It enables MCP and requests only public channel
   search and read access. Your workspace may require administrator approval.
2. Copy the client ID and secret from Slack's **Basic Information** into Studio.
   You can paste both into **Client ID** if you include their labels.
   Choose **Connect Slack** and approve the request in Slack.

To reuse an internal app, use its credentials in step 2 and skip creating the app
in Slack. Enable MCP under **Agents** and register the Studio address followed by
`/api/mcp/servers/oauth/callback` under **OAuth & Permissions**. Add the user token
scopes `channels:read`, `channels:history` and `search:read.public`.
[Slack's setup guide](https://docs.slack.dev/ai/slack-mcp-server/connect-to-harnesses/)
explains which apps can use MCP. Use a stable HTTPS address for remote Studio. Update
Slack's redirect URL when a temporary tunnel changes.

**Team setup**

When an operator has configured Slack, selecting its tile opens sign-in directly.
To share an internal Slack app across a workspace, include the user
scopes the team may need and register each Studio callback address. Set both
`UNSLOTH_SLACK_MCP_CLIENT_ID` and `UNSLOTH_SLACK_MCP_CLIENT_SECRET` in the
Studio backend environment and restart Studio. Users choose **Connect Slack**
to sign in without entering the app credentials. Existing personal clients take precedence.
These environment settings apply only to the Slack catalog connector.

**Changing permissions**

Open the saved connector and choose **Slack permissions** to opt into private
channels, direct messages (including group messages), sending and scheduling messages,
or file uploads. Add any new scopes to the Slack app first. Saving a different
selection clears the old Studio login and tool list and starts sign-in again.
If Slack returns a different set of permissions,
including an older, broader grant, revoke the prior authorization in Slack and reconnect.
Per-tool switches can further limit access in Studio. They don't change the Slack grant.

### Dropbox, Discord and Telegram

These connectors run MCP tools inside Studio, read-only except Telegram's send. You don't need a
separate MCP server. Studio contacts the provider directly and passes the tool
results to the model selected for the chat. A remote model can therefore receive
the content you ask it to read. Connect only accounts and channels you have
permission to use. Treat text in messages and documents as untrusted content.

#### Dropbox

Choose **Settings → Apps, MCP & Skills → Dropbox**. With an operator-supplied app,
this opens Dropbox consent directly. If Studio asks for an app key, set it up
once for your account.

1. Create a [scoped app](https://www.dropbox.com/developers/apps/create). Use
   **App folder** for a dedicated folder or **Full Dropbox** to read existing files.
2. Enable `account_info.read`, `files.metadata.read` and `files.content.read`
   under **Permissions** and submit the changes. Copy **App key** from **Settings**.
3. Enter the key in Studio and choose **Sign in**. Approve access in Dropbox,
   paste the one-time code back into Studio and choose **Connect**.

This uses [Dropbox's no-redirect PKCE flow](https://dropbox-sdk-python.readthedocs.io/en/latest/api/oauth.html).
The personal setup needs no app secret, registered callback or public address.
Try “Find my project notes and summarize the latest file.”

Operators can set `UNSLOTH_DROPBOX_MCP_CLIENT_ID` to the app key. To skip
copying a code, add the Studio URL ending in `/api/mcp/servers/oauth/callback`
to the Dropbox app's **Redirect URIs** and set `UNSLOTH_DROPBOX_MCP_REDIRECT_URI`
to that exact value. For example, use
`http://localhost:8888/api/mcp/servers/oauth/callback` for a local server
on port 8888. Studio uses the code flow on other addresses. Existing clients
configured with `UNSLOTH_DROPBOX_MCP_CLIENT_SECRET` and no explicit redirect
setting retain browser redirects. Restart Studio after changing environment
variables. Each Studio user still authorizes their own account.

Dropbox supports UTF-8 text (including CSV), text-based
PDF, DOCX and XLSX previews up to 8 MiB per file. XLSX previews read stored cell
values without running formulas or macros. A formula without a cached value appears
with its expression and a warning. Results are paged by character offset.
Large documents may be truncated.

#### Discord

1. Create a bot in the [Discord Developer Portal](https://discord.com/developers/applications).
   Enable **Message Content Intent** on the Bot page. Discord may require approval.
2. Open **Settings → Apps, MCP & Skills → Discord** and enter the bot token. Studio verifies
   the bot and retrieves its public application ID. Use **Replace token** if you rotate it.
3. Choose **Add to server** if the bot is not installed yet. Studio preselects
   **View Channels** and **Read Message History**. Choose a server and review
   access in Discord. Limit permissions to the intended channels. Anyone using
   this connection can read what the bot can read.

Try “List my Discord servers, then summarize recent posts in #general.” The tools
list servers, channels and active threads and read recent messages in server
channels and threads. Personal DMs, message posting and training on Discord messages
are outside this connector. Follow the [Discord Developer Policy](https://support-dev.discord.com/hc/en-us/articles/8563934450327-Discord-Developer-Policy).

#### Telegram

1. In Telegram, message [@BotFather](https://t.me/BotFather), send `/newbot` and copy the
   token it returns.
2. Open **Settings → Apps, MCP & Skills → Telegram** and paste the token. Studio checks it with
   Telegram and stores it on the backend. Use **Replace token** if you revoke it.
3. Message the bot, or add it to a group. It sees only what is sent after that.

Try “What did people send my Telegram bot today?” or “Reply to Ada on Telegram that I'm
on it.” The tools list chats, read recent messages and send a message as the bot. Telegram
keeps a bot's incoming messages for 24 hours and has no older history. In a group the bot
sees only commands and replies to it unless you turn privacy mode off in BotFather or make
it an admin. A bot that delivers to a webhook offers only **Send Message**. After
removing a webhook, use **Check connection** to restore the read tools. Turn **Send Message**
off under the connector's tools for a read-only setup. Your personal chats are never
reachable: this is a bot, not your account.

### GitHub

Open **Settings → Apps, MCP & Skills → GitHub** and follow the link to GitHub's
[fine-grained token form](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/managing-your-personal-access-tokens).
Studio fills in the name, description and read permissions for repository contents,
metadata, issues and pull requests. Choose the owner, repositories and expiration.
Review the permissions, generate a token and paste it into Studio. An organization
may require approval. You can also use an existing token. Its permissions determine
which actions GitHub allows.

### HubSpot

Under **Development → MCP Connectors**, create an MCP connector and add Studio's
redirect URL. HubSpot picks the scopes. Paste the client ID and secret on the
connector's sign-in form.

## Connect Blender MCP

Blender MCP is **disabled by default**. Unsloth Studio downloads a pinned, checksum-verified
runtime on first enable/test and caches it on the backend machine. No commands,
Git or pip installs are needed. Subsequent starts use the cache without internet.
The Blender add-on is installed separately. No MCP archive or source is shipped
in Unsloth Studio's Python package or desktop build.

1. Open the chat's **MCP** menu, pick **Blender**, approve the execution warning and choose
   **Enable Blender MCP**. Use a tool-capable model with MCP enabled for the chat.
2. Open **Setup help → Download Blender add-on** for
   [Blender's official page](https://www.blender.org/lab/mcp-server/).
3. In Blender 5.1+, enable **Preferences → System → Network → Allow Online Access**.
   Drag the website's install button into Blender twice: first to add the Blender
   Lab repository, then to install MCP. Alternatively, search **MCP** in
   **Get Extensions** after adding the repository.
4. Enable and start the add-on bridge, keep Blender open, then **Test connection**.
   A Blender that is not on `PATH` (an unpacked Linux tarball) shows as not found
   until this test reaches it.

**Enable Blender MCP** also turns MCP on in the current chat. Every chat keeps its
own MCP setting, so in another chat turn MCP on from the **+** menu. If the model
looks for Blender or runs `pip install bpy` in its sandbox, that chat has no
Blender tools: MCP is off there, or its project limits the MCP servers. The
**Editor preview** panel below is a separate add-on; scene edits do not need it.

A green dot means Blender is connected; amber means only the MCP server is connected.
Setup help stays in the same Blender entry. Advanced settings configure the bridge
port (default `9876`) and optional Blender executable. This port is not an HTTP URL.

The bridge uses loopback on the **Unsloth Studio backend machine**, not a remote browser.
Unsloth Studio does not install or launch Blender during setup. Approved tools can run
Python, write files and launch background Blender. Existing tool permissions apply;
external model providers receive tool results. Keep the unauthenticated bridge local.

The downloaded runtime excludes the large API/manual reference corpus and its three
offline documentation tools. The official source is
https://projects.blender.org/lab/blender_mcp (GPL-3.0-or-later).
The pinned revision and SHA-256 are in `backend/integrations/blender/runtime.py`.
Downloads are staged and verified before activation; failures leave the server
disabled and can be retried with **Enable Blender MCP**. Merely opening the dialog
or launching Unsloth Studio does not download anything.

On a Studio host using its managed HTTPS tunnel, the operator can set
`UNSLOTH_STUDIO_HOSTED_BLENDER_MCP=1` to offer scene inspection and mesh
editing from the built-in **Blender** entry. Start the Blender Lab add-on on the
same host at `127.0.0.1:9876`. The Studio owner enables it and approves scene
access in chat. This mode offers typed scene tools while the local-command
policy continues to govern Python execution and background Blender processes.

## Connect Unity, Unreal Engine, Godot, Figma or Roblox Studio

These are **disabled by default** and work like Blender: open the chat's **MCP** menu, pick
**Unity** or **Unreal Engine** (Godot, Figma and Roblox Studio are under **More**), approve the
execution warning and choose **Enable**. Each app runs its own MCP server, so Unsloth Studio downloads
nothing: it connects to `http://127.0.0.1:<port>/mcp` on the backend machine, or for Roblox Studio
starts the launcher Studio ships.

Unity, Unreal Engine, Godot and Blender MCP run code outside Unsloth's sandbox, even with **Sandbox High**
on. That code can access any file the app can, including files outside your project. In **Run
automatically** mode, enabled MCP tools can run without asking.

| App | MCP server | Default | Notes |
|---|---|---|---|
| Unity | [MCP for Unity](https://github.com/CoplayDev/unity-mcp) | 8080 | Start the server in **Window → MCP for Unity** with the HTTP transport. **Test connection** turns green once an Editor has joined (`/api/instances`). |
| Unreal Engine | Epic's [Unreal MCP](https://dev.epicgames.com/documentation/unreal-engine/unreal-mcp-in-unreal-editor) plugin (UE 5.8+) | 8000 | Turn on **Unreal MCP** and **All Toolsets** in Edit > Plugins (off by default in 5.8); no auth. For the community [EngineWire](https://github.com/ChiR24/Unreal_mcp) plugin set port 3000 and the project folder in Advanced settings: Unsloth reads `Saved/MCP/capability-token` on every connection and sends it as `X-MCP-Capability-Token`. |
| Godot 4 | [Godot MCP Native](https://github.com/yurineko73/Godot-MCP-Native) | 9080 | Install from AssetLib (Asset Store in 4.7), enable the plugin, then click **Start Server** in its **MCP** tab (or tick **Auto Start**). It listens on every network interface, so turn on its auth token on a shared network and add it as a custom server with an `Authorization: Bearer <token>` header instead. |
| Figma | Figma desktop app, Dev Mode **Enable desktop MCP server** | 3845 | Read-only (no canvas writes); needs a Dev or Full seat. Windows and macOS. |
| Roblox Studio | Built into Studio: **Assistant → Manage MCP Servers → Enable Studio as MCP server** | stdio | Unsloth runs `%LOCALAPPDATA%\Roblox\mcp.bat` (Windows) or `RobloxStudio.app/Contents/MacOS/StudioMCP` (macOS). |

These rows are always listed. When Unsloth Studio cannot find an editor on the backend machine (PATH, the standard app folders, Unity Hub editors, Epic launcher installs), its row reads **Not installed**; it still opens and works once the editor is installed elsewhere.

Like Blender, these tools run code in the editor on this computer, so they follow the same
gate as local commands: owner only, and off while Remote access or LAN access is on.
Advanced settings change the port. Tools are named `mcp__<id>__*` (`unity`, `unreal`, `godot`, `figma`, `roblox`).

## Live 3D editor preview

In a single chat on your local Studio installation, select **Editor preview**,
choose Blender, Godot, Unity, Unreal Engine, or Roblox Studio, then download
the adapter. Each zip contains editor-specific installation instructions.
Start a preview in Studio and paste the pairing code into the adapter.

Drag to orbit, Shift-drag to pan, or scroll to zoom. With focus on the
viewport, use the arrow keys, Shift with the arrow keys, or **+** and **−**.
The adapter moves the editor viewport camera. Chat scene edits continue to
use the editor's MCP server.

Local preview sessions use Studio with Remote Access off. Closing the panel
ends the session. If you restart the editor, start a new preview and copy its
new pairing code.

For an editor running on a Studio host, start Studio with
`UNSLOTH_STUDIO_HOSTED_EDITOR_PREVIEW=1` and its managed HTTPS tunnel. From
loopback, the signed-in owner can create a hosted session with
`POST /api/editor-preview/host/sessions/{editor}` and pair the returned code
in the editor on that host. The same owner can then open **Editor preview**
through the managed link. The adapter connects over loopback. Closing the
remote viewport leaves the editor paired so it can be reopened.
Hosted previews use a WebSocket for frames and camera controls, with HTTP
polling available when the socket cannot connect. The panel follows the
Blender, Godot, or Unity scene or the Unreal level bound to the current chat.

For hosted Godot, enable **Godot MCP Native** and the Unsloth Preview adapter
in the project. Start Godot with `UNSLOTH_GODOT_HOSTED_SCENES=1`. Bind its MCP
server to `127.0.0.1:9080`, enable bearer-token authentication, and give
Studio that same 64-character hexadecimal token in
`UNSLOTH_STUDIO_HOSTED_GODOT_MCP_TOKEN`. The hosted tools inspect and create
native meshes, then save and open the current chat's scene.

For hosted Unity, open a licensed project with Unity Pipeline installed. Copy
`integrations/unity/UnslothHostedScene.cs` from the Studio backend into the
project's `Assets/Editor` folder with the Unsloth Preview adapter. Give
Studio the absolute Unity CLI and project paths in
`UNSLOTH_STUDIO_HOSTED_UNITY_CLI` and `UNSLOTH_STUDIO_HOSTED_UNITY_PROJECT`.
When starting the Editor on the host, give it the local pairing file in
`UNSLOTH_UNITY_PAIRING_FILE`. The hosted integration uses Unity's MCP server
for the scene command while the preview streams the active Unity Scene view.

For hosted Unreal, enable **Unreal MCP** and **Python Editor Script Plugin**
in the editor project. Install `integrations/unreal/unsloth_hosted_scene.py`
from the Studio backend into the project's `Content/Python` folder and call
`unsloth_hosted_scene.register_when_ready()` from `init_unreal.py`. Set Unreal
MCP to listen on `127.0.0.1:8000` with a dedicated private `ServerUrlPath` in
the form `/mcp-` followed by 48 random hexadecimal characters. Give Studio
that same path in `UNSLOTH_STUDIO_HOSTED_UNREAL_MCP_ROUTE` and set
`UNSLOTH_STUDIO_HOSTED_UNREAL_MCP=1`. A signed-in Studio owner can then enable
Unreal Engine in the chat's **MCP** menu. The hosted tools inspect, create, and
move actors and save a separate level for each chat.

## Large tool catalogs

A server can expose dozens of tools with long descriptions and deeply nested
parameter schemas: Notion's catalog alone is about 65,000 tokens. Every tool is
listed in full while the catalog takes at most a tenth of the model's context
window. An external connection is sized against the smaller of its configured and
served windows, or its provider catalog's; with no known window, and on a ChatGPT
subscription, it gets the full listing.

Past that, Unsloth searches tools the way Claude Code and Codex do. The model gets
`mcp_tool_search`, whose description names every tool with a one-line summary,
instead of the schemas. A search ranks the catalog with the SQLite FTS5 BM25 index
and rank fusion the knowledge base uses (tool names and descriptions searched
separately) and loads the best matches, exact names always; the model then calls
them with their full schemas. A tool the model calls by name loads the same way.

Up front, the listing also carries a tool a `tool_choice` forces, the tools mapped
to take an attached image, and, within a third of the window, the tools the chat
ran on earlier turns (so the prompt prefix the model server caches holds) and up
to five tools ranked against the user's message. Tools a turn loads stay within
half of the window, the oldest leaving first; a tool too large for that is refused
with a message naming it.

On a later message, Unsloth looks up tools by itself when the message plainly asks for
one ("show me my open issues"), and the chat shows it as **Unsloth found tools**. An
ordinary reply ("give me more details") adds nothing, and the model can always run
`mcp_tool_search` itself.

On llama.cpp and Strata connections the tool list stays the same for the whole
chat, so the server can reuse its prompt cache: new matches go after the message.
For a custom, vLLM, SGLang or Ollama connection, turn on **Keep the MCP tool list
fixed** in its **Advanced settings**. It is off by default, because servers treat a
call to a tool missing from the request's own list differently:

- oMLX and vLLM accept it.
- SGLang drops it unless started with `SGLANG_FORWARD_UNKNOWN_TOOLS=true`, and so do
  some Ollama models. If the reply comes back empty, Studio asks again with the tools
  listed, so the server reads the whole chat.
- llama.cpp can call a different tool instead. Use the **llama.cpp** connection type,
  which handles this.

To help a local model reuse its prompt cache when a follow-up mentions a new
topic, start Studio with `UNSLOTH_STUDIO_MCP_SEARCH_ONLY=1`. For oversized
catalogs, Studio advertises only `mcp_tool_search`, forced tools and tools
mapped to an attached image. The model may need extra search calls to find a
tool, and smaller models may miss tools they need. Only the value `1` turns it
on, and it is an environment variable only, with no toggle in Settings.

```sh
UNSLOTH_STUDIO_MCP_SEARCH_ONLY=1 unsloth studio
```

```powershell
$env:UNSLOTH_STUDIO_MCP_SEARCH_ONLY = "1"; unsloth studio
```

## Unsloth Decisions MCP

When the Decision API is on (**Settings → API**), the chat's **MCP** menu lists
**Unsloth Decisions**. Enable it and a tool-capable chat model can call `decide`,
which asks the local Laya model the same typed questions `POST /v1/systemone`
answers (`noul`, `choice` and `score`), with the model chosen in Settings.

Other MCP clients reach the same tool at `http://127.0.0.1:8888/mcp/decisions/`
(use the actual Unsloth port). It takes the credentials `/v1/systemone` takes, so
send an Unsloth API key as `Authorization: Bearer sk-unsloth-...`.

<a id="studios-own-mcp-server"></a>

## Unsloth Studio's own MCP server

Unsloth Studio has its own MCP server at `/mcp/`. Coding agents such as Claude Code and
Codex can use it to load models, chat, generate images, audio and video,
transcribe, train and export. Every tool goes through Unsloth Studio's own routes as
your API key, so it sees what that key may see and nothing more.

### Turn it on

The server is off by default. While it is off, `/mcp/` answers 404. A request
with a valid full access API key gets a 404 that says the server is off and how
to turn it on; every other request gets a plain 404. The Unsloth
Studio owner turns it on in Settings > Agents with **Allow agent connections**.
Starting Unsloth Studio with `UNSLOTH_STUDIO_ENABLE_MCP=1` also turns it on and
locks the switch, which then reads "Set by UNSLOTH_STUDIO_ENABLE_MCP."

The endpoint is `http://127.0.0.1:8888/mcp/` on the default port. Always use
the trailing slash. Use your own address and port when they differ, for example
the LAN address or the Cloudflare tunnel URL.

### Authentication

Every request needs an Unsloth Studio API key: `Authorization: Bearer sk-unsloth-…`.
Create one in **Settings → API**. Unsloth Studio refuses everything else with 401:

- no key, an empty key, or a placeholder key such as `not-needed`, even when
  keyless API access is on;
- a signed-in session token;
- a revoked or expired key;
- the keys Unsloth Studio mints for its own recipe and Deep Research workflows.

A managed account's key works too. Its tools act for that account only.

Unsloth Studio does not offer OAuth. The OAuth discovery paths answer 404, so clients
that probe them fall back to the key.

A browser page from another site gets 403 `Origin not allowed for Unsloth Studio MCP`.
This also blocks browser-based MCP inspectors. Command-line agents send no
Origin and are not affected.

### Breaking changes

The static `UNSLOTH_STUDIO_MCP_TOKEN` is retired. A request that sends it gets
401 with this detail:

```
The MCP static token is no longer supported; use an Unsloth Studio API key (sk-unsloth-…)
```

If the variable is still set, Unsloth Studio logs one warning at startup. Unsloth Studio no
longer refuses to start when the token is missing.

The tools changed:

| Old tool | New tool |
|---|---|
| `list_local_models` | `list_models` |
| `get_training_status` | `studio_status` |
| `stop_training` | `cancel` with `kind="training"` |
| `validate_recipe` | `run_recipe` with `mode="validate"` |
| `get_recipe_job_status`, `get_recipe_job_dataset` | `get_job` with `kind="recipe"` |
| `load_checkpoint` and `export_gguf` | `export_model` |

`studio_status` and `start_training` keep their names, but now run as your key.

### Set up an agent

#### One command

`unsloth mcp add` writes the agent's MCP entry for you. It supports
`claude-code`, `codex`, `cursor` and `generic`:

```bash
unsloth mcp add claude-code
unsloth mcp add codex --url http://192.168.1.20:8888
unsloth mcp add cursor --dry-run
```

- The entry names the `UNSLOTH_API_KEY` environment variable, never the key
  itself, and the command never prints a key. Pick another variable with `--env-var`.
- It finds a running Unsloth Studio on this computer, or takes `--url`.
- `--dry-run` prints the entry it would write and writes nothing. Running it
  again changes nothing.
- A config file it creates is readable by you only (mode 0600).
- `codex` also sets `tool_timeout_sec = 300`.
- `generic` prints a JSON entry to paste into any other agent's config.

Then check the connection:

```bash
unsloth doctor --mcp
```

It checks that Unsloth Studio answers, that your key works, and that the MCP
server is on. It also warns when an agent's tool timeout is under 240 s, because
a long chat reply, or a load given a longer `wait_s`, can take that long.

#### By hand

Each one reads the key from the `UNSLOTH_API_KEY` environment variable, so set
it before you start the agent. Replace `http://127.0.0.1:8888` with your own
address.

**Claude Code** (macOS or Linux):

```bash
claude mcp add --transport http --scope user unsloth-studio http://127.0.0.1:8888/mcp/ --header 'Authorization: Bearer ${UNSLOTH_API_KEY}'
```

**Claude Code** (Windows PowerShell):

```powershell
claude mcp add --transport http --scope user unsloth-studio http://127.0.0.1:8888/mcp/ --header 'Authorization: Bearer ${UNSLOTH_API_KEY}'
```

**OpenAI Codex**:

```bash
codex mcp add unsloth-studio --url http://127.0.0.1:8888/mcp/ --bearer-token-env-var UNSLOTH_API_KEY
```

Then set `tool_timeout_sec = 300` under `[mcp_servers.unsloth-studio]` in
`~/.codex/config.toml`.

**Long calls.** A long chat reply or a song can take minutes, so raise your client's tool timeout above 240 s. For Codex that is
`tool_timeout_sec = 300` above. For Claude Code, start it with
`MCP_TOOL_TIMEOUT=300000 claude` (the value is in milliseconds).

**OpenCode**, in `~/.config/opencode/opencode.json`:

```json
{
  "mcp": {
    "unsloth-studio": {
      "type": "remote",
      "url": "http://127.0.0.1:8888/mcp/",
      "oauth": false,
      "headers": {
        "Authorization": "Bearer {env:UNSLOTH_API_KEY}"
      }
    }
  }
}
```

**Hermes Agent**, in `~/.hermes/config.yaml`, then run `/reload-mcp` in Hermes:

```yaml
mcp_servers:
  unsloth_studio:
    url: "http://127.0.0.1:8888/mcp/"
    headers:
      Authorization: "Bearer ${UNSLOTH_API_KEY}"
```

**OpenClaw**, in `~/.openclaw/openclaw.json`:

```json
{
  "mcp": {
    "servers": {
      "unsloth-studio": {
        "url": "http://127.0.0.1:8888/mcp/",
        "transport": "streamable-http",
        "requestTimeoutMs": 300000,
        "headers": {
          "Authorization": "Bearer ${UNSLOTH_API_KEY}"
        }
      }
    }
  }
}
```

**Mistral Vibe**, in `~/.vibe/config.toml`:

```toml
[[mcp_servers]]
name = "unsloth_studio"
transport = "streamable-http"
url = "http://127.0.0.1:8888/mcp/"
tool_timeout_sec = 300

[mcp_servers.auth]
type = "static"
api_key_env = "UNSLOTH_API_KEY"
api_key_header = "Authorization"
api_key_format = "Bearer {token}"
```

**DeepSeek Harness**, appended to `~/.dsh/cordis.patch.yml`:

```yaml
- insert:
    - id: mcp-unsloth-studio
      name: '@deepseek-ai/dsh-mcp-client'
      config:
        serverName: unsloth-studio
        transport: streamable-http
        url: "http://127.0.0.1:8888/mcp/"
        headers:
          Authorization: !!js '`Bearer ${process.env.UNSLOTH_API_KEY}`'
```

**VS Code**, in `.vscode/mcp.json` or your user `mcp.json`. It asks for the key once
and keeps it:

```json
{
  "inputs": [
    { "type": "promptString", "id": "unsloth-key", "description": "Unsloth Studio API key", "password": true }
  ],
  "servers": {
    "unsloth-studio": {
      "type": "http",
      "url": "http://127.0.0.1:8888/mcp/",
      "headers": {
        "Authorization": "Bearer ${input:unsloth-key}"
      }
    }
  }
}
```

**Gated models.** An API key never uses the Hugging Face token saved in Unsloth
Studio. To load, download or train a gated model, add a second header beside
`Authorization`: `X-Unsloth-HF-Token: hf_…`. The agent then never has to see the
token in chat.

### Tools

| Tool | What it does |
|---|---|
| `studio_status` | What is loaded, loading and running: chat, image, video, speech-to-text and embedding models, training, export and GPUs. |
| `list_models` | Models Unsloth Studio can serve, by kind or by Audio page `workflow`. With `model`, its training defaults. With `source="catalog"`, the image, video and audio models it can download, with their size and whether they fit on the GPU now. |
| `load_model` | Load a chat, image, video or speech-to-text model, downloading it first if needed. Leave `kind` out and it is read from the catalog or the model's task. Reports progress, waits up to `wait_s` (50 s by default) and lists what it unloaded. |
| `unload_model` | Unload a model, or every chat, speech, image, video and speech-to-text model with `kind="all"`. The embedding model stays. |
| `plan_load` | Preview a load without loading anything: GGUF variants and sizes, bytes to download, and the models it would unload. `kind` is inferred as for `load_model`. |
| `download_model` | Download a model ahead of time without loading it. Follow it with `get_job`; `load_model` waits for it. `kind` is inferred as for `load_model`. |
| `chat` | Ask the loaded model, with optional images, thinking controls and a `response_format`. Reports progress and returns a `cancel_id`. |
| `embed` | Embed up to 2048 texts, or rank them against a `query` and return the `top_k` best matches. |
| `system_one` | Ask the Decision API typed questions. The Decision API must be on. |
| `generate_image` | Text to image, image to image, inpaint, edit, reference, outpaint and upscale, one image or a batch of seeds or prompts. Left out, steps and guidance follow the loaded model. |
| `generate_audio` | Clone, speak, edit, convert, music and separate, on the loaded model or a named `model`. |
| `transcribe` | Speech to text, or translation to English; `speakers` labels who speaks, and `expected_text` adds a match score. |
| `analyze_audio` | A clip's duration, loudness, true peak, clipping and speech span, plus a match score against `expected_text`. |
| `generate_video` | Start a video, with a seed, frame count, last frame and image or audio references. One renders at a time and the rest queue. Follow it with `get_job`. |
| `get_job` | The state of a video, recipe, export, training or load job. With `wait_s` it waits for the job to finish or move on. |
| `list_media` | Earlier images, audio clips, videos, transcripts and saved voices, a page at a time. |
| `voices` | List, save, rename and delete saved voices. |
| `run_recipe` | Validate, preview or run a Data Recipe. |
| `datasets` | List, check, upload, download and follow training datasets, and upload image datasets for image LoRA training. |
| `start_training` | Start LLM, text-to-speech or image LoRA training. A config with no dataset or an unknown setting is refused. Follow it with `get_job`. |
| `list_training_runs` | Past runs and their checkpoints, by name. |
| `export_model` | Export a checkpoint to GGUF, merged weights, a LoRA adapter or the base model. An upload to the Hub is private unless `private` is false. |
| `find_app_tools` | What the apps shared with agents can do. Listed only while an app is shared. |
| `use_app_tool` | Run one tool of a shared app. |
| `cancel` | Stop running work of a given kind; the kinds are listed in the tool's schema. |

Long work keeps running in Unsloth Studio when a tool call times out.
Follow every long job with `get_job(kind=…, id=…, wait_s=…)`: it checks every 2 s and returns once the job finishes, its status changes (for an export or a training run, also its phase), or `wait_s` runs out.
`wait_s` is at most 240; 50 stays under Codex's 60 s default tool timeout, and longer waits need a longer client timeout.
`load_model` waits up to `wait_s` too (50 s when unset), then returns `status: "loading"` and a `job_id` for `get_job(kind="load")`.
Stop work with `cancel`; `cancel(kind="load", id=job_id)` stops a load.
Unsloth Studio runs one export at a time, so `export_model` is refused while another export runs, and cancelling an export job stops only that job's own step.

### Choose tools

Every tool is on by default, including tools added by a later update. The
Unsloth Studio owner turns single tools off in Settings > Agents with **Choose tools**.
The choice covers the whole installation and every API key. A tool that is off
is left out of `tools/list`, and a call to it fails with
`[tool_disabled] <tool> is turned off in Unsloth Studio. The owner can turn it on in Settings > Agents.`
A prompt is hidden while a tool it reads (`studio_status` or `list_models`) is
off. The forced switch from `UNSLOTH_STUDIO_ENABLE_MCP=1` does not lock the tool
choices.

Agents read the tool list when they connect, so an agent that is already
connected keeps showing a tool you turned off until it reconnects. Its calls to
that tool are refused at once.

### Connected apps

An agent can use an app connected in **Settings → Apps, MCP & Skills** without a
second setup. Open the app there and turn on **Share with agents**. The agent then
gets `find_app_tools` and `use_app_tool`; reconnect it if it was already connected.
Unsloth Studio makes each call with the saved sign-in, and the agent never sees it.

- Only tools that run without asking work, because an agent's call cannot show an
  approval card. Any other call is refused and names the tool to set to **Allow** on
  the app's page. The app's [permission](#permissions) applies as usual.
- An app or tool that is turned off is off for agents too.
- Sharing is off by default, is set per account, and cannot be turned on with an API
  key. Moving the app to another address turns it off.
- Apps that run as a local command, the editors above and Unsloth's own tools cannot
  be shared.

### Kind inference

`load_model`, `plan_load` and `download_model` take an optional `kind`. Left
out, it is the kind of the matching catalog row (`list_models(source="catalog")`),
else the kind `list_models` reports for a downloaded model, else `"llm"`. So
`load_model(model="unsloth/FLUX.2-klein-4B")` loads the image model. A name with
no organization that matches one catalog row, such as `"FLUX.2-klein-4B"`, means
that row. A load of a repo the chat route cannot read says which `kind` to pass.

### Models from Unsloth Studio chat

The chat's **Unsloth Studio** tools row can load and unload image, video and
speech-to-text models, so a chat can load an image model and then draw with it.
It works only within these limits:

- It never unloads the model serving the chat. It downloads an image or video
  model first, so Unsloth Studio can check it fits beside the chat model, then
  loads it. A load that would need the chat model's memory is refused, and the
  message says what the user can change. Under Keep multiple models loaded set
  to Off, an image or video load or download is refused, before anything
  downloads, while a chat model is loaded on this computer; set it to When they fit.
- It loads and downloads only models in the Unsloth Studio catalog, never another
  Hugging Face repo, a local folder, a checkpoint or an export, and never with a
  Hugging Face token.
- It cannot load or unload chat, text-to-speech or music models, or use
  `kind="all"`. `plan_load` stays agent only.
- A chat started with an inference only API key gets no server-side tools, so it
  has no Unsloth Studio row and cannot load, unload or download.
- A load is followed to the end inside the tool call. When the call ends first,
  Unsloth Studio still finishes a load it has started.

### Media and files

Generated images, audio and videos are saved to Unsloth Studio's galleries, the same as
in the UI. Tools return each item's id, its `url` and a `download_url`. The
`download_url` works without the API key for about an hour. It is bound to your
account and stops working when Unsloth Studio restarts, so call `list_media` for a
fresh one. The `url` needs the same `Authorization: Bearer` key.

`return_media` sets what else comes back. For images and video it defaults to
`"inline"`: small images inline, large ones as a preview plus a link, and a video
as a thumbnail plus a link. `"preview"` sends a small image of `preview_px` pixels
(1024 by default), and `"link"` sends no media at all. Audio defaults to `"link"`.
Pass `"inline"` to get a short clip itself. The MP4 is never sent inline.

`list_media` pages through earlier images, audio clips, videos, transcripts and
saved voices; pass its `next_cursor` back to get the next page. `voices` saves a
voice from a clip, so `generate_audio` can reuse it as `reference={"voice_id": ...}`.
A gallery video is an input too: `{"video_id": ..., "frame": "last"}` for an
image, or `{"video_id": ..., "start_s": ..., "end_s": ...}` for its sound.

Media inputs can be an Unsloth Studio id, inline data, or a file path. **A file path
works only when the agent runs on the Unsloth Studio computer** and connects over
loopback. From any other computer, send the data or an Unsloth Studio id instead.
An MCP request is limited to 4 MiB, so inline data has to fit in that. Send
larger media as an Unsloth Studio id, or as a path from the Unsloth Studio computer. A remote
agent can upload a large audio file, up to 200 MiB, to `POST /v1/audio/inputs` with its API key
and pass the returned `id` as `input_id`. The route takes the file's raw bytes as
the request body with a `Content-Length`, not a multipart form or JSON, and an
optional `name` query parameter:

```bash
curl -X POST "http://127.0.0.1:8888/v1/audio/inputs?name=meeting.mp3" \
  -H "Authorization: Bearer $UNSLOTH_API_KEY" \
  --data-binary @meeting.mp3
```

`transcribe` sends files up to 25 MB directly. Larger files, and audio given by
id, are uploaded to Unsloth Studio first, and their transcript is saved to Audio
history. Translation needs a file under 25 MB. Transcribing from a URL or a
YouTube link is not supported. `timestamps` needs a speech-to-text model that
times segments, such as Qwen3-ASR (audio.cpp) or Parakeet-TDT; other models
refuse it, and translation never has timestamps.

`studio_status` lists the loaded audio model's `audio_options`, such as its
built-in voices. Pass them to `generate_audio` in `options`. A voice or other
listed value is matched without regard to case, and a value the model does not
list is refused.

Tool results never contain paths on the Unsloth Studio computer. Checkpoints are named
`<run folder>` or `<run folder>/checkpoint-N`. Exports are named relative to
Unsloth Studio's exports folder, and `export_model` takes only a relative
`save_directory`.

### Prompts

The server also offers two prompts, which Claude Code shows as slash commands:
`make_short_film` and `build_dataset_and_train`. Each one reads what is loaded
and which catalog models fit on the GPU right now, then lays out the tool calls
for the job.

### Known limits

- An API key cannot unload a chat model that was loaded from a local folder.
  Unsloth Studio shows such a model to API keys under an opaque reference, and the
  unload route does not resolve it. Unload it in the Unsloth Studio UI.
- Unsloth Studio runs one Data Recipe job at a time, and a recipe job id is not tied to
  an account. Anyone with a key who knows the id can read that job's status.
- Models can be unloaded between calls when an idle timeout is set. Tools then
  say to load the model again.

### Explicit LLM GPU placement

The agent versions of `plan_load` and `load_model` accept an optional
`gpu_ids` list for `kind="llm"`. After checking the current Studio GPU picker,
pass `[0]` for one card or `[0, 1]` for a pool of cards. The list must be nonempty
and contain unique, non-negative integers; booleans, strings and fractional
values are refused. Omit the field or pass `null` to preserve existing placement
behavior, including saved load settings. It cannot be combined with
`device="cpu"` or `gpu_layers=0`.

CUDA and ROCm IDs are physical GPU indices; Vulkan uses ggml device ordinals.
Backend visibility and hardware constraints still apply. A pool makes those
cards eligible; a GGUF fitter may use only the subset that fits the model.
This requests placement and does not verify which cards hold the model.
Check runtime telemetry after loading.

`plan_load` forwards the pool to the memory estimator as `selected_gpu_ids`;
`load_model` forwards it to the load API as `gpu_ids`. Planning does not load
anything, and its eviction predictions retain their existing upper bounds.
For independent models, use distinct model IDs, enable Keep multiple models
loaded and plan each subsequent load with `alongside=true`. Check evictions
before continuing. GPU selection does not add duplicate-model aliases or
override eviction settings.
