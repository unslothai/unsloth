# Mesh nodes

**Status:** external inventory, health probes, and managed Studio-node lifecycle; added 2026-11-26

Studio can use models served by other machines through its existing Custom,
MLX, vLLM, Ollama, SGLang, and llama.cpp connections. MLX is a frontend preset
for the existing Custom transport, not a separately managed provider. Those
connections already provide saved credentials, model discovery, the Connected
model picker, and streaming chat. The mesh layer gives them a machine-oriented
identity without adding another inference proxy.

## Node model

`GET /api/mesh/nodes` requires an authenticated Studio subject and returns
`protocol_version: 1` plus the local Studio node and each saved self-hosted
external connection. `GET /api/mesh/node/info` returns only the local node.

Every node has a stable namespaced ID, kind, display name, enabled/health state,
and explicit capabilities:

- `studio:*` is the local Studio installation. Its capabilities include model
  listing, chat, load, and unload.
- `external:*` is a passive view of an existing provider row. It advertises only
  model listing and chat. Studio does not manage its processes or model
  lifecycle, and its inventory health is `unknown` until actively checked.
- `studio-node:*` is a remote Studio instance verified during registration. It
  uses an existing Custom provider row for model discovery and chat, plus a
  small mesh registration record for its remote identity and lifecycle rights.

Model IDs remain scoped by node ID. Two servers may expose the same model ID
without one shadowing the other. Inventory responses redact URL userinfo, query
strings, and fragments; API keys never belong in the inventory API.

## Health probes

`POST /api/mesh/nodes/{node_id}/probe` actively checks one connection through
the existing provider connection test. It returns `healthy` or `unhealthy`, the
check time, the provider's sanitized result, and an optional model count.
Disabled nodes return `disabled` without network traffic. Probing the local
Studio ID returns its current process health.

There is no background health loop and no inferred health from a previously
saved model list.

## Managed Studio registration

`POST /api/mesh/nodes/register` accepts a display name, Studio base URL, an
optional RSA-encrypted API key, and optional model selections. Registration
requires an interactive UI session. Managed nodes cannot yet be shared across
accounts; that needs a separate lifecycle-permission decision.
In the app, **Settings → Connections → Add a connection → Unsloth Studio** uses
this route. After registration, the existing provider-update path applies the
form's advanced settings and normal sync places the models in the Connected
picker. The provider response carries the backend-owned `mesh_node_id`, so a
user renaming the connection does not lose its managed identity.

The backend normalizes the connection to `/v1`, verifies `GET /api/health` is an
Unsloth Studio service, and reads `GET /v1/models`. It then creates the Custom
provider through the existing credential and account-policy path. Selected
models must be present in the discovered catalog; omitting the selection enables
all discovered models. If the mesh metadata write fails, the provider and its
saved credential are rolled back.

For a verified `studio-node:*`,
`POST /api/mesh/nodes/{node_id}/models/load` and
`POST /api/mesh/nodes/{node_id}/models/unload` accept `{"model": "..."}` and
call the remote Studio management API outside `/v1`. Every lifecycle call:

- requires the managed registration and an enabled connection;
- restricts the model to the connection's enabled model list;
- uses the existing saved-credential policy;
- rechecks the remote Studio identity, including its installation ID when one
  was available at registration;
- requires an explicit success response from the remote operation.

Passive external connections cannot use these lifecycle routes.

## Desktop hub pairing is not mesh registration

The desktop app's **Settings → Remote & LAN → Connection profiles** flow is a
separate client-side pairing surface. It verifies a Studio `/api/health`
identity, signs in with that hub's own username/password session, and routes the
desktop UI's chat and model state to the selected hub. It does not create a
`studio-node:*` inventory record, does not grant model load/unload lifecycle
rights, and does not discover hubs. Mesh inventory and managed-node lifecycle
remain the server-to-server mechanism described above. A passive external
connection still appears only as `external:*` with model-listing and chat
capabilities.

See `docs/superpowers/specs/2026-11-26-desktop-remote-pairing-design.md` and the
verification record at
`docs/superpowers/verification/2026-11-26-desktop-remote-pairing.md`.

## Scope

This slice intentionally excludes SSO, automatic placement, automatic discovery,
session migration, and load/unload on passive MLX/vLLM connections. Inference
continues through the existing provider path. Desktop hub pairing is implemented
as a separate client-side slice, not as managed mesh membership. Cross-account
managed-node sharing is also excluded.
