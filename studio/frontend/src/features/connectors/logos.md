# Connector artwork

Studio serves these files from `public/connector-logos` with a one-day cache, so bump `LOGO_VERSION` in `connector-layout.tsx` when replacing one. The gallery, setup,
app rows, details and chat picker all use `ConnectorLogo` in
`connector-layout.tsx`. Adding an app to the SVG or PNG list keeps requests
for its artwork on the Studio origin.

| Connector | Source |
| --- | --- |
| Dropbox | [Dropbox logo kit](https://brand.dropbox.com/logo), `Logos/Dropbox/Glyph/Glyph_128.svg`. The file includes transparent padding. |
| Discord | [Discord branding](https://discord.com/branding), `Discord-Symbol-Blurple.svg`. |
| Hugging Face | Reuses the model hub's `public/hub/profile/logo/hf.svg`. |
| Atlassian | Logo mark from the atlassian.com header (`#1868DB`). |
| Airtable, Intercom, monday.com | [gilbarbara/logos](https://github.com/gilbarbara/logos): `airtable.svg`, `intercom-icon.svg`, `monday-icon.svg`. |
| ClickUp, Canva, Supabase, Linear, PostHog | [svgl](https://github.com/pheralb/svgl), `static/library/`. `posthog-dark.svg` turns the black head white, as PostHog's dark wordmark does. |

Single-colour glyphs (Simple Icons) are wrong for multi-colour marks: they knock out detail such as the Hugging Face face and hands.

These marks identify the respective services and belong to their owners.
