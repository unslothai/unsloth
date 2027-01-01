# Connector artwork

Studio serves these files from `public/connector-logos` with a one-day cache, so bump `LOGO_VERSION` in `connector-layout.tsx` when replacing one. The gallery, setup,
app rows, details and chat picker all use `ConnectorLogo` in
`connector-layout.tsx`. Adding an app to the SVG or PNG list keeps requests
for its artwork on the Studio origin.

| Connector | Source |
| --- | --- |
| Dropbox | [Dropbox logo kit](https://brand.dropbox.com/logo), `Logos/Dropbox/Glyph/Glyph_128.svg`. The file includes transparent padding. |
| Discord | [Discord branding](https://discord.com/branding), `Discord-Symbol-Blurple.svg`. |
| Gmail, Google Drive, Calendar, Sheets, Docs, Slides | 2026 icons from `www.gstatic.com/images/branding/productlogos/<product>_2026/v2/web/192px.svg` (Sheets: `sheets_2026q3/v1`), as used on workspace.google.com. |
| Google Workspace | Gradient G, `www.gstatic.com/images/branding/googleg_gradient/2x/googleg_gradient_standard_48dp.png`. |
| Hugging Face | Reuses the model hub's `public/hub/profile/logo/hf.svg`. |
| Atlassian | Logo mark from the atlassian.com header (`#1868DB`). |
| Airtable, Intercom, monday.com | [gilbarbara/logos](https://github.com/gilbarbara/logos): `airtable.svg`, `intercom-icon.svg`, `monday-icon.svg`. |
| ClickUp, Canva, Supabase, Linear, PostHog | [svgl](https://github.com/pheralb/svgl), `static/library/`. `posthog-dark.svg` turns the black head white, as PostHog's dark wordmark does. |
| Telegram | `telegram.org/img/t_logo.svg`, the logo on telegram.org: gradient circle with a white plane. |
| Kling AI (`kling-ai`, `kling-ai-cn`) | Official icon from [klingai-tech/claude-plugin](https://github.com/klingai-tech/claude-plugin), `assets/kling-logo.png`. |

Single-colour glyphs (Simple Icons) are wrong for multi-colour marks: they knock out detail such as the Hugging Face face and hands.

These marks identify the respective services and belong to their owners.
