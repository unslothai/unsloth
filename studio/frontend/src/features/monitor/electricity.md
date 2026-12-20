# Energy and electricity estimates

Open Settings → System → Electricity cost. Enable tracking, select a meter, enter prices and save. On the Monitor page choose Session, Latest generation, Today, This month or All time. The floating panel shows session readings in Detailed view. Clicking its heading opens settings.

## Schedule

Use one, two or three zones as starting templates, or add more with + Zone. Each zone can have multiple time intervals. Split adds an interval. Assign each interval a zone. Edit starts in local HH:MM, starting at midnight. The next start is the exclusive end of the current interval. Each zone must be used. One-minute resolution allows up to 1,440 intervals. Presets are examples, not official tariffs. A blank rate means unpriced. Zero means free.

Settings affect new readings. Historical charges keep their original price. Changing currency requires clearing priced history to avoid adding different currencies. The code accepts three-letter currency labels and does not convert currencies.

## Measurement and storage

- GPU is the default. CPU and combined modes require optional CPU package watts from the system response. No hardware drivers are installed. GPU totals require readings from every displayed GPU. Avoid combined mode on devices with shared package power.
- Estimated watts = (selected sensor watts + other watts) / (efficiency percent / 100). At 100% with no extra watts this is raw sensor power. Current hourly cost uses the current rate. Instantaneous numbers include other applications.
- While enabled and signed in, the UI polls the system and API monitor roughly every three seconds. Adjacent readings are linearly interpolated and integrated at minute and request boundaries. Gaps over 15 seconds and missing readings are excluded. Closed, suspended or throttled clients may miss usage. A browser lock coordinates tabs where available.
- Generation is the union of observed request windows, including queuing and prefill. The latest continuous window appears in Latest generation. Cost per 1,000 output tokens equals the generation cost times 1,000 divided by reported completion tokens. Requests need API monitoring. Missing or partial telemetry can make estimates unavailable or incomplete. This is a local electricity estimate, not cloud billing or a measurement of one process.
- Prices, local daily totals, session totals and the latest generation summary are stored in this browser profile, shared by users of that profile for this origin. No prompt or reply text is persisted by this feature. Session restarts with a new UI runtime. Delete statistics removes a local date range inclusively after confirmation, or all history. Keeping tracking enabled starts a new reading after deletion. Clearing site data removes these settings and totals.
- Run the calculation tests from studio/frontend with node --experimental-strip-types --test tests/monitor-electricity.test.ts.
