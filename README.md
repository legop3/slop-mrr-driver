# SlopDriver — local MRR vision driver

A standalone, normal MultiRoombaRover client. Uses a local vision-language model, not a rover bridge or server plugin. No changes to MRR required. Designed for an RTX 2060 6 GB with NVIDIA Container Toolkit and Docker Compose v2.

## Quick start

Docker Compose v2 (2.30+ for GPU syntax), NVIDIA driver and NVIDIA Container Toolkit are the only host prerequisites. See https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html if GPU access is not configured.

Save the repository's [compose.yaml](https://github.com/legop3/slop-mrr-driver/blob/main/compose.yaml) and run:

```sh
docker compose up -d
```

Open http://localhost:8088. Enter your MRR URL in Settings, save, choose a vision model (Qwen3-VL 4B is preselected), click Download & use, watch progress, and optionally run the vision smoke test. The driver automatically adopts the assigned rover or chooses an available one. No .env file, no separate model service, no model-pull command, no local build. Settings, model files and memory survive restarts in the named volume.

The image includes Ollama and the driver, with a supervisor and internal-only model API. GHCR is published after automated tests and a CPU container startup smoke test. For updates use `docker compose pull && docker compose up -d`. For logs use `docker compose logs -f`.

The dashboard is loopback-only by default; use an SSH tunnel for remote access. You can configure an optional dashboard password in Settings (username driver); use TLS if reverse proxying. Never publicly expose the dashboard. The local model test uses a real image and reports elapsed time and Ollama's loaded-model VRAM usage; it is not a navigation benchmark. If the 4B model offloads onto CPU, choose/download the 2B model or reduce context length in Settings.

After saving the server URL and downloading a vision model, the driver connects, selects a rover, waits for permission, undocks and starts its saved mission automatically. The default mission is independent MRR participation: the player chooses its own intentions and activities. The dashboard is not needed during operation. Container restarts and ordinary network/turn interruptions resume the desired mission after obtaining fresh permission; no stale commands are replayed. Pause / Escape persists a paused mode across restarts. Disconnect disables automatic reconnect until enabled again. Dock failures and unsupported models require attention; a completed goal pauses the mission. Verify physical stop and rover-side deadman behavior before unattended operation.

The AI owns its nickname: it can propose a new name on any navigation decision, and periodically considers changing it while connected and idle. Changes use MRR's normal nickname event, preserve the same identity, are persisted after server acknowledgement, and appear in the timeline. A short anti-spam cooldown prevents rapid renaming.

## Architecture

- Socket.IO user/driver handshake, normal server assignment and turn permissions; no force, no server permission bypass. Full snapshots + ordered JSON patches + resync. Public chat init and updates, manual bot-tagged chat, sensorFrame, roverState, roster.
- Authorized WHEP receiver via aiortc, with native MRR JPEG snapshot fallback. Exactly one selected rover feed; WHEP DELETE on teardown. Snapshot timestamps require host and server clocks synchronized. The dashboard uses the same decoded camera image as the model.
- Ollama vision planner receives real camera image, telemetry, local goal, relevant session data, public chat, previous action outcomes and persistent landmark observations. Structured JSON is validated before motion. Chat and image text are untrusted context, not commands. Model does not control arbitrary tools or permissions.
- Stop-and-observe control: inference while stationary, bounded motion primitives at 10 Hz, independent 20 Hz software watchdog, fresh frame and sensor checks, model-selected wheel speeds and duration. Large scene changes during inference invalidate the decision. Turn loss, confirmed hardware hazards and stale feeds stop motion; normal bumper contact is replanned. Docking and passive mode are handled through the native command lifecycle, not a client-side lock. The model can be wrong; it is not a safety sensor.
- Relative odometry from reported incremental distanceMm/angleDeg only. Breadcrumbs are session-local, persistent SQLite decision history and observations are tied to rover ID. Not metric mapping, not SLAM, no false position when odometry absent.
- Web UI: camera, mission, observe/arm/stop, model decision summaries and timing, wheel commands, sensor coverage, session, chat, context, timeline, odometry and persistent recent observations.

## Driving behavior

The default speed limit is the rover-advertised maximum (MRR protocol maximum 500 mm/s). The player directly chooses signed wheel speeds and duration through a validated tool interface. Bumper contacts, battery state, proximity signals and missing optional sensors do not latch autonomy off. MRR permissions, explicit rover movement locks, reported cliff/wheel drop/overcurrent, and stale camera or telemetry still prevent motion. The client cannot guarantee a stop across a network partition or process crash; rover-side deadman behavior remains essential. The AI can choose short reverse motions only when it has evidence of a clear rear path. Native undock/resume and auto-dock use the normal MRR command event, with state-based completion and error reporting. The model can request docking; critical battery prompts native docking or waiting on charge. Hardware sequencing remains in RoverD.

## Testing

```sh
python -m unittest discover -s tests -v
docker compose logs -f
```

CI compiles and imports the app, runs pure policy tests and builds the image. Hardware, live MRR compatibility, WHEP ICE traversal, model response latency and VRAM must be tested on the intended system. MRR interface references:
- https://github.com/legop3/MultiRoombaRover/blob/main/docs/spectator-bot.md
- https://github.com/legop3/MultiRoombaRover/blob/main/webui/src/controls/commandPipeline.js
- https://github.com/legop3/MultiRoombaRover/blob/main/server/src/services/sessionService/index.js
- https://github.com/legop3/MultiRoombaRover/blob/main/docs/rover-protocol.md


## LLM player architecture

One local vision-language model makes the decisions. The player receives previous and current camera images, current sensor readings, MRR chat/session information, an ongoing intention, the previous tool call and its measured result, and durable personal memory. It can choose direct wheel motion, camera tilt, headlights, brief horn, chat, MRR TTS, native docking/undocking, nickname, waiting, and permitted rover changes. While waiting for a turn it can chat instead of trying to drive. The controller does not choose a route or automatically reverse or turn on behalf of the model. It validates commands and maintains MRR permissions, bounded command lifetime, physical stop conditions, and connection/docking lifecycle. The Drive page shows intentions, model output, actual paired camera input, executed action/outcome, and personal memory. No separate navigation model or localization requirement. Model accuracy and inference speed on a real rover remain hardware-dependent.

The player uses named directional controls (like keyboard driving) with model-selected pace and step, rather than asking it to calculate arbitrary wheel speeds. The static mapping does not choose a direction or plan a route. A zero-speed command is not considered movement. Identical camera views are omitted to reduce inference work; changed views are retained. Previous action results remain in the context without replaying bad assistant outputs as examples. Dock transitions are polled before starting another inference.

The player now assesses visible traversable floor to the left, ahead and right before selecting an action. The current image retains up to 640×480 detail, and small measured movements preserve visual history. Actual dock entry/exit transitions are included in its context, including unintended returns and the last driving command. These are observations, not a separate path planner; the model still chooses the route.

## Player attention and activity

One LLM has two kinds of turns, scheduled serially: visual driving/interaction and focused conversation/identity reviews. The first review provides an opportunity to choose an identity; later reviews consider new chat or periodically reflect on the ongoing activity. The model can keep its name, stay silent, speak, chat, or change its activity. No canned conversation or forced message. Both turns share a persistent profile, intention and memory. Messages arriving during review remain pending. Travel steps are .35, 1.2 and 3 seconds; turn and reverse durations retain their previous limits. The model receives nominal travel distances at the rover's speed limit, and chooses the extent. Normal MRR permissions and physical command interruption remain in place.

Conversation review has a cooldown measured after completion and leaves at least one visual turn between reviews when driving is available. Old and new chat are supplied without duplicate message text. A late review cannot send messages or change the identity after the operation epoch changes.

Navigation experience retains contact events, measured failed motion and the preceding viewpoint separately from chat and waiting. When the player repeatedly waits with blocked visible floor or a physical movement fails, the same model receives a focused reconsideration turn. The model distinguishes turning in place from traveling through a visible corridor; no recovery direction is picked by code. Existing physical motion gates remain active.

## Bounded inference and memory stability

Driving sends one labeled vision attachment containing the full current view and, when useful, a smaller previous panel. This avoids separate per-image vision token allocations. Optional context is fitted to a compact byte budget; actual Ollama prompt and generation token counts are measured. If response headroom is too low, the player keeps using a compact input profile without changing the configured runner context size. The context size, selected model and stored memories are not modified automatically. Failed requests are discarded, with bounded exponential retry delay. Activity records selected-model loaded/unloaded or allocation changes reported by Ollama and inference token metrics to help distinguish context pressure from real runner failures. Conversation reviews are bounded separately.
