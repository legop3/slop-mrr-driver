# SlopDriver — local MRR vision driver

A standalone, normal MultiRoombaRover client. Uses a local vision-language model, not a rover bridge or server plugin. No changes to MRR required. Designed for an RTX 2060 6 GB with NVIDIA Container Toolkit and Docker Compose v2.

## Start on Fedora

Install the NVIDIA driver and NVIDIA Container Toolkit for Docker using NVIDIA's official instructions. Check GPU access:

```sh
nvidia-smi
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
git clone https://github.com/legop3/slop-mrr-driver.git
cd slop-mrr-driver
cp .env.example .env
# Set MRR_URL and optionally nickname / dedicated identity.
nano .env
docker compose up -d --build
docker compose exec ollama ollama pull qwen3-vl:4b-instruct
```

Open http://127.0.0.1:8088 on the Fedora desktop. For a remote browser, use an SSH tunnel (ssh -L 8088:127.0.0.1:8088 your-fedora-host). Do not expose this control UI to the public internet. Optional UI_PASSWORD enables HTTP Basic auth, username driver; use TLS if reverse proxying. The Ollama port is not exposed. NVIDIA toolkit: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html

Connect MRR, choose a rover, request control, enter a goal, then Observe only. Check the actual model observations against the image. Arm only after testing emergency stop and verifying physical safety in a flat enclosed supervised environment. STOP / Escape disarms. Disconnect or release when finished. No autonomous resume on reconnect. Model is configurable in .env; 4B instruct Q4 is roughly 3.3 GB on disk, actual VRAM depends on image, context, desktop usage and runtime. If GPU offloads to CPU, try qwen3-vl:2b-instruct and pull it first. Check docker compose exec ollama ollama ps. No speed or full-GPU claim until measured.

## Architecture

- Socket.IO user/driver handshake, normal server assignment and turn permissions; no force, no server permission bypass. Full snapshots + ordered JSON patches + resync. Public chat init and updates, manual bot-tagged chat, sensorFrame, roverState, roster.
- Authorized WHEP receiver via aiortc, with native MRR JPEG snapshot fallback. Exactly one selected rover feed; WHEP DELETE on teardown. Snapshot timestamps require host and server clocks synchronized. The dashboard uses the same decoded camera image as the model.
- Ollama vision planner receives real camera image, telemetry, local goal, relevant session data, public chat, previous action outcomes and persistent landmark observations. Structured JSON is validated before motion. Chat and image text are untrusted context, not commands. Model does not control arbitrary tools or permissions.
- Stop-and-observe control: inference while stationary, bounded motion primitives at 10 Hz, independent 20 Hz software watchdog, fresh frame and sensor checks, conservative speed, no blind reverse. Large scene changes during inference invalidate the decision. Turn loss, missing safety data, bump/cliff/wheel drop/proximity, charging/help or stale feeds latch disarm. The model can be wrong; it is not a safety sensor.
- Relative odometry from reported incremental distanceMm/angleDeg only. Breadcrumbs are session-local, persistent SQLite decision history and observations are tied to rover ID. Not metric mapping, not SLAM, no false position when odometry absent.
- Web UI: camera, mission, observe/arm/stop, model decision summaries and timing, wheel commands, sensor coverage, session, chat, context, timeline, odometry and persistent recent observations.

## Safety and limitations

The client cannot guarantee a stop across a network partition or process crash. Verify rover-side deadman timeout and physical stop behavior first. Use an enclosed test space; never near stairs, people or pets. The default requires real cliff and bumper/wheel-drop data. Custom rovers without those sensors are intentionally blocked; REQUIRE_CLIFF=false and REQUIRE_BUMP=false are explicit supervised-test overrides for appropriate flat enclosed setups, not substitutes for sensors. Proximity threshold is a raw sensor signal, not distance; calibrate LIGHT_BUMP_LIMIT to hardware. There is no blind bump recovery, dock/undock, physical accessory manipulation, audio control, or automatic chat posting. The model observes relevant session activity but local operator goals are the only authority. A 4B VLM is fallible and cannot promise reliable navigation. No autonomous control when MRR refuses it.

## Testing

```sh
python -m unittest discover -s tests -v
docker compose logs -f driver ollama
```

CI compiles and imports the app, runs pure policy tests and builds the image. Hardware, live MRR compatibility, WHEP ICE traversal, model response latency and VRAM must be tested on the intended system. MRR interface references:
- https://github.com/legop3/MultiRoombaRover/blob/main/docs/spectator-bot.md
- https://github.com/legop3/MultiRoombaRover/blob/main/webui/src/controls/commandPipeline.js
- https://github.com/legop3/MultiRoombaRover/blob/main/server/src/services/sessionService/index.js
- https://github.com/legop3/MultiRoombaRover/blob/main/docs/rover-protocol.md
