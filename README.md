# SlopDriver

A vision-language model that drives a [MultiRoombaRover](https://github.com/legop3/MultiRoombaRover) rover. It runs entirely on one 6 GB graphics card (built and tested on an RTX 2060) and connects as a normal MRR user: same turns, same permissions, no server changes.

## Run it

You need Docker Compose, an NVIDIA driver and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). Save [compose.yaml](compose.yaml), then:

```sh
docker compose up -d
```

Open http://localhost:8088, open Settings, enter your MRR server address and save. The first start downloads the model (3.4 GB). After that it connects, takes a rover, waits for its turn and drives, with or without the dashboard open.

- **Mission**: type something like "find the kitchen". Leave it empty and it explores on its own.
- **Observe only**: it looks and decides, but nothing is sent to the rover.
- **Stop** (or Escape): stops the wheels and stays stopped, also after a restart.

The model needs about 3.7 GB of free GPU memory. The container is capped at 3 GB of system memory.

## How it drives

The model gets the current camera picture and a short plain-text description of its situation, and answers with one action. That takes about 2 seconds when exploring and 3 on a mission:

| Action | What the model decides |
| --- | --- |
| `approach` | Points at a thing in the picture; the rover drives up to it |
| `go` | Points at a spot of open floor; the rover drives there |
| `turn_left`, `turn_right` | How many degrees to spin on the spot |
| `back_up` | How many centimetres to reverse |
| `look_around` | Spin a full circle, then choose a direction from the pictures |
| `wait`, `dock`, `undock`, `headlight`, `done` | |

Small vision models are poor at inventing wheel speeds but good at pointing at what they see, so pointing is the steering wheel. While the rover is still rolling, the next decision is already being made, so on open floor it keeps moving.

On a mission every step is two questions to the same model. First, with only the picture: what is here, is the goal visible, and where. Then, with that answer and the history: what to do. Asked in one go, it tends to see whatever it was hoping to find.

There is no separate object detector. The boxes and points are text the language model writes after looking at the picture.

### What is the model and what is code

The model chooses every destination, turn and reverse. There is no path planner, obstacle avoider, wander mode or fallback driver. If the model stops answering, the rover stands still.

Code does four things:

1. **Converts** the chosen pixel to a heading and distance, and holds that line using the wheel encoders.
2. **Stops** on a bump, a drop-off, a lifted wheel, stuck wheels, a stale camera or sensors, or the end of its turn. It only stops. Getting out again is up to the model.
3. **Remembers** measurements, and what people in chat say about the mission, and states them as facts: where it has been, what it hit, where the thing it saw is now ("red ball is 60 degrees to your left, about 2 m"), which directions it has already looked.
4. **Offers only actions that are possible right now.** Forward is not on the list while the bumper is pressed. If the model said it can see its goal, spinning away is off the list; if it said it cannot, driving up to it is. After a turn it has to drive, back up or look around before turning again. At critical battery it has to try docking.

Docking is the rover's own homing, which is unreliable, so it is a last resort: offered only when the battery is low or someone asks for it.

People in chat can give it missions by name ("slop, go find the fish") and cancel them ("slop, stop that"). They can't replace a mission set in the dashboard, and it gives up on a chat mission after ten minutes. Turn this off in Settings.

It chooses its own name after driving around for a bit, may change it every few hours, and people can ask it to ("slop, pick a new name"). It always answers to "slop" too. Typing a nickname in Settings turns this off.

It can add a camera picture to a chat message, and does when it finishes a mission. Pictures go to [Litterbox](https://litterbox.catbox.moe), a free public host: anyone with the link can see them, and they are deleted after 3 days. Turn this off in Settings.

Before each move to a spot, the model also boxes the obstacle nearest the path. If the rover is too wide to pass, it stops short of the thing or the model has to pick again.

A mission only ends when a second, separate look at the picture agrees that the goal is there and close. That suits "find" and "go to" missions; clear open-ended ones yourself. A move that would run straight back into something it just hit is refused, and the model is told why. When the touchless bumper senses something in front, the rover slows down.

### Camera

Rovers have very different lenses. The driver measures the lens by itself: when the model turns the rover, it compares the picture before and after with the measured angle. Once four measurements agree, the result is saved per rover and kept. Until then it assumes 110 degrees. Set the camera height in Settings if it isn't about 20 cm: too low and it stops short of things, too high and it drives into them.

Bumper or cliff sensors that are permanently on are detected and ignored once the rover has moved 25 cm with them still on. The dashboard lists them.

## Settings worth knowing

- **Driving speed** is 250 mm/s by default, always below the rover's own limit.
- **Distance between wheels** is 235 mm for a Roomba. If turns come out too short or too long, adjust this.
- **Speak chat messages** also reads its messages aloud through the rover. Off by default.
- The dashboard only listens on this computer. Set a password (user name `driver`) before exposing it any further, and put TLS in front.

Environment variables: `LLM_URL` uses an already running llama-server instead of starting one. `RECORD_DIR` saves every picture, prompt and answer, which is the best way to see why it did something.

Upgrading from the old version keeps your server address, nickname and identity. The old Ollama model in the volume is not used any more; `docker compose exec slop-mrr-driver rm -r /data/models/blobs /data/models/manifests` frees its 3.2 GB.

## Safety

This moves a real machine. The stops above run on this computer, so they cannot help if the network drops mid-move; that depends on the rover and server. The model can misjudge what it sees. Keep it away from stairs unless the rover's cliff sensors work.

## Development

```sh
pip install -r requirements.txt pytest
python -m pytest
```

`tools/sim_eval.py` scores a running driver against [SlopSim](https://github.com/legop3/slopsim-roverd)'s true rover position: distance covered, area seen, bumps, and whether it reached the goal.

| File | |
| --- | --- |
| `slopdriver/brain.py` | Everything the model is told and may answer |
| `slopdriver/agent.py` | The look, decide, act loop |
| `slopdriver/pilot.py` | Carries out one move, and stops |
| `slopdriver/world.py` | Odometry, trail, bumps, noted things |
| `slopdriver/geometry.py` | Pixel to floor position, lens measurement |
| `slopdriver/mrr.py` | MRR connection, camera, chat, commands |
| `slopdriver/photos.py` | Shares a camera picture as a link |
| `slopdriver/llm.py` | Model download, llama-server, requests |
