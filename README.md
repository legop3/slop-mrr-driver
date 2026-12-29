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
- **Stop** (or Escape): stops the wheels, leaves the MRR site and stays away, also after a restart. **Drive** or **Observe only** brings it back.

The model needs about 3.7 GB of free GPU memory. The container is capped at 3 GB of system memory.

## How it drives

It only takes Roombas: rovers that report a Roomba battery and have wheel encoders, bumpers and proximity sensors. It drives the one MRR assigns, and asks for another only if that one isn't a Roomba. The Rover button at the top shows who is on which rover and asks MRR for the one you pick, like clicking it on the MRR page. After a restart MRR assigns one again.

The model gets the current camera picture and a short plain-text description of its situation, and answers with one action. That takes about 5 seconds:

| Action | What the model decides |
| --- | --- |
| `approach` | Points at a thing in the picture; the rover drives up to it |
| `go` | Points at a spot of open floor; the rover drives there |
| `turn_left`, `turn_right` | How many degrees to spin on the spot |
| `turn_to` | Picks something it remembers outside the picture; the rover turns to face it |
| `back_up` | How many centimetres to reverse |
| `push` | Boxes a light, loose thing in front of it; the rover shoves it half a metre |
| `look_up` | Tilts the camera up, describes what is there, and levels it again |
| `laser` | Points its laser straight ahead for 4 seconds |
| `note` | Writes a lasting fact in its notebook, which it keeps across restarts |
| `take_photo` | Keeps the picture in its album with a caption, and shows it in chat |
| `mark`, `return_to` | Names the spot it is on; turns toward a place it knows |
| `new_goal` | Chooses another overall goal |
| `tell` | A story, a joke or who it is, in several spoken pieces. It writes them itself, from what it really did |
| `honk`, `tune`, `dance` | Horn, a melody it makes up, a wiggle on the spot |
| `wait`, `dock`, `undock`, `headlight`, `done` | |

`tune` needs the MRR permission "Use MIDI beeper", which is off for normal users. Most extras rest for a few minutes after use.

Small vision models are poor at inventing wheel speeds but good at pointing at what they see, so pointing is the steering wheel. It works strictly in turns: stand still, take a picture, look, decide, move. An earlier version already took the next picture near the end of a drive to save time, and then acted on a view that no longer matched.

On a mission every step is two questions to the same model. First, with only the picture: what looks most like the goal, what else could that be, is it really the goal, and where. Then, with that answer and the history: what to do. Asked in one go, it tends to see whatever it was hoping to find, and making it voice a doubt first more than doubled how often the yes or no was right on a small set of real pictures.

There is no separate object detector. The boxes and points are text the language model writes after looking at the picture.

When the picture is very dark it switches on the MRR room lights, and its own headlight if two pictures in a row are still really dark. With the headlight on every picture is bright, so after 30 seconds, and then less and less often up to every 5 minutes, it switches it off for a moment to see if it still needs it. It also goes off on the dock and when the driver leaves. If someone switches the room lights off again it leaves them off for half an hour. This is code, not the model, which hardly ever thought of it. Turn it off in Settings.

### Its own goals

Without a mission it chooses an overall goal for itself, like photographing every high shelf, and keeps it across restarts. From its notebook, the chat and what it saw lately it thinks of four, checks them for things it could not really do, and picks one. From then on the goal is one line in what it reads before each decision; how to go about it is up to the model. After ten minutes it may choose another. Missions come first.

People can suggest one ("slop, make it your goal to meet every robot"), and the dashboard has a button to make it pick another. Turn this off in Settings.

### Knowing where it is

It counts wheel turns. Wheels also turn when it is wedged under a stair or stuck on a cable, so during every move the camera checks that the view changes. If it does not, the move ends, the model is told it is stuck, and the distance that never happened is taken back.

### What is the model and what is code

The model chooses every destination, turn and reverse. There is no path planner, obstacle avoider, wander mode or fallback driver. If the model stops answering, the rover stands still.

Code does four things:

1. **Converts** the chosen pixel to a heading and distance, and holds that line using the wheel encoders.
2. **Stops** on a bump, a drop-off, a lifted wheel, stuck wheels, a stale camera or sensors, or the end of its turn. It only stops (`push` is allowed to touch things, and ends by itself). Getting out again is up to the model.
3. **Remembers** measurements, and what people in chat say about the mission, and states them as facts: where it has been, what it hit, where the thing it saw is now ("red ball is 60 degrees to your left, about 2 m"), which directions it has already looked.
4. **Offers only actions that are possible right now.** Forward is not on the list while the bumper is pressed. If the model said it can see its goal, spinning away is off the list; if it said it cannot, driving up to it is. After a turn it has to drive, back up or look around before turning again. At critical battery it has to try docking.

Docking is the rover's own homing, which is unreliable, so it is a last resort: offered only when the battery is low or someone asks for it.

People in chat can give it missions by name ("slop, go find the fish") and cancel them ("slop, stop that"). They can't replace a mission set in the dashboard, and it gives up on a chat mission after ten minutes. Turn this off in Settings.

It chooses its own name after driving around for a bit, may change it every few hours, and people can ask it to ("slop, pick a new name"). It always answers to "slop" too. Typing a nickname in Settings turns this off.

It can add a camera picture to a chat message, and does when it finishes a mission. Pictures go to [Litterbox](https://litterbox.catbox.moe), a free public host: anyone with the link can see them, and they are deleted after 3 days. Turn this off in Settings.

It makes a remark of its own at most every 75 seconds while people are chatting, and every 4 minutes otherwise. Answers to people come right away.

Every decision takes two looks at the same picture. In the first the model only reports what is there: the nearest things on the floor, and whether what the mission needs is among them. In the second it decides, and only then is it told about the past: its last ten actions, what it saw in the directions outside the picture, how long it has been at it, and what keeps getting in its way. It can't be one question: with the past in front of it, a small model reports remembered things as if they were in the picture.

The things from the first look are boxed and put on a floor plan, so that the model can be told what is around it. They never stop or shorten a drive: judging by the boxes what is in the way overruled two of three drives, often wrongly. Only what the rover feels does: its bumper, its floor sensors, and a line straight back into what it just hit.

It knows the other robots by name, colour and driver from MRR's list. It can't reliably tell two similar greens apart, and coloured room light doesn't help.

A mission only ends when a second, separate look at the picture agrees that the goal is there and close. That suits "find" and "go to" missions; clear open-ended ones yourself. A move that would run straight back into something it just hit is refused, and the model is told why. When the touchless bumper senses something in front, the rover slows down.

### Camera

Rovers have very different lenses. The driver measures the lens by itself: when the model turns the rover, it compares the picture before and after with the measured angle. It adds up the evidence from several turns and accepts the answer once no single turn could change it. Then it does the same for the camera's height and tilt, from how fast the floor streams past on straight drives. Both are saved per rover, and rovers with the same camera tilt hardware share the lens and the height. Until then it assumes 110 degrees and 10 cm. These numbers matter: with the height set to twice the real one, everything looks twice as far away and it drives into things.

The camera is levelled whenever it takes over a rover, because whoever drove before may have left it tilted.

It also finds the padded bars at the sides of its own picture, whatever their colour: they are the only thing whose edges stay in the same place wherever it drives. After 20 pictures from different spots their outline is saved per rover, and they are blacked out in what the model gets. Before that it took them for people, robots and plushies. Pictures in chat still show them.

The wheels lose track in every slip and shove. So each picture is compared with the ones it took before from the same rover: where one shows a place again, the camera corrects where the rover is and which way it faces. It needs that rover's own lens measured first, which happens by itself while driving. The map shows how many places it knows by sight.

The map also shows which floor it drove over, where it bumped into something, and where its touchless bumper sensed something it never touched. Things felt fade after 15 minutes, because robots and toys move on. All of it reaches the model as plain sentences; it still picks every move.

Things it sees go into an index with small photos (the Things button), kept for good in `/data/places/<server>/finds`. The photos decide what is the same thing, since the model calls it something else in every other picture. People are left out. Click a thing on the map or in the index to open it, and "Bigger" for a large map that can be moved and zoomed.

Bumper or cliff sensors that are permanently on are detected and ignored once the rover has moved 25 cm with them still on. The dashboard lists them.

## Settings worth knowing

- **Driving speed** is 250 mm/s by default, always below the rover's own limit.
- **Distance between wheels** is 235 mm for a Roomba. If turns come out too short or too long, adjust this.
- **Speak chat messages** also reads its messages aloud through the rover. Off by default.
- The dashboard only listens on this computer. To open it from other devices on your network, set a dashboard password in Settings (the user name is `driver`), put `DASHBOARD_BIND=0.0.0.0` in a file named `.env` next to `compose.yaml`, and run `docker compose up -d`. Don't forward that port to the internet: there is no encryption. Use a VPN like Tailscale or WireGuard, or a reverse proxy with TLS.

Environment variables: `LLM_URL` uses an already running llama-server instead of starting one. `RECORD_GB` is the space for recordings (10 by default, 0 turns them off).

Every MRR server is another building with other rovers, so what it remembers is kept for each server apart, in `/data/places/<server>`: notes, things, photos, goals, camera measurements, its name, its mission and its keys. Change the server address in Settings and it starts fresh there; change it back and it knows the old place again.

Upgrading from the old version keeps your server address, nickname and identity. The old Ollama model in the volume is not used any more; `docker compose exec slop-mrr-driver rm -r /data/models/blobs /data/models/manifests` frees its 3.2 GB.

## Recordings

Everything it does is written to `/data/recordings`, one folder per hour: every question to the model with its exact pictures, prompt, allowed answers and answer; every command sent and the reply; wheel speeds, sensors and position whenever they change; chat, moves, results and errors; and one small picture a second while it moves. It is a `log.jsonl` with the pictures next to it. The oldest hours are deleted at 10 GB, and it stops recording when less than 5 GB of disk is free. Passwords and tokens are left out.

```sh
docker compose exec slop-mrr-driver python -m slopdriver.story                      # which hours there are
docker compose exec slop-mrr-driver python -m slopdriver.story 20261226-15          # what happened
docker compose exec slop-mrr-driver python -m slopdriver.story 20261226-15 --from 15:20:00 --to 15:21:00 --full
docker compose cp slop-mrr-driver:/data/recordings/20261226-15 .                     # with pictures
```

Times are UTC in the container.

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
| `slopdriver/geometry.py` | Pixel to floor position, lens and camera height measurement |
| `slopdriver/grammar.py` | Keeps the answers valid and compact |
| `slopdriver/mrr.py` | MRR connection, camera, chat, commands |
| `slopdriver/recorder.py`, `story.py` | Records everything; prints it |
| `slopdriver/photos.py` | Shares a camera picture as a link |
| `slopdriver/llm.py` | Model download, llama-server, requests |
