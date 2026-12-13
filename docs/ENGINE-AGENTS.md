# Driving the engine from a script or a model

The Mac app is one way to process a game. `osb-engine` (in a checkout:
`uv run processing/spikes/engine.py`) is the other: everything the app
does with the engine goes through files and commands, so a script, or a
model working for the user, can do the same. This page is written to be
handed to such a model as it is.

The recording folder (the merged `manifest.json` and every segment file)
must already be on disk; the engine downloads nothing and sends nothing.

## The loop

```
osb-engine status    job.json      # one JSON line; "next" is the command to run
osb-engine prepare   job.json      # minutes: sync, pitch fit, questions
osb-engine questions job.json      # what is waiting for an answer
osb-engine answer    job.json <question> <flags>
osb-engine prepare   job.json --answers <recording>/engine/answers.json
   ... questions / answer / prepare again until nothing is pending ...
osb-engine run       job.json      # hours: the game video
```

A job is `{"schemaVersion": 1, "recording": "<folder>"}`
(`schemas/engine-job.schema.json`).

- `prepare`, `run` and `status` print progress as JSON lines
  (`schemas/engine-event.schema.json`). `questions` and `answer` print one
  JSON document.
- Exit codes: 0 done, 2 bad job, answers or footage, 3 `run` with
  questions unanswered, 4 a step failed (the `error` event names its
  log), 130 stopped.
- Every command can be run again: finished steps are skipped, and an
  answer to an earlier round is ignored.
- `run` takes hours (rec7: about 8.5 h on an M2 Pro). Start it in the
  background, read its `progress` events (`fraction`, `etaS`), and don't
  start a second one on the same recording. Stopping it (SIGINT or
  SIGTERM) is safe; the same command carries on.

## The questions

`questions` prints, for each pending question: `ask` (what is asked),
`howToAnswer` (the answers and the `answer` flags for each), and the
pictures to look at, as absolute paths. Look at the pictures; don't
answer from the numbers alone.

**cameras** (only when the phones couldn't be stitched): two panoramas,
one with each phone on the left. Say which shows the pitch in one piece.

    osb-engine answer job.json cameras --left main

**pitch**: `overlay` is the empty pitch with the fitted lines in red.
The points are the pitch's four corners and `halfway line near the camera`
(any point on the halfway line, as close to the cameras as it can be
seen). Every point has a close-up (`points.<name>.closeup.image`, 900 x 600):
the fitted lines in red and a ring where the fit puts the point
(`closeup.fit`, in the close-up's pixels).

    osb-engine answer job.json pitch --approve
    osb-engine answer job.json pitch \
        --closeup 'left corner flag=412,318' \
        --closeup 'far right corner flag=455,297' \
        --keep 'halfway line near the camera' --skip 'far left corner flag'

`--closeup NAME=X,Y` is the pixel of that point's close-up where the
point really is. Give all four corners where they can be seen: corners
fix the pitch only together. A corner the fit puts outside the picture is
offered at its edge; when one is there, or was skipped, the next round
also lists the box and circle keypoints, which do the job without it.
Points not named are left out of the refit. The engine refits and asks
again with the next round, with new close-ups: approve when the lines sit
on the paint. A wrong pitch spoils everything after it, so this is the
question to take time over. When `approveAllowed` is false the points must
be marked once before approving.

The question's `format` says how many a side the game is taken to be
(11v11 until told otherwise). The goals of that format size the pitch, since
corners and a halfway line fit a pitch of any size. If the game is 9v9 or
7v7, send `--format` with the points (`--keep` the ones that are right);
it can't be changed by approving. `fit.sizedBy` says what sized the pitch:
`taps`, `paint`, `goals`, or `unknown` when no goals were found.

The teams are not asked about: prepare sorts the two sides, the keepers
and the referee by kit colour itself (`teams.py`).

`answer` checks the answer against what was asked (a point or group that
doesn't exist, a pixel outside its close-up, approving when it isn't
allowed) and exits 2 with the reason. It writes only
`<recording>/engine/answers.json`; `prepare --answers` applies it.

## Sharing is the user's decision

The pitch answer carries a `share` switch: whether the user agrees
to share that result (pictures of the pitch) to improve the
models. The app shows it to the user. `answer` records `share: false`
unless `--share` is given. A model must not pass `--share`, or run
`osb-engine share` or `label`, unless the user has said so for this game.

## What a model should hand back to the user

- The pitch overlay after the last round, if the user wants to check
  it: this answer decides the video's quality.
- From the `done` event: `output` (the video), `ballAimShare` and
  `ballLow`. `ballLow: true` means the models don't know this ball: the
  video follows the players more than the ball.
- Don't wait for `done` to say so: `run` prints a `ball` event after each
  chunk the camera has followed, and from the second chunk it carries
  `ballLow` (one chunk can't tell: rec7 gave 31% for its first and 0-2%
  for the rest). `status` has the same fields at any time, and
  `chunkDetails`: each chunk's two stages, how long they took, their logs
  and the chunk's ball share. They are of the game as it now stands: when
  a game is made again, a chunk says nothing of the last run until it is
  done again, and a ball stage whose results were kept says `kept`.
- When `ballLow` is true, tell the user, and that ball labels teach later
  models (not this video). `label <job> ball` works while `run` is still
  going, from the chunks done so far; it is the user's decision, as above.
- On exit 4: the `error` event's `message` and `log`.
