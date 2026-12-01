#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 The OpenSportsBall Authors
# SPDX-License-Identifier: AGPL-3.0-only
# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["numpy>=1.26"]
# ///
"""Renders a whole game with the follow cam, in chunks, overnight.

    uv run processing/spikes/fullgame.py footage/rec3 [--start 0 | --start-segment N] [--chunk 600] [--max-chunks N] [--out fullgame]
                                                      [--features goalkick,goalframe,unsure,ball,goalin,ballhold] [--height 1440 | 1080]
                                                      [--panorama | --panorama-only]

Each chunk of the game (on Main's clock from segment 0; the readers run
on across segment switches) goes through ballwin.py (ball candidates,
~3x real time on an M-series Mac) and follow.py (player detection, path,
render, ~2.5x real time). The two run as a pipeline: the ball stage works
one chunk ahead of the follow cam, so the whole game takes about as long
as the ball stage alone. A chunk whose piece exists is skipped, so the
run can be resumed. At the end the pieces are concatenated and Main's
audio is muxed in: <recording>/<out>/game.mp4.

game.mp4 is 1440p by default (--height 1080 for 1080p). 1440p has no more
detail than 1080p (the phones' 4K is ~26 px a degree, less than either asks
for), but YouTube serves an upload of 1440p or more with VP9 and a much
higher bitrate, and on rec7 that looked clearly better than the 1080p
upload's AV1 stream; the file is roughly double (~22 GB for 95 min).
On NVIDIA the pieces are rendered at game.mp4's height and joined as they
are, straight into game.mp4 (no video.mp4 then). Elsewhere, or with OSB_RENDER_HEIGHT=1080, they are rendered at 1080p
and the join scales them up, which decodes and encodes the whole game
again (~26 min for a 95 min game; accel.render_height). Pieces left by an
earlier run decide it for the run that carries on from them.

--panorama also renders the whole field (follow.py's OSB_PANO: a fixed
equirectangular view of everything either phone sees, from the same frames
and seams as the follow view) and joins it with the same sound into
<recording>/<out>/game-panorama.mp4, with game-panorama.json saying what
the frame covers. --panorama-only makes just that file, for a game that
is already rendered: no ball stage, each chunk through follow.py's aim
"pano". A chunk whose panorama piece exists is skipped either way.

Logs: <recording>/<out>/logs/, with each chunk's camera log and path
(camlog_NN.txt, path_NN.json; score a path with playeval.py).

Keep the Mac awake for the run: it idle-sleeps otherwise (the first run
lost a night to that). `caffeinate -i -w <pid of this script's python>`,
or start it as `caffeinate -i uv run ...`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import accel  # noqa: E402
import recpaths  # noqa: E402
DETECTOR = HERE.parents[1] / "footage" / "models" / "ball_detector.pth"  # the standard ball detector (README there)
PIECE_H = accel.RENDER_H  # follow.py's render height unless the game is higher (follow.OUT_H; 16:9)
UPLOAD_BITRATE = {1440: "45M"}  # hardware H.264 lands at ~2/3 of this (~31 Mbit/s)


def run(cmd: list[str], log: Path, done_file: Path | None = None, grace_s: float = 180.0,
        env: dict | None = None) -> int:
    """Runs `cmd`, logging to `log`. If `done_file` appears and the process
    then lingers for `grace_s` (teardown hangs have happened), it is killed
    and counted as done."""
    with log.open("a") as f:
        f.write(f"\n$ {' '.join(cmd)}\n")
        f.flush()
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=None if env is None else {**os.environ, **env})
        seen = None
        while proc.poll() is None:
            time.sleep(5)
            if done_file is not None and done_file.exists():
                seen = seen or time.time()
                if time.time() - seen > grace_s:
                    f.write(f"\n[fullgame] {done_file.name} written but the process lingered {grace_s:.0f} s: killed\n")
                    proc.kill()
                    proc.wait()
                    return 0
        return proc.returncode


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("rec", type=Path)
    ap.add_argument("--chunk", type=float, default=600.0)
    ap.add_argument("--max-chunks", type=int, default=0)
    ap.add_argument("--start", type=float, default=0.0,
                    help="s on Main's clock to start from (skip a warm-up before kickoff); audio is cut to match")
    ap.add_argument("--start-segment", type=int, default=0,
                    help="start at Main's segment N instead (skip N segments of warm-up); added to --start")
    ap.add_argument("--out", default="fullgame")
    ap.add_argument("--detector", type=Path, default=DETECTOR, help="ball detector checkpoint (default: the standard one)")
    ap.add_argument("--features", default="goalkick,goalframe,unsure,ball,goalin,ballhold,roles,kickoff")
    ap.add_argument("--roles-fps", type=float, default=4.0, help="roles.py rate (people move slowly; 4 is plenty)")
    ap.add_argument("--teams", default="", help="teams.py set for roles.py (the people stage); empty: no roles")
    ap.add_argument("--events", type=Path, default=None,
                    help="also append progress as JSON lines here (engine.py reads them; see schemas/engine-events)")
    ap.add_argument("--height", type=int, default=1440, choices=(PIECE_H, *UPLOAD_BITRATE),
                    help="game.mp4's height: 1440 (the default) is for YouTube, which serves it much better than 1080")
    ap.add_argument("--panorama", action="store_true",
                    help="also write game-panorama.mp4: the whole field, rendered beside the follow view")
    ap.add_argument("--panorama-only", action="store_true",
                    help="write only game-panorama.mp4 (the game itself is rendered already, or not wanted)")
    a = ap.parse_args()
    a.panorama = a.panorama or a.panorama_only
    rec = a.rec
    manifest = json.loads((rec / "manifest.json").read_text())
    devs = {d["role"]: d for d in manifest["devices"]}
    total = sum(s["durationMs"] for s in devs["main"]["segments"]) / 1000
    a.start += sum(s["durationMs"] for s in devs["main"]["segments"][:a.start_segment]) / 1000
    chunks = []
    t = a.start
    while t < total - 1:
        # The last chunk stops 1 s short of the recording's end: the decoder
        # has hung at the very end of the final segment file.
        chunks.append((t, min(a.chunk, total - t - 1.0)))
        t += a.chunk
    if a.max_chunks:
        chunks = chunks[:a.max_chunks]
    out = rec / a.out
    (out / "pieces").mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)
    (recpaths.cache(rec) / "detect").mkdir(exist_ok=True)
    tag = "play_" + "_".join(f for f in a.features.split(",") if "=" not in f)
    print(f"{len(chunks)} chunks of {a.chunk:g} s ({total / 60:.1f} min of game) -> {out}", flush=True)
    ev_lock = threading.Lock()

    def event(**e) -> None:
        """One progress event for engine.py: chunk-level, so cheap."""
        if a.events is None:
            return
        e = {"at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **e}
        with ev_lock, a.events.open("a") as f:
            f.write(json.dumps(e) + "\n")

    def piece(k):
        return out / "pieces" / f"piece_{k:02d}.mp4"

    def pano(k):
        return out / "pieces" / f"pano_{k:02d}.mp4"

    event(event="plan", chunks=len(chunks), chunkS=a.chunk, gameS=round(total - a.start, 1),
          done=[k for k in range(len(chunks)) if piece(k).exists()],
          **({"panoDone": [k for k in range(len(chunks)) if pano(k).exists()]} if a.panorama else {}))

    def cands(start, seconds):
        return recpaths.cache(rec) / "detect" / f"ball_0_{start:g}_{seconds:g}.win.json"

    def roles_file(start, seconds):
        return recpaths.cache(rec) / "detect" / f"roles_0_{start:g}_{seconds:g}.json"

    # The pieces' height: an earlier run's pieces decide it (the join can't
    # mix heights), else accel.render_height. follow.py reads it from the
    # environment.
    made = [piece(k) for k in range(len(chunks)) if piece(k).exists()]
    render_h = (accel.video_height(made[0]) if made else None) or accel.render_height(a.height)
    os.environ["OSB_RENDER_HEIGHT"] = str(render_h)
    print(f"pieces rendered {render_h}p{' (as the pieces already made)' if made else ''}, game.mp4 {a.height}p", flush=True)

    if not a.panorama_only and "roles" in a.features and not a.teams:
        sys.exit("--teams <set> is needed for the roles feature (teams.py), or drop roles from --features")

    failed = []
    # Stop at the first failed chunk: the game can't be muxed without it, a
    # rerun resumes from the pieces and candidates already made, and a
    # failure is usually the same for every chunk (a fresh recording once
    # had every ball chunk fail after 20 min of work each).
    stop = threading.Event()

    def ball_worker():
        for k, (start, seconds) in enumerate(chunks):
            if stop.is_set():
                return
            if piece(k).exists():
                continue
            t0, rc = time.time(), 0
            # Both there from an earlier run (the game is being made again, or carried on): nothing to run.
            kept = cands(start, seconds).exists() and (not a.teams or roles_file(start, seconds).exists())
            event(event="start", stage="ball", chunk=k)
            if not cands(start, seconds).exists():  # the candidates may be there from an earlier run
                rc = run([*accel.python_cmd(), str(HERE / "ballwin.py"), str(rec), "0", f"{start:g}", f"{seconds:g}",
                          str(a.detector), "10"], out / "logs" / f"ball_{k:02d}.log", done_file=cands(start, seconds))
                if rc and cands(start, seconds).exists():
                    rc = 0  # the candidates are there; whatever happened after doesn't matter
            if rc == 0 and a.teams and not roles_file(start, seconds).exists():
                rc = run([*accel.python_cmd(), str(HERE / "roles.py"), str(rec), "0", f"{start:g}", f"{seconds:g}",
                          a.teams, f"{a.roles_fps:g}"], out / "logs" / f"roles_{k:02d}.log", done_file=roles_file(start, seconds))
                if rc and roles_file(start, seconds).exists():
                    rc = 0
            print(f"ball chunk {k}: {'ok' if rc == 0 else f'FAILED rc={rc}'} in {(time.time() - t0) / 60:.1f} min", flush=True)
            event(event="chunk", stage="ball", chunk=k, ok=rc == 0, seconds=round(time.time() - t0, 1),
                  log=str(out / "logs" / f"ball_{k:02d}.log"), **({"kept": True} if kept else {}))
            if rc:
                failed.append(("ball", k))
                stop.set()

    def pano_chunk(k, start, seconds) -> bool:
        """The panorama piece of a chunk whose follow piece is there already, or isn't wanted."""
        t0 = time.time()
        part = pano(k).with_suffix(".part.mp4")
        event(event="start", stage="pano", chunk=k)
        log = out / "logs" / f"pano_{k:02d}.log"
        rc = run([*accel.python_cmd(), str(HERE / "follow.py"), str(rec), "0", f"{start:g}", f"{seconds:g}", "pano"],
                 log, env={"OSB_PANO": str(part)})
        ok = rc == 0 and part.exists()
        if ok:
            part.rename(pano(k))
            print(f"panorama chunk {k}: ok in {(time.time() - t0) / 60:.1f} min -> {pano(k).name}", flush=True)
        else:
            failed.append(("pano", k))
            stop.set()
            print(f"panorama chunk {k}: FAILED rc={rc}", flush=True)
        event(event="chunk", stage="pano", chunk=k, ok=ok, seconds=round(time.time() - t0, 1),
              **({} if ok else {"log": str(log)}))
        return ok

    def follow_worker():
        for k, (start, seconds) in enumerate(chunks):
            if piece(k).exists() or a.panorama_only:
                # Only the panorama may be missing (asked for after the piece was made).
                if a.panorama and not pano(k).exists() and not pano_chunk(k, start, seconds):
                    return
                continue
            while not cands(start, seconds).exists() or (a.teams and not roles_file(start, seconds).exists()):
                if stop.is_set():
                    print(f"follow chunk {k}: stopped, an earlier chunk failed", flush=True)
                    return
                time.sleep(10)
            else:
                t0 = time.time()
                event(event="start", stage="follow", chunk=k)
                part = pano(k).with_suffix(".part.mp4")
                rc = run([*accel.python_cmd(), str(HERE / "follow.py"), str(rec), "0", f"{start:g}", f"{seconds:g}",
                          "play", a.features], out / "logs" / f"follow_{k:02d}.log",
                         env={"OSB_PANO": str(part)} if a.panorama and not pano(k).exists() else None)
                src = recpaths.out(rec) / "follow" / f"follow_{tag}.mp4"
                if rc == 0 and src.exists() and (not a.panorama or pano(k).exists() or part.exists()):
                    if part.exists():
                        part.rename(pano(k))  # before the piece: a piece then always has its panorama
                    src.rename(piece(k))
                    cl = recpaths.out(rec) / "follow" / "camlog.txt"
                    if cl.exists():
                        cl.rename(out / "logs" / f"camlog_{k:02d}.txt")
                    # The camera path, so the chunk can be scored (playeval.py score) without a rerun.
                    pj = recpaths.out(rec) / "follow" / f"path_{tag}.json"
                    if pj.exists():
                        pj.rename(out / "logs" / f"path_{k:02d}.json")
                    print(f"follow chunk {k}: ok in {(time.time() - t0) / 60:.1f} min -> {piece(k).name}", flush=True)
                    event(event="chunk", stage="follow", chunk=k, ok=True, seconds=round(time.time() - t0, 1))
                else:
                    failed.append(("follow", k))
                    stop.set()
                    print(f"follow chunk {k}: FAILED rc={rc}", flush=True)
                    event(event="chunk", stage="follow", chunk=k, ok=False, seconds=round(time.time() - t0, 1),
                          log=str(out / "logs" / f"follow_{k:02d}.log"))

    tb = threading.Thread(target=(lambda: None) if a.panorama_only else ball_worker)
    tf = threading.Thread(target=follow_worker)
    t0 = time.time()
    tb.start(); tf.start(); tb.join(); tf.join()
    log = out / "logs" / "concat.log"
    alst = out / "audio.txt"
    video_s = sum(seconds for _, seconds in chunks)

    def sound_input() -> list[str]:
        """Main's audio for the chunks rendered (its segments are back to back), as ffmpeg input.
        Cut to the video's length here: with --max-chunks the video is only part of the game, and
        -shortest alone has left all of the sound in (ffmpeg 6.1, copied audio: a 30 min video came
        out 100 min long)."""
        alst.write_text("".join(f"file '{(rec / s['objectKey']).resolve()}'\n" for s in devs["main"]["segments"]))
        run([accel.ffmpeg(), "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(alst), "-vn", "-c:a", "copy",
             str(out / "audio.m4a")], log)
        return ["-ss", f"{a.start:g}", "-t", f"{video_s:g}", "-i", str(out / "audio.m4a")]

    def join_panorama() -> int:
        """game-panorama.mp4 from the panorama pieces as they are, with the game's sound."""
        if not all(pano(k).exists() for k in range(len(chunks))):
            return 1
        plst = out / "pano.txt"
        plst.write_text("".join(f"file '{pano(k).resolve()}'\n" for k in range(len(chunks))))
        part = out / "game-panorama.part.mp4"
        rc = run([accel.ffmpeg(), "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(plst), *sound_input(),
                  "-map", "0:v", "-map", "1:a", "-c", "copy", "-shortest", str(part)], log)
        if rc == 0:
            part.replace(out / "game-panorama.mp4")
            meta = pano(0).with_suffix(".part.json")
            if meta.exists():  # what the frame covers: the same for every chunk (one mount, one calibration)
                m = json.loads(meta.read_text())
                (out / "game-panorama.json").write_text(json.dumps(
                    {k: m[k] for k in ("pxPerDeg", "width", "height", "yawDeg", "pitchDeg")}, indent=1) + "\n")
        return rc

    if a.panorama_only:
        rc = join_panorama()
        print(f"{'done' if rc == 0 else 'panorama FAILED'}: {out / 'game-panorama.mp4'} in "
              f"{(time.time() - t0) / 3600:.1f} h", flush=True)
        event(event="done" if rc == 0 else "failed", output=str(out / "game-panorama.mp4"),
              seconds=round(time.time() - t0, 1),
              **({} if rc == 0 else {"failures": [{"stage": s, "chunk": k} for s, k in failed]
                                     or [{"stage": "mux", "chunk": None}]}))
        sys.exit(0 if rc == 0 else 1)
    if not all(piece(k).exists() for k in range(len(chunks))):
        print(f"not all pieces made (failures: {failed}); fix and rerun to resume", flush=True)
        event(event="failed", failures=[{"stage": s, "chunk": k} for s, k in failed])
        sys.exit(1)
    event(event="mux")

    # The camera log for the whole game: the chunks' logs in order.
    logs = sorted((out / "logs").glob("camlog_*.txt"))
    if logs:
        (out / "camlog.txt").write_text("".join(l.read_text() for l in logs))
    # The pieces in order, with Main's audio (its segments are back to back).
    # Pieces at game.mp4's height go straight into it, read from the list:
    # joining them into video.mp4 first wrote the whole game once more
    # (10 GB for 30 minutes at 1440p). Pieces to be scaled up are joined
    # first, as before.
    direct = render_h == a.height
    lst = out / "pieces.txt"
    lst.write_text("".join(f"file '{piece(k).resolve()}'\n" for k in range(len(chunks))))
    t_join = time.time()
    if direct:
        (out / "video.mp4").unlink(missing_ok=True)  # an earlier run's: not this game's video any more
        joined = ["-f", "concat", "-safe", "0", "-i", str(lst)]
    else:
        run([accel.ffmpeg(), "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
             str(out / "video.mp4")], log)
        joined = ["-i", str(out / "video.mp4")]
    sound = sound_input()

    def mux(decode: list[str], video: list[str]) -> int:
        return run([accel.ffmpeg(), "-v", "error", "-y", *decode, *joined, *sound,
                    *video, "-shortest", str(out / "game.mp4")], log)

    if direct:
        rc = mux([], ["-map", "0:v", "-map", "1:a", "-c", "copy",
                      *([] if a.height == PIECE_H else ["-movflags", "+faststart"])])
    else:
        br = UPLOAD_BITRATE[a.height]
        size = f"{a.height * 16 // 9}:{a.height}"
        tail = ["-profile:v", "high", "-c:a", "copy", "-movflags", "+faststart"]
        rc = 1
        if accel.platform() == "nvidia" and os.environ.get("OSB_GPU_SCALE") != "0":
            # Decoded, scaled up and encoded on the GPU: scaling on the CPU
            # made this 14 minutes for 30 minutes of video on a cloud instance.
            rc = mux(["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"],
                     ["-map", "0:v", "-map", "1:a", "-vf", f"scale_cuda={size}:interp_algo=lanczos",
                      *accel.h264_args(br, br), *tail])
            if rc:
                print("the join on the GPU failed; scaling on the CPU instead", flush=True)
        if rc:
            rc = mux([], ["-map", "0:v", "-map", "1:a", "-vf", f"scale={size}:flags=lanczos",
                          *accel.h264_args(br, br), "-pix_fmt", "yuv420p", *tail])
    print(f"game.mp4 from the pieces: {time.time() - t_join:.0f} s"
          f" ({'joined as they are' if direct else f'scaled up from {render_h}p'})", flush=True)
    print(f"{'done' if rc == 0 else 'mux FAILED'}: {out / 'game.mp4'} ({a.height}p) in {(time.time() - t0) / 3600:.1f} h",
          flush=True)
    if rc == 0 and a.panorama and join_panorama():
        # The game is done all the same; --panorama-only makes the panorama again from its pieces.
        print("the panorama wasn't joined: run again with --panorama-only", flush=True)
    event(event="done" if rc == 0 else "failed", output=str(out / "game.mp4"), seconds=round(time.time() - t0, 1),
          **({} if rc == 0 else {"failures": [{"stage": "mux", "chunk": None}]}))
    sys.exit(0 if rc == 0 else 1)


if __name__ == "__main__":
    main()
