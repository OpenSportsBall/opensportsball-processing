# SPDX-FileCopyrightText: 2026 The OpenSportsBall Authors
# SPDX-License-Identifier: AGPL-3.0-only
"""engine.py's file contract, without footage:

    uv run --with pytest --with numpy --with opencv-python-headless --with jsonschema pytest processing/tests/test_engine.py
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "spikes"))
import engine  # noqa: E402

def teams_dir(tmp_path):
    """What teams.py leaves: the kit groups and its own sides, which nobody is asked about."""
    d = tmp_path / "teams" / "engine"
    d.mkdir(parents=True)
    (d / "sides.json").write_text(json.dumps({"A": [0], "B": [2], "keeperOrReferee": [], "kitComponents": [0, 2]}))
    people = [{"frame": f"m{i % 5}_main", "component": c, "onPitch": True, "box": [0, 0, 10, 60]}
              for i, c in enumerate([0, 1, 2, 3, 4, 5, 6, 7] * 3)]
    (d / "people.json").write_text(json.dumps(people))
    return d


@pytest.mark.parametrize("answers,ok", [
    ({"pitch": {"round": 1, "approve": True, "share": True}}, True),
    ({"pitch": {"round": 2, "points": {"left corner flag": {"yaw": -86.9, "pitch": 7.6},
                                       "right corner flag": {"fromFit": True},
                                       "left near post base": {"skipped": True}}}}, True),
    ({"pitch": {"round": 1}}, False),                                  # neither approve nor points
    ({"pitch": {"round": 1, "approve": True, "points": {}}}, False),   # both
    ({"kits": {"round": 1}}, False),                                   # no longer a question
])
def test_answers_schema(answers, ok):
    if ok:
        engine.validate(answers, "engine-answers.schema.json", "answers")
    else:
        with pytest.raises(engine.Failed):
            engine.validate(answers, "engine-answers.schema.json", "answers")


def test_job_schema(tmp_path):
    engine.validate({"schemaVersion": 1, "recording": "footage/rec7", "output": {"height": 1080},
                     "options": {"maxChunks": 1}}, "engine-job.schema.json", "job")
    with pytest.raises(engine.Failed):
        engine.validate({"schemaVersion": 1}, "engine-job.schema.json", "job")


def test_events_match_the_schema(capsys):
    engine.emit("progress", stage="game", fraction=0.25, chunks=10, ballDone=3, followDone=2, elapsedS=100, etaS=None)
    engine.emit("error", code="footage_missing", message="x")
    for line in capsys.readouterr().out.splitlines():
        engine.validate(json.loads(line), "engine-event.schema.json", "event")


# ------------------------------------------------------------ label, share


def make_job(tmp_path):
    rec = tmp_path / "rec"
    (rec / "engine").mkdir(parents=True)
    (rec / "manifest.json").write_text(json.dumps({"schemaVersion": 1, "gameId": "g1", "sessionId": "s1",
                                                   "createdAt": "2026-11-05T06:07:37Z", "devices": []}))
    (tmp_path / "job.json").write_text(json.dumps({"schemaVersion": 1, "recording": "rec"}))
    return engine.Job(tmp_path / "job.json")


def make_set(job, name, kind, ids):
    sd = job.dir / "labels" / name
    sd.mkdir(parents=True)
    items = [{"id": i, "image": f"images/{i}.jpg", "videoT": 10.0 * n,
              "pick": "detected" if kind == "ball" else "random"} for n, i in enumerate(ids)]
    for it in items:
        (sd / it["image"]).parent.mkdir(exist_ok=True)
        (sd / it["image"]).write_bytes(b"jpg")
    engine.write_set(sd, {"schemaVersion": 1, "set": name, "kind": kind, "labelled": 0, "items": items})
    return sd


def test_ball_labels_in_the_label_page_format(tmp_path):
    job = make_job(tmp_path)
    sd = make_set(job, "ball-1", "ball", ["a", "b", "c"])
    engine.apply_labels(job, {"set": "ball-1", "ball": {"a": {"status": "ball", "x": 10, "y": 20},
                                                        "b": {"status": "none"}}})
    engine.apply_labels(job, {"set": "ball-1", "ball": {"b": {"status": "unsure"}}})  # a later answer replaces
    labels = json.loads((sd / "labels.json").read_text())
    assert labels["a"]["balls"] == [{"x": 10, "y": 20, "inPlay": True}]
    assert labels["b"]["status"] == "unsure" and labels["b"]["balls"] == []
    assert json.loads((sd / "set.json").read_text())["labelled"] == 2


def test_moment_boxes_in_the_playeval_format(tmp_path):
    job = make_job(tmp_path)
    sd = make_set(job, "moments-1", "moments", ["m1", "m2"])
    engine.apply_labels(job, {"set": "moments-1", "moments": {
        "m1": {"yaw0": 12.0, "yaw1": 4.0, "pitch0": 6.0, "pitch1": 2.0}, "m2": {"skipped": True}}})
    boxes = json.loads((sd / "boxes.json").read_text())
    assert list(boxes) == ["m1"]  # skipped moments aren't boxes
    assert (boxes["m1"]["yaw0"], boxes["m1"]["yaw1"], boxes["m1"]["pitch0"], boxes["m1"]["pitch1"]) == (4, 12, 2, 6)


def test_label_answers_must_match_the_set(tmp_path):
    job = make_job(tmp_path)
    make_set(job, "ball-1", "ball", ["a"])
    for bad in ({"set": "ball-1", "ball": {"zz": {"status": "none"}}},          # not in the set
                {"set": "ball-1", "moments": {"a": {"skipped": True}}},         # wrong kind
                {"set": "ball-9", "ball": {"a": {"status": "none"}}}):          # no such set
        with pytest.raises(engine.Failed):
            engine.apply_labels(job, bad)


@pytest.mark.parametrize("answers,ok", [
    ({"set": "ball-1", "ball": {"a": {"status": "ball", "x": 1, "y": 2}}}, True),
    ({"set": "ball-1", "ball": {"a": {"status": "ball"}}}, False),            # a ball needs a position
    ({"set": "moments-1", "moments": {"m": {"yaw0": 1, "yaw1": 2, "pitch0": 1, "pitch1": 2}}}, True),
    ({"set": "ball-1"}, False),                                               # nothing answered
])
def test_label_answers_schema(answers, ok):
    if ok:
        engine.validate(answers, "engine-label-answers.schema.json", "answers")
    else:
        with pytest.raises(engine.Failed):
            engine.validate(answers, "engine-label-answers.schema.json", "answers")


def test_an_unfinished_set_carries_on(tmp_path):
    job = make_job(tmp_path)
    make_set(job, "ball-1", "ball", ["a"])
    (job.dir / "labels" / "ball-2").mkdir()  # stopped before set.json
    assert engine.label_dir(job, "ball")[0] == "ball-2"
    assert engine.label_dir(job, "moments")[0] == "moments-1"


def test_share_follows_the_users_switches(tmp_path, capsys):
    job = make_job(tmp_path)
    (job.rec / "pitch").mkdir()
    (job.rec / "pitch" / "pitch.json").write_text(json.dumps({"lengthM": 100.0, "widthM": 60.0, "heightM": 6.0}))
    (job.rec / "pitch" / "background.png").write_bytes(b"png")
    st = job.state()
    st["pitch"].update(status="approved", approvedRound=1)
    st["applied"] = [{"question": "pitch", "answer": {"round": 1, "approve": True}, "at": "x"}]
    job.save_state(st)
    sd = make_set(job, "ball-1", "ball", ["a", "b"])
    engine.apply_labels(job, {"set": "ball-1", "ball": {"a": {"status": "none"}}})
    capsys.readouterr()
    engine.share(job, ["pitch", "ball", "moments"])
    events = [json.loads(l) for l in capsys.readouterr().out.splitlines()]
    for e in events:
        engine.validate(e, "engine-event.schema.json", "event")
    assert "kits" not in {e["name"] for e in events}     # the kit groups are no longer checked, or shared
    pitch = json.loads((job.dir / "share" / "pitch.json").read_text())
    assert pitch["summary"]["approvedFirstGuess"] is True
    assert {f["path"] for f in pitch["files"]} == {"pitch/background.png", "pitch/pitch.json"}
    ball = json.loads((job.dir / "share" / "ball-1.json").read_text())
    assert [f["path"] for f in ball["files"] if f["path"].endswith(".jpg")] == ["engine/labels/ball-1/images/a.jpg"]
    assert ball["recording"]["gameId"] == "g1"


def test_ball_sets_hold_out_the_last_quarter_of_each_chunk(tmp_path, monkeypatch):
    job = make_job(tmp_path)
    segs = [{"index": i, "durationMs": 300000} for i in range(4)]
    (job.rec / "manifest.json").write_text(json.dumps({"schemaVersion": 1, "gameId": "g1", "sessionId": "s1",
                                                       "createdAt": "x", "devices": [{"role": "main", "segments": segs}]}))
    (job.rec / "fullgame").mkdir()
    (job.rec / "fullgame" / "game.mp4").write_bytes(b"")
    (job.rec / "detect").mkdir()
    for t in (0, 600):
        (job.rec / "detect" / f"ball_0_{t}_600.win.json").write_text("{}")

    def fake_labelset(job_, name, args, **kw):  # labelset.py ball: frames at these game times
        sd = Path(args[args.index("--out") + 1])
        p = sd / "items.json"
        items = json.loads(p.read_text()) if p.exists() else []
        for g in ((100, 500) if "_0_0_" in args[3] else (700, 1100)):
            items.append({"id": f"b{g}", "image": f"images/b{g}.jpg", "segment": g // 300, "t": g % 300,
                          "width": 3840, "height": 2160, "candidates": []})
        p.write_text(json.dumps(items))
    monkeypatch.setattr(engine, "step", fake_labelset)
    monkeypatch.setattr(engine, "game_seconds", lambda job_: 1200.0)
    engine.label(job, "ball", 4, [], 0)
    sd = job.dir / "labels" / "ball-1"
    assert json.loads((sd / "heldout.json").read_text())["gameS"] == [[450, 600], [1050, 1200]]
    held = {it["id"]: it["heldOut"] for it in json.loads((sd / "set.json").read_text())["items"]}
    assert held == {"b100": False, "b500": True, "b700": False, "b1100": True}


def test_goals_are_found_again_after_a_tap_refit(tmp_path, monkeypatch, capsys):
    """Goals from before a refit are in the old pitch's metres (rec7 in the app: 13 m past the
    tapped pitch's goal lines): the refit drops them and the goals step runs again."""
    job = make_job(tmp_path)
    pd = job.rec / "pitch"
    pd.mkdir()
    (pd / "review.json").write_text(json.dumps({"points": {"left corner flag": {"yaw": 1, "pitch": 2}}}))
    (pd / "goals.json").write_text(json.dumps({"goals": [{"side": -1, "x": -64.0}]}))
    calls = []

    def fake_step(job_, name, args, *, done=None, uv_with=(), watch=None):
        calls.append((name, args[1:], done is not None and done.exists()))
        if name.startswith("goals"):
            (pd / "goals.json").write_text(json.dumps({"goals": []}))
    monkeypatch.setattr(engine, "step", fake_step)
    monkeypatch.delenv("OSB_JOINT_AUTO", raising=False)
    st = job.state()
    engine.apply_answers(job, st, {"pitch": {"round": 1, "points": {"left corner flag": {"yaw": 1.5, "pitch": 2.5}}}}, 0)
    assert [(n, a[-1], had) for n, a, had in calls] == [("pitch-refit-1", "taps", False), ("cameras-joint-1", "0", False),
                                                         ("goals-1", "goals", False)]
    assert calls[1][1] == [str(job.rec), "auto", "--taps", "--seg", "0"]  # both lenses, with the marked points
    assert json.loads((pd / "goals.json").read_text()) == {"goals": []} and st["pitch"]["round"] == 2


def test_a_point_left_at_the_pictures_edge_wasnt_seen(tmp_path, monkeypatch):
    """A corner the fit puts off the panorama is offered just inside its edge: left there ("fromFit"),
    it is not a tap of where the fit has it."""
    job = make_job(tmp_path)
    pd = job.rec / "pitch"
    pd.mkdir()
    (pd / "review.json").write_text(json.dumps({
        "points": {"left corner flag": {"yaw": 1, "pitch": 2}, "far left corner flag": {"yaw": -40, "pitch": -1}},
        "pointsOffPanorama": ["far left corner flag"]}))
    monkeypatch.setattr(engine, "step", lambda *a, **k: None)
    monkeypatch.delenv("OSB_JOINT_AUTO", raising=False)
    engine.apply_answers(job, job.state(), {"pitch": {"round": 1, "points": {
        "left corner flag": {"fromFit": True}, "far left corner flag": {"fromFit": True}}}}, 0)
    taps = json.loads((pd / "taps.json").read_text())
    assert taps["left corner flag"]["fromFit"] and taps["left corner flag"]["yaw"] == 1
    assert taps["far left corner flag"].get("skipped") and "yaw" not in taps["far left corner flag"]


def test_the_games_format_goes_with_the_points_and_cant_be_changed_by_approving(tmp_path, monkeypatch):
    """The format says which goals size the pitch: a new one is saved for the refit (pitch/format.json),
    and approving the pitch drawn for another format is refused."""
    job = make_job(tmp_path)
    pd = job.rec / "pitch"
    pd.mkdir()
    (pd / "review.json").write_text(json.dumps({"points": {"left corner flag": {"yaw": 1, "pitch": 2}}}))
    monkeypatch.setattr(engine, "step", lambda *a, **k: None)
    monkeypatch.delenv("OSB_JOINT_AUTO", raising=False)
    st = job.state()
    engine.apply_answers(job, st, {"pitch": {"round": 1, "approve": True, "format": "9v9"}}, 0)
    assert st["pitch"]["status"] == "pending" and "11v11" in st["pitch"]["problem"] and not (pd / "format.json").exists()
    engine.apply_answers(job, st, {"pitch": {"round": 1, "approve": True, "format": "9v9"}}, 0)
    assert st["pitch"]["status"] == "pending"  # asking twice doesn't make the drawn pitch a 9v9 one
    engine.apply_answers(job, st, {"pitch": {"round": 1, "format": "9v9",
                                             "points": {"left corner flag": {"fromFit": True}}}}, 0)
    assert json.loads((pd / "format.json").read_text()) == {"format": "9v9", "chosenBy": "user"}
    assert st["pitch"]["round"] == 2
    engine.apply_answers(job, st, {"pitch": {"round": 2, "approve": True, "format": "9v9"}}, 0)
    assert st["pitch"]["status"] == "approved"


# ------------------------------------------------- no stitch: cameras question


def test_no_stitch_asks_left_right_then_needs_taps(tmp_path, monkeypatch, capsys):
    """rec5's path through prepare with stand-in steps: the stitch fails, only the cameras
    question is asked; the answer builds rough cameras; approving the pitch is refused until
    tapped points have fitted the cameras (jointfit taps, search, install)."""
    job = make_job(tmp_path)
    segs = [{"index": i, "durationMs": 300000, "objectKey": f"m/{i}.mp4"} for i in range(4)]
    (job.rec / "manifest.json").write_text(json.dumps({"schemaVersion": 1, "gameId": "g1", "sessionId": "s1",
        "createdAt": "x", "devices": [{"role": "main", "segments": segs},
                                      {"role": "secondary", "segments": [dict(s, objectKey=f"s/{i}.mp4") for i, s in enumerate(segs)]}]}))
    for d in ("m", "s"):
        (job.rec / d).mkdir()
        for i in range(4):
            (job.rec / d / f"{i}.mp4").write_bytes(b"")
    calls = []

    def fake_step(job_, name, args, *, done=None, uv_with=(), watch=None):
        calls.append(name)
        if name == "kits":
            # not people.json: a folder from an engine that asked about the kit groups has that and no sides
            assert done.name == "sides.json"
        if done is not None and done.exists():
            return
        r = job_.rec
        if name == "sync":
            (r / "phase0").mkdir(exist_ok=True); (r / "phase0" / "report.json").write_text("{}")
        elif name == "pitch" and not (r / "phase0" / "cameras.json").exists():
            raise engine.Failed("calibration_failed", "the two phones' views couldn't be matched")
        elif name == "camera-choices":
            (job_.dir / "cameras").mkdir(parents=True, exist_ok=True)
            for ph in ("main", "secondary"):
                (job_.dir / "cameras" / f"{ph}_left.jpg").write_bytes(b"jpg")
        elif name == "rough-cameras":
            assert args[-2:] == ["--left", "secondary"]
            (r / "phase0" / "cameras.json").write_text(json.dumps({"rough": {"left": "secondary"}}))
        elif name in ("pitch", "cameras-install-1"):
            (r / "pitch").mkdir(exist_ok=True)
            (r / "pitch" / "pitch.json").write_text(json.dumps({"fittedWith": "lines" if name == "pitch" else "joint+taps"}))
            (r / "pitch" / "review.json").unlink(missing_ok=True)
        elif name.startswith("goals"):
            (r / "pitch" / "goals.json").write_text("{}")
        elif name == "kit-sample":
            (r / "labels_engine").mkdir(); (r / "labels_engine" / "items.json").write_text("[]")
        elif name == "kits":
            teams_dir(tmp_path / "rec")
        elif name == "pitch-review":
            (r / "pitch" / "review.json").write_text(json.dumps({"pitch": json.loads((r / "pitch" / "pitch.json").read_text()),
                                                                "lines": [], "goals": [], "points": {"left corner flag": {"yaw": 1, "pitch": 2}}}))
    monkeypatch.setattr(engine, "step", fake_step)
    monkeypatch.setattr(engine, "write_questions", lambda job_, st: engine.save_questions(job_, {
        "schemaVersion": 1, "recording": "r", "pending": engine.pending_questions(st),
        **({"cameras": engine.cameras_question(job_, st)} if st.get("cameras") else {}),
        **({} if engine.pending_questions(st) == ["cameras"] else {"pitch": {"round": st["pitch"]["round"],
            "status": st["pitch"]["status"], "background": "b", "overlay": "o", "fit": {}, "lines": [], "points": {},
            **({"approveAllowed": False} if st["pitch"].get("approveAllowed") is False else {}),
            **({"problem": st["pitch"]["problem"]} if st["pitch"].get("problem") else {})}})}))

    def questions():
        return json.loads((job.dir / "questions.json").read_text())

    assert engine.prepare(job, None) == 0
    q = questions()
    assert q["pending"] == ["cameras"] and "pitch" not in q
    assert q["cameras"]["panoramas"] == {"mainLeft": "engine/cameras/main_left.jpg",
                                         "secondaryLeft": "engine/cameras/secondary_left.jpg"}
    assert engine.prepare(job, None) == 0 and "pitch" not in calls[calls.index("camera-choices") + 1:]  # asked again, no retry

    engine.prepare(job, {"cameras": {"round": 1, "leftPhone": "secondary"}})
    q = questions()
    assert q["pending"] == ["pitch"] and q["pitch"]["approveAllowed"] is False
    assert q["cameras"]["status"] == "answered" and q["cameras"]["leftPhone"] == "secondary"

    engine.prepare(job, {"pitch": {"round": 1, "approve": True}})
    q = questions()
    assert q["pitch"]["status"] == "pending" and q["pitch"]["round"] == 1 and "problem" in q["pitch"]

    calls.clear()
    engine.prepare(job, {"pitch": {"round": 1, "points": {"left corner flag": {"yaw": 1.5, "pitch": 2.5}}}})
    assert [c for c in calls if c.split("-")[0] in ("pitch", "cameras", "goals")] == \
        ["pitch", "goals", "pitch-taps-1", "cameras-search-1", "cameras-install-1", "goals-1", "pitch-review"]
    q = questions()
    assert q["pitch"]["round"] == 2 and "approveAllowed" not in q["pitch"] and "problem" not in q["pitch"]

    engine.prepare(job, {"pitch": {"round": 2, "approve": True}})
    assert questions()["pending"] == [] and "kits" not in questions()  # the sides are teams.py's own: nothing to ask
    assert not {"kit-sample", "kits"} & set(calls)  # run's, not prepare's: the pitch question doesn't wait for them
    for line in capsys.readouterr().out.splitlines():
        engine.validate(json.loads(line), "engine-event.schema.json", "event")


@pytest.mark.parametrize("answers,ok", [
    ({"cameras": {"round": 1, "leftPhone": "main"}}, True),
    ({"cameras": {"round": 1, "leftPhone": "left"}}, False),
    ({"cameras": {"round": 1}}, False),
])
def test_cameras_answer_schema(answers, ok):
    if ok:
        engine.validate(answers, "engine-answers.schema.json", "answers")
    else:
        with pytest.raises(engine.Failed):
            engine.validate(answers, "engine-answers.schema.json", "answers")


# ------------------------------------------------- footage hashes, disk, cleanup


def footage_job(tmp_path, segs=3, seg_ms=600000):
    import hashlib

    job = make_job(tmp_path)
    devs = []
    for role in ("main", "secondary"):
        ss = []
        for i in range(segs):
            key = f"{role}/{i}.mp4"
            data = f"{role} {i}".encode()
            (job.rec / role).mkdir(exist_ok=True)
            (job.rec / key).write_bytes(data)
            ss.append({"index": i, "objectKey": key, "bytes": len(data), "durationMs": seg_ms,
                       "sha256": hashlib.sha256(data).hexdigest()})
        devs.append({"role": role, "segments": ss})
    (job.rec / "manifest.json").write_text(json.dumps({"schemaVersion": 1, "gameId": "g1", "sessionId": "s1",
                                                       "createdAt": "x", "devices": devs}))
    return job


def test_footage_is_hashed_once_and_a_bad_file_refused(tmp_path, monkeypatch, capsys):
    job = footage_job(tmp_path)
    hashed = []
    real = engine.sha256_file
    monkeypatch.setattr(engine, "sha256_file", lambda p: hashed.append(p.name) or real(p))
    engine.check_footage(job)
    assert len(hashed) == 6
    engine.check_footage(job)
    assert len(hashed) == 6  # remembered by size and modification time
    (job.rec / "secondary" / "1.mp4").write_bytes(b"secondaRy 1")  # same size, other bytes: a broken download
    with pytest.raises(engine.Failed) as e:
        engine.check_footage(job)
    assert e.value.code == "footage_corrupt" and e.value.exit_code == engine.EXIT_BAD_INPUT
    assert len(hashed) == 7  # only the changed file was hashed again
    for line in capsys.readouterr().out.splitlines():
        engine.validate(json.loads(line), "engine-event.schema.json", "event")


def test_render_height(monkeypatch):
    accel = engine.accel
    monkeypatch.delenv("OSB_RENDER_HEIGHT", raising=False)
    monkeypatch.setattr(accel, "platform", lambda: "nvidia")
    assert accel.render_height(1440) == 1440 and accel.render_height(1080) == 1080  # NVIDIA: at the game's height
    monkeypatch.setattr(accel, "platform", lambda: "mac")
    assert accel.render_height(1440) == 1080 and accel.render_height(1080) == 1080  # elsewhere: 1080p, scaled at the end
    monkeypatch.setenv("OSB_RENDER_HEIGHT", "1440")
    assert accel.render_height(1440) == 1440 and accel.render_height(1080) == 1080  # never above the game's height
    monkeypatch.setattr(accel, "platform", lambda: "nvidia")
    monkeypatch.setenv("OSB_RENDER_HEIGHT", "1080")
    assert accel.render_height(1440) == 1080                                        # the way back
    monkeypatch.setenv("OSB_RENDER_HEIGHT", "720")
    assert accel.render_height(1440) == 1440                                        # not a height it renders: ignored


def test_disk_estimate_with_pieces_at_the_games_height(tmp_path, monkeypatch):
    job = footage_job(tmp_path, segs=10)
    monkeypatch.setattr(engine, "game_seconds", lambda j: 6000.0)
    monkeypatch.delenv("OSB_RENDER_HEIGHT", raising=False)
    monkeypatch.setattr(engine.accel, "platform", lambda: "nvidia")
    assert engine.disk_needed(job) == pytest.approx(2 * 5999 * engine.GAME_BPS[1440], rel=1e-3)  # pieces 25 + game.mp4 25 GB
    monkeypatch.setenv("OSB_RENDER_HEIGHT", "1080")
    assert 46e9 < engine.disk_needed(job) < 52e9


def test_disk_estimate_and_check(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("OSB_RENDER_HEIGHT", raising=False)
    monkeypatch.setattr(engine.accel, "platform", lambda: "mac")
    job = footage_job(tmp_path, segs=10)        # 6000 s, the 1440p default
    monkeypatch.setattr(engine, "game_seconds", lambda j: 6000.0)
    need = engine.disk_needed(job)
    assert 46e9 < need < 52e9                    # pieces 12 + video.mp4 12 + game.mp4 25 GB (rec7 used 11 + 12 + 23)
    pieces = job.rec / "fullgame" / "pieces"
    pieces.mkdir(parents=True)
    for k in range(5):
        (pieces / f"piece_{k:02d}.mp4").write_bytes(b"")
    assert engine.disk_needed(job) == pytest.approx(need - 5 * 600 * engine.PIECE_BPS, rel=1e-3)
    import collections
    monkeypatch.setattr("shutil.disk_usage", lambda p: collections.namedtuple("U", "total used free")(0, 0, 10e9))
    with pytest.raises(engine.Failed) as e:
        engine.check_disk(job)
    assert e.value.code == "not_enough_disk"
    # status says the same figure the refusal does, so whatever shows it agrees with run
    capsys.readouterr()
    engine.status(job)
    line = json.loads(capsys.readouterr().out)
    engine.validate(line, "engine-event.schema.json", "event")
    assert line["diskNeededBytes"] == int(engine.disk_needed(job) + engine.DISK_MARGIN)
    assert f"{line['diskNeededBytes'] / 1e9:.0f} GB" in e.value.message


@pytest.mark.parametrize("length,keep,ok", [(5999.0, False, True), (5999.0, True, True), (3000.0, False, False)])
def test_cleanup_after_a_checked_game(tmp_path, monkeypatch, capsys, length, keep, ok):
    job = footage_job(tmp_path, segs=10)
    job.keep_intermediates = keep
    monkeypatch.setattr(engine, "game_seconds", lambda j: 6000.0)
    monkeypatch.setattr(engine, "video_seconds", lambda p: length)
    out = job.rec / "fullgame"
    (out / "pieces").mkdir(parents=True)
    for k in range(10):
        (out / "pieces" / f"piece_{k:02d}.mp4").write_bytes(b"x" * 10)
    for n in ("video.mp4", "audio.m4a", "game.mp4"):
        (out / n).write_bytes(b"x" * 100)
    if not ok:
        with pytest.raises(engine.Failed) as e:
            engine.finish_output(job, out / "game.mp4", 1.0)
        assert e.value.code == "output_check_failed" and (out / "video.mp4").exists() and not (out / "done.json").exists()
        return
    engine.finish_output(job, out / "game.mp4", 1.0)
    assert (out / "done.json").exists() and (out / "game.mp4").exists()
    assert (out / "video.mp4").exists() == keep and (out / "pieces").exists() == keep
    ev = [json.loads(l) for l in capsys.readouterr().out.splitlines()]
    assert ev[-1]["step"] == "cleanup" and ev[-1]["freedBytes"] == (0 if keep else 300)


def test_the_youtube_copy_is_counted_in_the_disk_check(tmp_path, monkeypatch):
    job = footage_job(tmp_path, segs=10)
    monkeypatch.setattr(engine, "game_seconds", lambda j: 6000.0)
    job.height = 1080
    need = engine.disk_needed(job)               # pieces 12 + game.mp4 12 GB (1080p pieces go straight into it)
    job.youtube_copy = True
    copy = 5999 * engine.GAME_BPS[1440]          # ~25 GB (the last chunk stops 1 s short)
    assert engine.disk_needed(job) == pytest.approx(need + copy)
    out = job.rec / "fullgame"
    out.mkdir()
    (out / "game.mp4").write_bytes(b"x")
    (out / "done.json").write_text("{}")         # the game is done: only the copy is still to be written
    assert engine.disk_needed(job) == pytest.approx(copy)
    (out / "game-youtube.mp4").write_bytes(b"x")
    (out / "done.json").write_text(json.dumps({"youtube": "game-youtube.mp4"}))
    assert engine.disk_needed(job) == 0


def test_a_1440p_game_needs_no_youtube_copy(tmp_path):
    job = make_job(tmp_path)
    for height, wanted in ((1080, True), (1440, False)):
        (tmp_path / "job.json").write_text(json.dumps({"schemaVersion": 1, "recording": "rec",
                                                       "output": {"height": height, "youtubeCopy": True}}))
        assert engine.Job(tmp_path / "job.json").youtube_copy == wanted
    assert not job.youtube_copy and engine.youtube_copy(job, job.rec / "fullgame" / "game.mp4") == {}


@pytest.mark.skipif(__import__("shutil").which(engine.accel.ffmpeg()) is None, reason="needs ffmpeg")
def test_the_youtube_copy_of_a_finished_game(tmp_path, monkeypatch, capsys):
    """With ffmpeg itself: game.mp4 stays, game-youtube.mp4 is 1440p with the audio, and a rerun
    of a finished game makes only the copy, once."""
    import subprocess

    job = make_job(tmp_path)
    job.height, job.youtube_copy = 1080, True
    monkeypatch.setattr(engine, "game_seconds", lambda j: 2.0)
    out = job.rec / "fullgame"
    out.mkdir()
    game = out / "game.mp4"
    subprocess.run([engine.accel.ffmpeg(), "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=30",
                    "-f", "lavfi", "-i", "sine=frequency=440", "-t", "2", "-c:v", "libx264", "-preset", "ultrafast",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", str(game)], check=True)
    before = game.read_bytes()
    (out / "done.json").write_text(json.dumps({"output": "game.mp4", "seconds": 5}))
    assert engine.youtube_made(job) is None and "YouTube copy" in engine.next_step(job, None)
    got = engine.youtube_copy(job, game)
    copy = out / "game-youtube.mp4"
    assert got == {"youtubeOutput": str(copy)} and engine.youtube_made(job) == copy
    probe = subprocess.run([engine.accel.ffprobe(), "-v", "error", "-show_entries", "stream=codec_type,width,height",
                            "-of", "json", str(copy)], capture_output=True, text=True, check=True)
    streams = {s["codec_type"]: s for s in json.loads(probe.stdout)["streams"]}
    assert (streams["video"]["width"], streams["video"]["height"]) == (2560, 1440) and "audio" in streams
    assert game.read_bytes() == before and not (out / "game-youtube.part.mp4").exists()
    d = json.loads((out / "done.json").read_text())
    assert d["youtube"] == "game-youtube.mp4" and d["youtubeBytes"] == copy.stat().st_size and d["seconds"] == 5
    assert engine.next_step(job, None).startswith("done")
    capsys.readouterr()
    st = job.state()
    st["pitch"]["status"] = "approved"
    job.save_state(st)
    (job.dir / "questions.json").write_text("{}")
    monkeypatch.setattr(engine, "check_footage", lambda j, whole=False: {})
    monkeypatch.setattr(engine, "step", lambda *a, **k: (_ for _ in ()).throw(AssertionError("rendered again")))
    assert engine.run(job, None) == engine.EXIT_OK
    ev = [json.loads(l) for l in capsys.readouterr().out.splitlines()]
    for e in ev:
        engine.validate(e, "engine-event.schema.json", "event")
    assert ev[-1]["event"] == "done" and ev[-1]["youtubeOutput"] == str(copy)
    assert {"step": "youtube", "status": "skipped"}.items() <= ev[-2].items()


def test_a_youtube_copy_that_fails_keeps_the_game(tmp_path, monkeypatch, capsys):
    job = make_job(tmp_path)
    job.height, job.youtube_copy = 1080, True
    monkeypatch.setattr(engine, "game_seconds", lambda j: 2.0)
    out = job.rec / "fullgame"
    out.mkdir()
    (out / "game.mp4").write_bytes(b"not a video")
    (out / "done.json").write_text(json.dumps({"output": "game.mp4"}))
    with pytest.raises(engine.Failed) as e:
        engine.youtube_copy(job, out / "game.mp4")
    assert e.value.code == "youtube_copy_failed" and (out / "game.mp4").exists()
    assert not (out / "game-youtube.mp4").exists() and "youtube" not in json.loads((out / "done.json").read_text())


def test_a_game_that_is_1440p_already_is_its_own_youtube_copy(tmp_path, monkeypatch):
    job = make_job(tmp_path)
    job.height, job.youtube_copy = 1080, True    # asked for after game.mp4 was made at 1440p
    out = job.rec / "fullgame"
    out.mkdir()
    (out / "game.mp4").write_bytes(b"x")
    (out / "done.json").write_text(json.dumps({"output": "game.mp4"}))
    monkeypatch.setattr(engine, "video_height", lambda p: 1440)
    assert engine.youtube_copy(job, out / "game.mp4") == {"youtubeOutput": str(out / "game.mp4")}
    assert engine.youtube_made(job) == out / "game.mp4" and not (out / "game-youtube.mp4").exists()


def test_the_panorama_is_counted_in_the_disk_check(tmp_path, monkeypatch):
    job = footage_job(tmp_path, segs=10)
    monkeypatch.setattr(engine, "game_seconds", lambda j: 6000.0)
    job.height = 1080
    need = engine.disk_needed(job)
    job.panorama = True
    assert engine.disk_needed(job) == pytest.approx(need + 2 * 5999 * engine.PANO_BPS)  # its pieces, and their join
    out = job.rec / "fullgame"
    (out / "pieces").mkdir(parents=True)
    (out / "pieces" / "pano_00.mp4").write_bytes(b"x")  # the first 10 minutes' piece is made
    assert engine.disk_needed(job) == pytest.approx(need + (2 * 5999 - 600) * engine.PANO_BPS)
    (out / "game.mp4").write_bytes(b"x")
    (out / "done.json").write_text("{}")         # the game is done: only the panorama is still to be written
    assert engine.disk_needed(job) == pytest.approx((2 * 5999 - 600) * engine.PANO_BPS)
    (out / "game-panorama.mp4").write_bytes(b"x")
    (out / "done.json").write_text(json.dumps({"panorama": "game-panorama.mp4"}))
    assert engine.disk_needed(job) == 0


def test_a_job_asks_for_the_panorama(tmp_path):
    job = make_job(tmp_path)
    assert not job.panorama and engine.panorama_copy(job, job.rec / "fullgame" / "game.mp4") == {}
    (tmp_path / "job.json").write_text(json.dumps({"schemaVersion": 1, "recording": "rec", "output": {"panorama": True}}))
    assert engine.Job(tmp_path / "job.json").panorama


def tiny_video(path, seconds=2):
    import subprocess

    subprocess.run([engine.accel.ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30",
                    "-f", "lavfi", "-i", "sine=frequency=440", "-t", str(seconds), "-c:v", "libx264", "-preset",
                    "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)], check=True)


@pytest.mark.skipif(__import__("shutil").which(engine.accel.ffmpeg()) is None, reason="needs ffmpeg")
def test_the_panorama_of_a_finished_game(tmp_path, monkeypatch, capsys):
    """Asked for after the game is done: fullgame.py --panorama-only makes it (stood in for here),
    it is checked against the game's length, its pieces go, and a rerun makes nothing again."""
    job = make_job(tmp_path)
    job.height, job.panorama = 1080, True
    monkeypatch.setattr(engine, "game_seconds", lambda j: 3.0)  # one chunk, which stops 1 s short
    monkeypatch.setattr(engine, "check_disk", lambda j: None)
    out = job.rec / "fullgame"
    (out / "pieces").mkdir(parents=True)
    game, pano = out / "game.mp4", out / "game-panorama.mp4"
    tiny_video(game)
    (out / "done.json").write_text(json.dumps({"output": "game.mp4", "seconds": 5}))
    assert engine.panorama_made(job) is None and "panorama" in engine.next_step(job, None)
    ran = []

    def fullgame(j, name, args, *, watch=None, **kw):
        ran.append(args)
        (out / "pieces" / "pano_00.mp4").write_bytes(b"a piece")
        (out / "pieces" / "pano_00.part.json").write_text("{}")
        (j.dir / "events.jsonl").write_text(
            json.dumps({"event": "plan", "chunks": 1, "done": [], "panoDone": []}) + "\n"
            + json.dumps({"event": "chunk", "stage": "pano", "chunk": 0, "ok": True, "seconds": 1}) + "\n")
        watch(None)
        tiny_video(pano)

    monkeypatch.setattr(engine, "step", fullgame)
    job.dir.mkdir(parents=True, exist_ok=True)
    assert engine.panorama_copy(job, game) == {"panoramaOutput": str(pano)}
    assert ran[0][0] == "fullgame.py" and "--panorama-only" in ran[0]
    assert engine.panorama_made(job) == pano and not (out / "pieces").exists()
    d = json.loads((out / "done.json").read_text())
    assert d["panorama"] == "game-panorama.mp4" and d["panoramaBytes"] == pano.stat().st_size and d["seconds"] == 5
    ev = [json.loads(l) for l in capsys.readouterr().out.splitlines()]
    for e in ev:
        engine.validate(e, "engine-event.schema.json", "event")
    assert [e["fraction"] for e in ev if e["event"] == "progress" and e["stage"] == "panorama"] == [0.0, 1.0]
    assert engine.next_step(job, None).startswith("done")
    # A rerun of the finished game: nothing is rendered, and done names the panorama.
    st = job.state()
    st["pitch"]["status"] = "approved"
    job.save_state(st)
    (job.dir / "questions.json").write_text("{}")
    monkeypatch.setattr(engine, "check_footage", lambda j, whole=False: {})
    monkeypatch.setattr(engine, "step", lambda *a, **k: (_ for _ in ()).throw(AssertionError("rendered again")))
    assert engine.run(job, None) == engine.EXIT_OK
    ev = [json.loads(l) for l in capsys.readouterr().out.splitlines()]
    assert ev[-1]["event"] == "done" and ev[-1]["panoramaOutput"] == str(pano)
    assert {"step": "panorama", "status": "skipped"}.items() <= ev[-2].items()


@pytest.mark.skipif(__import__("shutil").which(engine.accel.ffmpeg()) is None, reason="needs ffmpeg")
def test_a_panorama_the_run_already_joined_is_only_checked(tmp_path, monkeypatch, capsys):
    """fullgame.py --panorama wrote it beside the game (or the game video was made again and the
    panorama kept): nothing is rendered, and a panorama of the wrong length is not taken."""
    job = make_job(tmp_path)
    job.height, job.panorama = 1080, True
    monkeypatch.setattr(engine, "game_seconds", lambda j: 3.0)
    monkeypatch.setattr(engine, "check_disk", lambda j: None)
    out = job.rec / "fullgame"
    (out / "pieces").mkdir(parents=True)
    (out / "pieces" / "pano_00.mp4").write_bytes(b"a piece")
    tiny_video(out / "game.mp4")
    tiny_video(out / "game-panorama.mp4")
    (out / "done.json").write_text(json.dumps({"output": "game.mp4"}))
    monkeypatch.setattr(engine, "step", lambda *a, **k: (_ for _ in ()).throw(AssertionError("rendered again")))
    assert engine.panorama_whole(job)
    assert engine.panorama_copy(job, out / "game.mp4") == {"panoramaOutput": str(out / "game-panorama.mp4")}
    assert not (out / "pieces").exists()
    # Too short for the game: not this game's panorama.
    tiny_video(out / "game-panorama.mp4", seconds=1)
    assert not engine.panorama_whole(job)


def test_a_panorama_that_fails_keeps_the_game(tmp_path, monkeypatch, capsys):
    job = make_job(tmp_path)
    job.height, job.panorama = 1080, True
    monkeypatch.setattr(engine, "game_seconds", lambda j: 3.0)
    monkeypatch.setattr(engine, "check_disk", lambda j: None)
    out = job.rec / "fullgame"
    out.mkdir()
    (out / "game.mp4").write_bytes(b"x")
    (out / "done.json").write_text(json.dumps({"output": "game.mp4"}))

    def fails(j, name, args, **kw):
        raise engine.Failed("panorama_failed", "panorama failed (exit 1)")

    monkeypatch.setattr(engine, "step", fails)
    with pytest.raises(engine.Failed) as e:
        engine.panorama_copy(job, out / "game.mp4")
    assert e.value.code == "panorama_failed" and "game.mp4 is finished and kept" in e.value.message
    assert (out / "game.mp4").exists() and "panorama" not in json.loads((out / "done.json").read_text())


def test_a_finished_game_isnt_rendered_again(tmp_path, monkeypatch, capsys):
    job = footage_job(tmp_path)
    st = job.state()
    st["pitch"]["status"] = "approved"
    job.save_state(st)
    (job.dir / "questions.json").write_text("{}")
    out = job.rec / "fullgame"
    out.mkdir()
    (out / "game.mp4").write_bytes(b"x")
    (out / "done.json").write_text(json.dumps({"seconds": 30000}))

    def no_step(*a, **k):
        raise AssertionError("rendered again")
    monkeypatch.setattr(engine, "step", no_step)
    assert engine.run(job, None) == engine.EXIT_OK
    ev = [json.loads(l) for l in capsys.readouterr().out.splitlines()]
    assert ev[-1]["event"] == "done" and ev[-2] == {**ev[-2], "step": "game", "status": "skipped"}


# ------------------------------------- questions a script or a model answers


def asked_job(tmp_path):
    """A prepared recording, small: a 20 x 8 degree panorama with one line and
    two keypoints (one off the picture)."""
    import cv2
    import numpy as np

    job = make_job(tmp_path)
    rec = job.rec
    (rec / "pitch").mkdir()
    pano = {"image": "background.png", "degPerPx": 0.03, "yawRange": [-10.0, 10.0], "pitchRange": [0.0, 8.0]}
    cv2.imwrite(str(rec / "pitch" / "background.png"), np.full((266, 666, 3), 90, np.uint8))
    (rec / "pitch" / "pitch.json").write_text("{}")
    (rec / "pitch" / "review.json").write_text(json.dumps({
        "pitch": {"lengthM": 100.0, "widthM": 60.0, "cameraHeightM": 6.0, "fittedWith": "lines"},
        "lines": [[[-9.0, 4.0], [9.0, 4.0]]], "goals": [], "panorama": pano,
        "points": {"left corner flag": {"yaw": -9.5, "pitch": 4.0}, "halfway far end": {"yaw": 0.0, "pitch": 2.0},
                   "right corner flag": {"yaw": 14.0, "pitch": 4.0}}}))
    st = job.state()
    q = engine.write_questions(job, st)
    job.save_state(st)
    return job, q


def flags(**kw):
    import argparse

    base = dict(left=None, approve=False, closeup=[], pano=[], point=[], keep=[], skip=[], share=False, format=None)
    return argparse.Namespace(**{**base, **kw})


def test_questions_say_what_is_asked_and_come_with_pictures(tmp_path):
    job, q = asked_job(tmp_path)
    assert q["pending"] == ["pitch"] and "kits" not in q
    assert q["pitch"]["ask"] and any("osb-engine answer" in h for h in q["pitch"]["howToAnswer"])
    pts = q["pitch"]["points"]
    assert "closeup" not in pts["right corner flag"]  # the fit puts it off the panorama
    for name in ("left corner flag", "halfway far end"):  # one against the picture's edge, one in the middle
        c = pts[name]["closeup"]
        assert (job.rec / c["image"]).exists()
        assert c["yaw0"] + c["fit"][0] * c["degPerPx"] == pytest.approx(pts[name]["yaw"], abs=c["degPerPx"])
        assert c["pitch0"] + c["fit"][1] * c["degPerPx"] == pytest.approx(pts[name]["pitch"], abs=c["degPerPx"])
        assert 0 <= c["fit"][0] < c["width"] and 0 <= c["fit"][1] < c["height"]


def test_the_brief_is_one_document_with_whole_paths(tmp_path, capsys):
    job, _ = asked_job(tmp_path)
    capsys.readouterr()
    assert engine.questions_brief(job) == 0
    b = json.loads(capsys.readouterr().out)
    assert b["pending"] == ["pitch"] and [x["question"] for x in b["questions"]] == ["pitch"]
    pitch, = b["questions"]
    assert Path(pitch["overlay"]).is_absolute() and "lines" not in pitch
    assert Path(pitch["points"]["halfway far end"]["closeup"]["image"]).exists()
    assert pitch["points"]["right corner flag"]["closeup"] is None
    assert "answer" in b["next"]


def test_an_answer_from_flags_is_what_the_app_would_send(tmp_path, capsys):
    job, q = asked_job(tmp_path)
    c = q["pitch"]["points"]["halfway far end"]["closeup"]
    x, y = c["fit"][0] + 30, c["fit"][1] - 15  # 30 px right and 15 px up of the fit, in the close-up
    assert engine.answer(job, "pitch", flags(closeup=[f"halfway far end={x},{y}"], pano=["left corner flag=20,133"],
                                             skip=["right corner flag"])) == 0
    a = json.loads((job.dir / "answers.json").read_text())
    engine.validate(a, "engine-answers.schema.json", "answers")
    assert a["pitch"]["share"] is False  # sharing only when asked for
    assert a["pitch"]["points"]["halfway far end"] == {"yaw": pytest.approx(0.3, abs=0.011), "pitch": pytest.approx(1.85, abs=0.011)}
    assert a["pitch"]["points"]["left corner flag"] == {"yaw": pytest.approx(-9.4), "pitch": pytest.approx(3.99)}
    assert a["pitch"]["points"]["right corner flag"] == {"skipped": True}
    assert "prepare" in json.loads(capsys.readouterr().out.split("\n}\n")[-2] + "\n}")["next"]


@pytest.mark.parametrize("question, kw, says", [
    ("pitch", {}, "needs --approve"),
    ("pitch", {"approve": True, "keep": ["halfway far end"]}, "stands alone"),
    ("pitch", {"closeup": ["no such point=1,2"]}, "no such point"),
    ("pitch", {"closeup": ["right corner flag=1,2"]}, "no close-up"),
    ("pitch", {"closeup": ["halfway far end=5000,2"]}, "outside its close-up"),
    ("pitch", {"keep": ["halfway far end"], "skip": ["halfway far end"]}, "more than once"),
    ("kits", {}, "takes one of"),
    ("cameras", {"left": "main"}, "isn't waiting"),
    ("goals", {}, "takes one of"),
])
def test_an_answer_that_doesnt_fit_the_question_is_refused(tmp_path, question, kw, says):
    job, _ = asked_job(tmp_path)
    with pytest.raises(engine.Failed) as e:
        engine.answer(job, question, flags(**kw))
    assert says in e.value.message and e.value.exit_code == engine.EXIT_BAD_INPUT
    assert not (job.dir / "answers.json").exists()


def test_approving_waits_for_marked_points_when_the_cameras_came_from_the_pitch(tmp_path):
    job, _ = asked_job(tmp_path)
    st = job.state()
    st["pitch"]["approveAllowed"] = False
    q = engine.write_questions(job, st)
    assert "isn't allowed yet" in q["pitch"]["howToAnswer"][0]
    with pytest.raises(engine.Failed, match="can't be approved yet"):
        engine.answer(job, "pitch", flags(approve=True))


def test_status_says_what_to_run_next(tmp_path, capsys):
    job = make_job(tmp_path)
    engine.status(job)
    assert "prepare" in json.loads(capsys.readouterr().out)["next"]
    job, _ = asked_job(tmp_path / "asked")
    capsys.readouterr()
    engine.status(job)
    line = capsys.readouterr().out
    engine.validate(json.loads(line), "engine-event.schema.json", "event")
    assert "questions" in json.loads(line)["next"]


# ------------------------------ the ball, chunk by chunk, while the game runs


def follow_log(job, k, aim, detected=(0, 100)):
    logs = job.rec / "fullgame" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    (logs / f"follow_{k:02d}.log").write_text(
        f"ball: 12 on-pitch candidates, 0 static spots, path detected in {detected[0]}/{detected[1]} frames;"
        f" aim at the ball in {aim}% of the clip\n")


@pytest.mark.parametrize("shares,final,low", [
    ([31], False, None),            # rec7 with the standard judge: chunk 0 alone looks fine
    ([31, 2], False, True),         # ... and the second chunk says it isn't
    ([31, 0, 2, 1, 0, 2, 1, 0, 2, 1], True, True),
    ([28, 64, 41], False, False),   # rec7 with its own judge
    ([4], True, True),              # a one-chunk game is judged on that chunk once it is done
    ([40, 3, 55, 60], False, False),  # one poor chunk (a long stoppage) doesn't say the ball is unknown
])
def test_a_ball_the_models_dont_know_shows_from_the_second_chunk(tmp_path, shares, final, low):
    job = make_job(tmp_path)
    assert engine.ball_share(job) == {}
    for k, s in enumerate(shares):
        follow_log(job, k, s)
    b = engine.ball_share(job, final=final)
    assert b["ballAimByChunk"] == shares and b.get("ballLow") is low


def ready_to_run(tmp_path):
    job = footage_job(tmp_path)
    st = job.state()
    st["pitch"]["status"] = "approved"
    job.save_state(st)
    (job.dir / "questions.json").write_text("{}")
    return job


def fullgame_events(job, lines):
    with (job.dir / "events.jsonl").open("a") as f:
        for e in lines:
            f.write(json.dumps({"at": "2026-11-10T20:00:00-0800", **e}) + "\n")


def test_run_says_the_ball_is_low_after_the_second_chunk(tmp_path, monkeypatch, capsys):
    job = ready_to_run(tmp_path)
    monkeypatch.setattr(engine, "check_disk", lambda j: None)
    monkeypatch.setattr(engine, "finish_output", lambda *a: None)

    steps = []

    def fake_fullgame(job_, name, args, *, done=None, uv_with=(), watch=None):
        steps.append(name)
        if name in ("kit-sample", "kits"):  # run's first steps, since prepare stopped making the kit groups
            return
        fullgame_events(job, [{"event": "plan", "chunks": 3, "chunkS": 600, "gameS": 1800, "done": []}])
        watch(None)
        for k, aim in enumerate([31, 2, 0]):
            fullgame_events(job, [{"event": "start", "stage": "ball", "chunk": k},
                                  {"event": "chunk", "stage": "ball", "chunk": k, "ok": True, "seconds": 5}])
            follow_log(job, k, aim)
            fullgame_events(job, [{"event": "start", "stage": "follow", "chunk": k},
                                  {"event": "chunk", "stage": "follow", "chunk": k, "ok": True, "seconds": 7}])
            watch(None)
    monkeypatch.setattr(engine, "step", fake_fullgame)
    assert engine.run(job, None) == engine.EXIT_OK
    assert steps[:2] == ["kit-sample", "kits"] and len(steps) == 3  # the kit groups, then the game
    ev = [json.loads(l) for l in capsys.readouterr().out.splitlines()]
    for e in ev:
        engine.validate(e, "engine-event.schema.json", "event")
    ball = [e for e in ev if e["event"] == "ball"]
    assert [(e["chunksDone"], e.get("ballLow")) for e in ball] == [(1, None), (2, True), (3, True)]
    assert ball[1]["chunks"] == 3 and ball[1]["ballAimByChunk"] == [31, 2]
    assert ev[-1]["event"] == "done" and ev[-1]["ballLow"] is True


def test_status_lists_each_chunk(tmp_path, capsys):
    job = ready_to_run(tmp_path)
    engine.status(job)
    assert json.loads(capsys.readouterr().out)["chunkDetails"] == []
    # An earlier run did chunk 0 and was stopped in chunk 1; this one is in chunk 2's ball stage.
    fullgame_events(job, [{"event": "plan", "chunks": 3, "chunkS": 600, "gameS": 1799, "done": []},
                          {"event": "start", "stage": "ball", "chunk": 0},
                          {"event": "chunk", "stage": "ball", "chunk": 0, "ok": True, "seconds": 1500.5, "log": "x"},
                          {"event": "start", "stage": "ball", "chunk": 1},
                          {"event": "start", "stage": "follow", "chunk": 0},
                          {"event": "chunk", "stage": "follow", "chunk": 0, "ok": True, "seconds": 1400},
                          {"event": "plan", "chunks": 3, "chunkS": 600, "gameS": 1799, "done": [0]},
                          {"event": "start", "stage": "ball", "chunk": 1},
                          {"event": "chunk", "stage": "ball", "chunk": 1, "ok": True, "seconds": 900},
                          {"event": "start", "stage": "follow", "chunk": 1},
                          {"event": "chunk", "stage": "follow", "chunk": 1, "ok": False, "seconds": 20, "log": "x"},
                          {"event": "start", "stage": "ball", "chunk": 2}])
    follow_log(job, 0, 31, detected=(50, 200))
    (job.rec / "fullgame" / "logs" / "ball_00.log").write_text("")
    engine.status(job)
    line = json.loads(capsys.readouterr().out)
    engine.validate(line, "engine-event.schema.json", "event")
    c = line["chunkDetails"]
    assert [(x["chunk"], x["startS"], x["seconds"]) for x in c] == [(0, 0, 600), (1, 600, 600), (2, 1200, 599)]
    assert c[0]["ball"] == {"status": "done", "seconds": 1500.5, "log": str(job.rec / "fullgame" / "logs" / "ball_00.log")}
    assert c[0]["follow"]["status"] == "done" and c[0]["ballAimPct"] == 31 and c[0]["ballDetectedPct"] == 25
    assert c[1]["ball"]["status"] == "done" and c[1]["follow"] == {"status": "failed", "seconds": 20}
    assert c[2]["ball"]["status"] == "running" and c[2]["follow"] == {"status": "waiting"}
    assert line["ballAimByChunk"] == [31] and "ballLow" not in line


def test_a_game_made_again_doesnt_show_the_last_runs_chunks(tmp_path, capsys):
    """The video was deleted and the game run again: the ball and the roles
    are on disk, the camera and the render are done again. Status says
    nothing of the last run's times or ball figures for a chunk until it
    is made again."""
    job = ready_to_run(tmp_path)
    first = [{"event": "plan", "chunks": 2, "chunkS": 600, "gameS": 1199, "done": []}]
    for k in range(2):
        first += [{"event": "start", "stage": "ball", "chunk": k},
                  {"event": "chunk", "stage": "ball", "chunk": k, "ok": True, "seconds": 1500, "log": "x"},
                  {"event": "start", "stage": "follow", "chunk": k},
                  {"event": "chunk", "stage": "follow", "chunk": k, "ok": True, "seconds": 1300}]
    again = [{"event": "plan", "chunks": 2, "chunkS": 600, "gameS": 1199, "done": []},
             {"event": "start", "stage": "ball", "chunk": 0},
             {"event": "chunk", "stage": "ball", "chunk": 0, "ok": True, "seconds": 0.0, "log": "x", "kept": True},
             {"event": "start", "stage": "follow", "chunk": 0}]
    fullgame_events(job, first + again)
    follow_log(job, 0, 35)
    follow_log(job, 1, 63)
    engine.status(job)
    line = json.loads(capsys.readouterr().out)
    engine.validate(line, "engine-event.schema.json", "event")
    c = line["chunkDetails"]
    assert c[0]["ball"] == {"status": "done", "kept": True}
    assert c[0]["follow"]["status"] == "running" and "seconds" not in c[0]["follow"]
    # (The last run's logs are still there to open: they are added to, not replaced.)
    assert c[1]["ball"] == {"status": "waiting"} and c[1]["follow"]["status"] == "waiting"
    assert "seconds" not in c[1]["follow"]
    assert not any("ballAimPct" in x for x in c) and "ballAimByChunk" not in line

    # Chunk 0 made again: its new figure, and still nothing of chunk 1's old one.
    fullgame_events(job, [{"event": "chunk", "stage": "follow", "chunk": 0, "ok": True, "seconds": 1200}])
    follow_log(job, 0, 71)
    engine.status(job)
    line = json.loads(capsys.readouterr().out)
    c = line["chunkDetails"]
    assert (c[0]["follow"]["status"], c[0]["follow"]["seconds"], c[0]["ballAimPct"]) == ("done", 1200, 71)
    assert "ballAimPct" not in c[1] and line["ballAimByChunk"] == [71]


def test_a_ball_set_can_be_made_while_the_game_runs(tmp_path, monkeypatch, capsys):
    job = make_job(tmp_path)
    segs = [{"index": i, "durationMs": 300000} for i in range(6)]
    (job.rec / "manifest.json").write_text(json.dumps({"schemaVersion": 1, "gameId": "g1", "sessionId": "s1",
                                                       "createdAt": "x", "devices": [{"role": "main", "segments": segs}]}))
    monkeypatch.setattr(engine, "game_seconds", lambda job_: 1800.0)
    with pytest.raises(engine.Failed) as e:
        engine.label(job, "moments", 0, [10.0], 0)
    assert e.value.code == "no_game"
    (job.rec / "detect").mkdir()
    with pytest.raises(engine.Failed) as e:
        engine.label(job, "ball", 4, [], 0)
    assert e.value.code == "no_candidates"
    (job.rec / "detect" / "ball_0_0_600.win.json").write_text("{}")
    used = []

    def fake_labelset(job_, name, args, **kw):
        used.append(args[3])
        sd = Path(args[args.index("--out") + 1])
        p = sd / "items.json"
        items = json.loads(p.read_text()) if p.exists() else []
        n = len(items)
        items += [{"id": f"b{n + i}", "image": f"images/b{n + i}.jpg", "segment": 0, "t": 10.0 * (n + i),
                   "width": 3840, "height": 2160, "candidates": []} for i in range(int(args[4]))]
        p.write_text(json.dumps(items))
    monkeypatch.setattr(engine, "step", fake_labelset)
    # The first try stopped before the set was written; by the next, chunk 1 is through too.
    sd = job.dir / "labels" / "ball-1"
    assert json.loads((sd / "request.json").read_text())["partial"] is True   # kept from the refused try
    (sd / "request.json").write_text(json.dumps({"kind": "ball", "count": 4, "at": [], "random": 0, "seed": 1,
                                                 "partial": True, "chunks": [0]}))
    (job.rec / "detect" / "ball_0_600_600.win.json").write_text("{}")
    assert engine.label(job, "ball", 4, [], 0) == engine.EXIT_OK
    assert set(used) == {"ball_0_0_600.win.json"}          # the chunks it was first made from
    s = json.loads((sd / "set.json").read_text())
    assert s["partial"] is True and len(s["items"]) == 4
    engine.validate(json.loads(capsys.readouterr().out.splitlines()[-1]), "engine-event.schema.json", "event")
    # A new set, asked for now, takes both chunks.
    used.clear()
    assert engine.label(job, "ball", 4, [], 0) == engine.EXIT_OK
    assert set(used) == {"ball_0_0_600.win.json", "ball_0_600_600.win.json"}
    assert json.loads((job.dir / "labels" / "ball-2" / "request.json").read_text())["chunks"] == [0, 1]


def test_a_kits_answer_from_before_is_left_out(tmp_path):
    """An answers file written when the kit groups were still checked goes on working."""
    old = {"pitch": {"round": 1, "approve": True}, "kits": {"round": 1, "merge": [[0, 7]], "share": True}}
    now = engine.current_answers(old)
    assert now == {"pitch": {"round": 1, "approve": True}}
    engine.validate(now, "engine-answers.schema.json", "answers")


def test_a_job_prepared_before_runs_without_the_kits_answered(tmp_path):
    """state.json from an earlier engine still lists the kit check as pending: it is no longer waited for."""
    st = {"schemaVersion": 1, "pitch": {"round": 2, "status": "approved"},
          "kits": {"round": 1, "status": "pending", "k": 8}, "applied": []}
    assert engine.pending_questions(st) == []


# ------------------------------------------------- the joint fit after a stitch


def stitched_prepare(tmp_path, monkeypatch, fail=()):
    """prepare with stand-in steps on a game whose phones stitched; returns (job, the steps called)."""
    job = make_job(tmp_path)
    segs = [{"index": i, "durationMs": 300000, "objectKey": f"m/{i}.mp4"} for i in range(4)]
    monkeypatch.setattr(engine, "check_footage", lambda j, whole=False: {"devices": [{"role": "main", "segments": segs}]})
    calls = []

    def fake_step(job_, name, args, *, done=None, uv_with=(), watch=None):
        if done is not None and done.exists():
            return
        calls.append(name)
        if name in fail:
            raise engine.Failed(f"{name}_failed", f"{name} failed (exit 1)")
        r = job_.rec
        made = {"sync": r / "phase0" / "report.json", "pitch": r / "pitch" / "pitch.json", "goals": r / "pitch" / "goals.json",
                "cameras-joint": r / "joint" / "auto.json", "pitch-review": r / "pitch" / "review.json"}[name]
        assert done == made
        if name == "cameras-joint":
            assert args == ["jointfit.py", str(r), "auto", "--seg", "1"]  # the segment the pitch was fitted on
            (r / "pitch" / "goals.json").unlink(missing_ok=True)  # as a fit that is taken does
        made.parent.mkdir(parents=True, exist_ok=True)
        made.write_text("{}")
    monkeypatch.setattr(engine, "step", fake_step)
    monkeypatch.setattr(engine, "write_questions", lambda job_, st: engine.save_questions(job_, {
        "schemaVersion": 1, "recording": "r", "pending": engine.pending_questions(st),
        "pitch": {"round": st["pitch"]["round"], "status": st["pitch"]["status"], "background": "b", "overlay": "o",
                  "fit": {}, "lines": [], "points": {}}}))
    return job, calls


def test_the_lenses_are_fitted_with_the_pitch_before_it_is_first_asked_about(tmp_path, monkeypatch, capsys):
    """Between the lines-only pitch and the goals, once: the goals and the question are of the
    cameras the fit left. Never again on that game: its answers are in that panorama's angles."""
    monkeypatch.delenv("OSB_JOINT_AUTO", raising=False)
    job, calls = stitched_prepare(tmp_path, monkeypatch)
    assert engine.prepare(job, None) == 0
    assert calls == ["sync", "pitch", "cameras-joint", "goals", "pitch-review"]
    (job.rec / "joint" / "auto.json").unlink()  # even with its record gone
    calls.clear()
    assert engine.prepare(job, None) == 0 and calls == []
    engine.prepare(job, {"pitch": {"round": 1, "approve": True}})
    assert calls == []


def test_a_game_asked_about_before_keeps_its_stitch(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("OSB_JOINT_AUTO", raising=False)
    job, calls = stitched_prepare(tmp_path, monkeypatch)
    job.dir.mkdir(parents=True, exist_ok=True)
    (job.dir / "questions.json").write_text("{}")  # an earlier engine's prepare
    assert engine.prepare(job, None) == 0 and "cameras-joint" not in calls


def test_the_joint_fit_can_be_left_out_and_cant_stop_prepare(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("OSB_JOINT_AUTO", "0")
    job, calls = stitched_prepare(tmp_path / "off", monkeypatch)
    assert engine.prepare(job, None) == 0 and calls == ["sync", "pitch", "goals", "pitch-review"]
    monkeypatch.delenv("OSB_JOINT_AUTO")
    job, calls = stitched_prepare(tmp_path / "fails", monkeypatch, fail=("cameras-joint",))
    assert engine.prepare(job, None) == 0 and calls == ["sync", "pitch", "cameras-joint", "goals", "pitch-review"]


def test_marked_points_fit_the_lenses_too_and_a_fit_that_fails_changes_nothing(tmp_path, monkeypatch, capsys):
    """After pitch.py's refit to a round's points, before the goals; a step that fails is passed
    over, and OSB_JOINT_AUTO=0 leaves it out."""
    answer = {"pitch": {"round": 1, "points": {"left corner flag": {"yaw": 1.5, "pitch": 2.5}}}}

    def applied(where, fail=()):
        job = make_job(where)
        (job.rec / "pitch").mkdir()
        (job.rec / "pitch" / "review.json").write_text(json.dumps({"points": {}}))
        calls = []

        def fake_step(job_, name, args, *, done=None, uv_with=(), watch=None):
            calls.append(name)
            if name in fail:
                raise engine.Failed(f"{name}_failed", "failed")
            if name.startswith("goals"):
                (job_.rec / "pitch" / "goals.json").write_text("{}")
        monkeypatch.setattr(engine, "step", fake_step)
        st = job.state()
        engine.apply_answers(job, st, answer, 2)
        return calls, st

    monkeypatch.delenv("OSB_JOINT_AUTO", raising=False)
    calls, st = applied(tmp_path / "a", fail=("cameras-joint-1",))
    assert calls == ["pitch-refit-1", "cameras-joint-1", "goals-1"] and st["pitch"]["round"] == 2
    monkeypatch.setenv("OSB_JOINT_AUTO", "0")
    assert applied(tmp_path / "b")[0] == ["pitch-refit-1", "goals-1"]
