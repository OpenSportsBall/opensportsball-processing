# Backlog

Open processing and ML work, roughly in priority order within each section.
Phases refer to the main OpenSportsBall repo's `docs/PLAN.md`. When an item
is done, delete it here and mention it in the commit. App, API and
infrastructure work is tracked in the main repo's `docs/BACKLOG.md`.

## Phase 0: feasibility on real footage

- [ ] Carry the `processing/spikes/phase0.py` findings into the
      pipeline. From a 5-minute handheld field clip (2026-10-12) and a
      97.5-minute night game on a fixed mount (2026-10-14, recording
      `78618588`, 21 segments per phone, run locally off the phones):
      - Audio sync locks in every segment of the game (most 4 s windows
        clean). Clock drift is not constant: the per-segment fit reads
        -3.9 ppm in segment 0, -7.8 by segment 4, -8.0 by 5, then -8.2 to
        -9.4 for the rest of the game (the phones warming up?); the
        5-minute field clip read -5.9 and -4.6. Still <= ~2.5 ms per
        5-minute segment, so one offset per segment is enough
        (`footage/rec3/phase0/report.json`).
      - Whiten only 150 Hz-8 kHz (partial PHAT, beta 0.8): AAC leaves
        almost nothing outside that band, and whitening it made a false
        peak at zero lag that the search returned as its answer (desk
        test, 2026-10-12).
      - Re-sync every segment by audio. The offset jumps by up to 390 ms
        at segment switches (the phones lose different amounts), and
        `startedAtDeviceMs` doesn't show it: BLE+metadata was 10 ms off
        for segment 0 and 309 ms off by segment 20. At the start BLE is
        within about a frame (5 ms at segment 0 of the field clip; 22 and
        31 ms on two short desk tests, unverified); on the game its error
        grows with every switch (-59 ms by segment 5, -119 by 13, -309
        by 20), so it only seeds the audio search.
      - Stitch: OpenCV's panorama stitcher (estimated focal lengths and
        rotations, graph-cut seam, multi-band blend). One calibration from
        segment 0 held for the whole mounted game: overlap points moved
        ~3 px median at 960 px wide in every segment, the same as the
        measurement noise within one segment. The handheld clip drifted
        (45-57 deg apart), so the pipeline needs a rigid mount or a
        periodic re-estimate. Single-pair estimates of the angle are
        noisy at night (78.8-86.8 deg); compare homographies instead.
        The stitcher's own per-segment re-estimate failed in 9 of 21
        night segments (calibration used 5 of 8 pairs), so "every
        segment" is the homography check, whose overlap points moved
        1-4 px median and up to 6-28 px at worst (near-field rows; the
        maxima unverified).
      - A homography fitted on field points did worse than the stitcher:
        turf texture gives mostly false matches.
      - 97.5 min of 4K on battery: thermal nominal throughout; battery
        100 to 74% (Pixel 11) and 55% (11 Pro); ~24 GB per phone.
      - Second night game (rec4, 2026-10-21, 115 min, 25 segments per
        phone; Pixel 11 Main, Pixel 11 Pro Secondary mounted upside
        down): audio sync locks in every segment, drift -5.6 ppm. The
        offset climbs at every switch, 69 ms (seg 0) to 2.93 s (seg 24),
        ~120 ms per switch; BLE+metadata is 22 ms off at seg 0 and 776 ms
        by seg 24. Stitch 79.6 deg apart on 3 of 8 pairs; per-segment
        estimates 76.6-87.9 deg in 11 of 25 segments plus one degenerate
        (169 deg). Refined on 394 matches: 11.6 -> 5.0 px median at 4K.
      - First iPhone + Pixel game (rec5, 2026-10-28; Pixel 11 Main, iPhone
        14 Pro Secondary; 2026-10-29): the Pixel cuts segments at ~285 s,
        the iPhone at 300 s, so Main's segment k and Secondary's k drift
        15 s apart per segment. Index pairing froze the iPhone half for the
        first 30-135 s of each segment (~23 of 92 min). The start stamps
        were 1.8 s off at the start and 3.9 s by the end (1737 + 107.5 ms
        per segment, residuals <= 17 ms), past sync's +-2 s search, so
        sync failed (sharpness 0.7-1.2 from segment 3). Now phase0.py
        pairs each Main segment with the file that overlaps it most,
        searches around the previous segment's stamp error (+-8 s for the
        first), lists a second overlapping file as secondaryPieces that
        game_stream switches to mid-segment, and counts a sync as
        confident when it is sharp (>= 3) or most 4 s windows agree. All
        20 pairs lock, leftover stamp error <= 42 ms; drift +14 ppm. Raw
        rec5 matches the hand-built rec5-game (offsets within 0.02 ms,
        frames across a switch identical); rec2-rec4 pair as before
        (7cfd1f2).
      - A Secondary that stopped early (the game of 2026-11-11: Pixel 11
        Main 99.5 min in 21 segments, iPhone Secondary 44.9 min in 9
        files; 2026-11-12). phase0.py paired every later Main segment
        with Secondary's last file and died asking it for a frame past
        its end (the mount check: `IndexError` in `frames_at(...)[0]`),
        so `prepare` failed at the sync; past that, game_stream repeated
        Secondary's last frame for the rest of the game, which the
        detectors and the render would have taken as live. Now a Main
        segment with under 10 s of Secondary (or under 30 s that doesn't
        lock) is placed from the stamps and not synced, one with none is
        marked `noSecondary`, the report gives `secondaryCoverage` (the
        stretches of the game Secondary has; gaps up to 2 s count as
        covered, as readers hold a frame across them), and the stitch,
        the camera refinement, the exposure match and the engine's pitch
        and kit sample use segments that have both phones. Where
        Secondary has nothing, game_stream gives blank frames, ballwin
        and roles search Main alone, and follow.py renders Main alone:
        the seam goes to Secondary's far side, blobs count only where
        Main sees, the background is relearnt for 2 s when half the
        panorama changes, and the view stays inside Main's frame
        (corners included). Play on Secondary's side is then not in the
        video: nothing filmed it. Tried on the 2026-11-04 game (Pixel +
        iPhone) with Secondary cut to its first two files: sync,
        cameras, and two 60 s chunks across the end of its footage
        render with no frozen or black half. Not yet run on a whole game
        with a gap, and the app doesn't say that part of the game is
        Main alone. A phones' footage that never overlaps fails as
        `no_overlap`.
      - The stitcher failed on rec5: 0/8 pairs over the game, 1/8 on
        segments 7, 12 and 17 (focal 415/449 px, 72.8 deg apart), with
        overlap features in 3 of 20 segments. The phones overlap on a
        narrow strip of turf and the iPhone half is out of focus. The
        cameras were set by hand (2026-10-29): Main from the manifest's
        FOV and gravity sensor, the angle between the phones from the
        touchline and halfway paint (~81 deg), then rotation, k1 and the
        7 cm lens offset fitted jointly on the overlap; agreement in the
        overlap went from 0.25 / 0.68 / 0.86 to 0.90 / 0.90 / 0.85 near /
        middle / far (unverified: the scripts were not kept), and a
        0.75 deg step at the far goal went away. A game whose views barely
        overlap needs a wider overlap at setup or a calibration from the
        pitch.
      - rec7 (2026-11-04, Pixel 11 + iPhone 14 Pro, 99.95 min): sync locks
        but sharp matches are rarer (mostly 1.5-3 against 3-9 on rec6);
        stamp error ~-2.2 s by the end. Stitch ok on 3/8 pairs, 79.2 deg
        apart, the angle 77.7-87.1 deg over 14/22 segments. phase0.py had
        calibrated from the last settings lock of the whole game (rec7
        re-locked at ~52 and ~75 min), so in effect from all of segment 0,
        warm-up included; rec6 the same. It now takes the last lock within
        segment 0 (rec7 249.5 / 254.9 s, rec6 37.4 s; 1a12e90). rec6's and
        rec7's cameras were made the old way and not rebuilt (that would
        void their pitch fits and taps); it may explain part of rec7's
        weak stitch.
      - Line fit (2026-11-05, rec7, measured only; nothing re-rendered):
        the paint didn't line up at the seam (centre circle split up to
        ~10 px at 4K, worst toward the phones' frame edges). refine() fits
        SIFT matches, mostly sky, trees and false turf matches, never the
        paint. `follow.refine_lines` now fits paint centrelines (median
        background per phone, top-hat + skeleton, pieces >= 150 px) in
        both directions by distance transform, with both lenses, a lens
        offset Camera.t (in camera heights; parallax on a level ground,
        so no pitch map is needed) and a Secondary rotation per sampled
        segment. Held out (segments 6 and 15, fitted on 0/4/8/13/17):
        1.80 -> 0.76 and 2.57 -> 0.82 px median at 4K. Offset alone on
        segment 6: 0.79 -> 0.64 px, 6.6 cm across (the far rows gain
        most, 1.16 -> 0.45). Fitting the ground's tilt too didn't help
        (0.67). Fit on segment 1 vs 6: each 0.6 px on its own and
        ~5.8 px on the other, Secondary rolled ~0.4 deg between them
        (the mount moved early in the game, after the calibration
        window). The kept rotation is the one most segments agree with;
        the others are listed in cameras.json "lineFit.mountMoved".
        Adds ~2-3 min to building cameras.json.
- [ ] Line detection and pitch mapping without taps. Every field since
      rec3 has needed taps; the joint fit (`jointfit.py`, below) fixed the
      lenses but not this. Untapped joint fits, priors from the lens table
      with the recording left out (2026-11-09): rec7 3.1 / 9.5 px tap
      error, rec6 6.4 / 16.0 (about its tapped fit), rec4cal 35.3 / 78.0
      (length runs to 117 m against ~105; 4.1 px with a 1% different
      prior, so unstable), rec5-game fails. And they started from the
      tapped pitch.json: a real untapped game starts worse. Where it fails:
      - Paint in the phones' own frames: `pitch.line_mask`'s scales were
        tuned on the 0.03 deg panorama. rec5-game's far yellow lines go
        undetected; rec6's white mask is so wide that 97% of model points
        sit "on paint", so the paint term says nothing there.
      - The far ends: the end boxes and goal lines are thin and few pixels
        tall, and the fit locks the ends onto the wrong paint (length runs
        away). Junction detection found one box of four on rec4.
      - The start: `best_start` searches camera heights; nothing measures
        the centre circle, halfway line or touchlines to seed the pose.
        Measured 2026-11-10 after the app showed rec7 (4 segments,
        panorama from segment 1) as 106.7 x 63.9 m with the far touchline
        through mid-pitch: every start in a grid of 29 heights (1.9-10 m)
        and 4 camera distances, on nine panoramas (rec3-rec7), against
        each one's checked fit (worst of 7 key points within 1 deg). The
        starts that reach the right fit are few and uneven: 1-5 of 29
        heights on the five panoramas that have one (rec7 from the app:
        4.25 and 5.5 m only, not 5.0 or 6.0), none on rec4, rec4cal's old
        stitch, rec5 and rec6. START_HEIGHTS went from 7 to 15 (half
        metres): fixes rec7 from the app, changes no panorama that worked;
        29 heights found nothing more; other camera distances added wrong
        fits that outscore the right one (rec6 0.669, rec5 0.974). The
        paint score doesn't tell a wrong fit from a right one (wrong
        0.45-0.56, right 0.40-0.62), so no "weak fit, ask for taps"
        threshold was set. A denser grid is a patch: the fit needs a seed.
      Ideas: paint detection per phone at the scale the line should have
      there (its width is known from the current fit); fit the ends
      separately once the middle holds (pitch.fit_end_pose does this in the
      panorama); goals as end anchors (validated on rec3); a learned
      keypoint detector trained on the tapped recordings' `taps_src.json`
      (source pixels, so the labels survive stitch changes).
      Measure: tap error and the rec4 traced benchmark (`jointfit.py
      score` / `bench`) for untapped fits started from `best_start`, not
      from a tapped pitch.json; done when every tapped recording's
      untapped fit is within ~2x its tapped fit.
- [ ] Seed the pitch fit from the lines' geometry instead of a guessed
      start (proposed 2026-11-10, nothing built). `best_start` runs a
      local fit from START_POSE at 15 camera heights and keeps the one
      that scores best; the right fit is reached from 1-5 heights where
      it is reached at all (see "The start" above), so it works by luck.
      Compute the start from the panorama instead:
      1. Straight lines without a pose: each ground line and the camera
         make a plane, so every paint pixel's viewing direction votes for
         the planes through it (a Hough over plane normals). Finds
         touchlines, goal lines, box lines and the halfway line.
      2. Orientation: the lines fall into two parallel families (along
         and across the pitch); their two vanishing directions give the
         ground's tilt and the pitch's rotation, whatever the height.
      3. Scale: with the orientation known each line is an offset in
         camera heights; the centre circle's 9.15 m radius (or the
         16.5 m box depth) gives the height in metres.
      4. Label and polish: try which line is the near touchline, the
         halfway line and so on (few combinations), score each with
         paint_score, and start fit_pose from the best.
      It also gives the confidence the paint score can't (wrong fits
      0.45-0.56, right ones 0.40-0.62): a right labelling keeps fixed
      ratios (box depth to circle radius, 6- to 18-yard box), so a fit
      that breaks them can ask for taps instead of being shown to
      approve.
      Risks: multi-sport turf (rec5, rec6) has other sports' lines on the
      same two axes, so the orientation holds but there are more
      labellings to tell apart; far ends too faint for the mask leave
      only the near touchline, halfway line and circle, which is what
      fit_pose's first stage uses today.
      Cheaper fallback if this stalls: keep fit_pose and search the score
      globally first. One paint_score takes milliseconds against ~2 s a
      fit, so the 30 s that 15 fits take covers thousands of poses over
      height, distance, rotation and tilt. Less start-dependent, but
      still no check that the winner is right.
      Measure: the 2026-11-10 start grid, as a `pitchbench.py` mode (it
      was a throwaway script: nine panoramas, rec3, rec4, rec4cal and
      rec7 with their pre-joint ones, rec5-game, rec6 and rec7 from the
      app's 4-segment run; a fit is right when the worst of 7 key points
      is within 1 deg of the checked fit). Today 5 of 9 are right. Done
      when all nine are right with no start pose, and a wrong fit is
      flagged rather than offered for approval.
- [ ] Per-segment Secondary rotation in rendering: refine_lines already
      fits one per sampled segment, but every caller of setup_cameras
      (and game_stream across segment switches) uses one camera pair.
      rec7 segments 0-1 are ~5 px off with the game's rotation.
      - iPhone focus (2026-11-03): rec5's iPhone half was soft throughout
        (focus forced to lensPosition 1.0, past infinity on the Pro
        ultra-wide). With the app's settle-then-sweep lock, a tester's
        40 s iPhone 14 Pro clip locked at lens 0.85 (autofocus had settled
        at 0.851) and the locked stretch is as sharp as the best autofocus
        frames, corners included; the lock came only at 34.6 s of 40.
        Unverified (scratch measurements); not yet seen on a game.
- [ ] Cameras and pitch for every stretch of a game whose mount moved
      (asked 2026-11-19 as "a tripod moved mid-recording"; rewritten
      2026-12-12). One `phase0/cameras.json` and one `pitch/pitch.json`
      are used for the whole game, and both hold only while the mount
      stands still. rec8's moved twice: 6 deg at 395 s, and about 31 px
      at 4K in Main somewhere between 1140 and 2850 s.
      - Done (2026-12-11): the move is found before calibrating
        (`follow.mount_stretches`: a look through each phone every 60 s)
        and the cameras are fitted on the longest still stretch only,
        with a WARNING for the others and `mount` (stretches,
        calibratedOn, moved) in cameras.json. The other stretches are
        still drawn and tracked with cameras that don't fit them.
      - Cameras per stretch: `setup_cameras` run on each still stretch
        of `MOUNT_MIN_S` or more, and cameras.json holding a list
        (stretch, main, secondary, lineFit, levelled) with a lookup by
        Main's time (`follow.cameras_at(rec, t)`). The time before the
        first long stretch (a phone in hand) takes the first's.
      - Pitch per stretch, nothing asked again: the approved map and
        its taps are for one stretch's panorama. For another, carry the
        taps over by the rotation between the two stretches' panoramas
        (features both show; done by hand for rec8's November taps,
        2.2 px median on 6000 features) and refit (`pitch.py taps`,
        `goals`). Ask the user only if the refit fails its check. A
        translation too if the mount was carried, not turned.
      - Everything that reads the one calibration or the one map reads
        the one for its time: `pitch.background`, `ball.py`,
        `ballpath.py`, `offpitch.py`, `phases.py`, `play.py`,
        `teams.py`, `follow.py`'s render and `pano.py`, `jointfit.py`,
        `engine.py`'s steps and their caches (keyed by stretch), and
        `bench.py`'s inputs. A clip that straddles a move is cut at it.
      - Tell the user: an engine event and a line in the pitch check
        when the mount moved, with the times, in place of the printed
        warning.
      - The move's time to the second: the looks are 60 s apart and the
        cut is put halfway between two; search between them.
      - Not covered by the check today: a slow drift, a pole swaying in
        wind, a move in a part with one phone's video only (rec8's
        second move was seen in Main alone).
      - Test footage: rec8 (bench: both phones for 0-1425 s, Main only
        from 2850 s; the second stretch needs Secondary's later
        segments, which are not in the store).
      Done when rec8's whole game renders with its lines meeting at the
      seam in all three stretches, its pitch as close to its paint in
      each as in the one fitted today (near touchline about 2 px), and
      its play clips at 0 and 3000 s score no worse than the clip at
      600 s does now.
- [ ] Pixel 11 Pro reports a 108.8 deg horizontal field of view but its
      recorded frame is ~104 deg (stitcher's focal estimate); the Pixel
      11's 103.6 deg matches. Check `CameraSelection.horizontalFovDeg`
      (crop or zoom ratio). Processing doesn't depend on it today.
- [ ] A lens model per phone model, so the stitch can't drift in scale.
      The stitcher only sees the overlap, so it can't separate both
      focals from the angle between the phones: the same Pixel 11 came
      out at f 733.6 px @ 1920 on rec6 and 763.5 on rec7 (2026-11-04),
      and the 4% bent rec7's near touchline ~1 deg (pitch.py's w3 now
      absorbs it in the taps refit). Holding Main's lens at rec6's value
      and refitting only Secondary straightened the near touchline but
      broke the far end and centre (overlap error 5.0 -> 8.4 px at 4K):
      both lenses need to be known, not one. Earlier evidence (rec4,
      2026-10-22): refitting k1/k2 so the painted near touchline and
      halfway line come out straight works with focal free (off-plane
      16-20 -> 2-8 px at 4K, stitch 5.1 px) but with focal held the
      stitch degrades to 17.3 px. Factory intrinsics (`dumpsys
      media.camera`, unverified): Pixel 11 752.8 px @ 1920, matching the
      stitcher; Pixel 11 Pro 670.1 @ 1920, but the stitch wants ~726
      (21.3 px transfer at 670, 7.4 at 726) and the touchline/halfway
      angle on the ground is 90 deg at 726-730, 79.5 at 670. rec4cal
      uses Main's factory focal, 726 px for the Pro, no distortion,
      levelled to Main's gravity sensor (the fixture README). Plan:
      - Prior first: `follow.refine` pulls each focal toward the
        manifest's `video.horizontalFovDeg` (f = 960 / tan(hfov / 2) @
        1920: Pixel 11 755.3, iPhone 14 Pro 720.8) instead of fixing it;
        the Pixel 11 Pro's reported FOV is known to be wrong (above), so
        a table per (model, lens, resolution) overrides it.
      - Then measure the table: focal, k1, k2 per phone model from a game
        with tapped keypoints (the pitch is metric, so it pins the scale
        the overlap can't) or a checkerboard.
      - Check: rec7's near touchline straight with w3 = 0; the
        night-2026-10-21 marked-field benchmark (pitchbench.py) and the
        play bench no worse. Rebuilding cameras.json changes every
        panorama angle: existing pitch fits and taps.json need redoing
        (taps can be carried across through the phone pixels).
      - Joint fit (2026-11-09, `processing/spikes/jointfit.py`): taps
        carried into each phone's 4K pixels (`pitch/taps_src.json`), then
        one least squares over both lenses (focal, k1, k2), Secondary's
        rotation, the lens offset (metres) and the pitch pose, on each
        phone's own median background (one segment: rec7 11, rec4cal 12,
        rec6 2, rec5-game 10) and its paint, with the taps. No warp terms.
        Priors: focal from the lens table or the manifest FOV (10% with
        taps), k1/k2 sd 0.01, lens offset sd 3 cm. ~15 s per fit once the
        backgrounds are cached. Tap error at 4K, median / worst (current
        -> joint): rec7 6.9 / 20.6 -> 1.8 / 7.6, rec4cal 2.5 / 35.4 ->
        1.2 / 3.4, rec6 4.9 / 16.5 -> 2.7 / 7.0, rec5-game 6.5 / 49.6 ->
        2.9 / 45.2. rec4 traced benchmark at 4K (`jointfit.py bench`):
        all markings 4.5 -> 3.0 median, centre circle 22.8 -> 1.5, boxes
        ~2.5 -> <1, near touchline 7.0 -> 9.2. rec4cal's camera comes out
        at 3.0 m up against the measured 2.6 (the field drops away, see
        FINDINGS). Lens table (`lenses.json`, fitted with taps): Pixel 11
        747.5 +- 3.4 px @ 1920 (n=4, factory 752.8), Pixel 11 Pro 740.9
        +- 5.2 (n=2), iPhone 14 Pro 718.5 +- 13.1 (n=2; rec5-game's
        iPhone half is out of focus). Without taps, priors from the
        table with the recording left out: rec7 3.1 / 9.5 px, rec6 6.4 /
        16.0, rec4cal 35.3 / 78.0 (length runs to 117 m; 4.1 px with a 1%
        different prior, so unstable), rec5-game fails. The lens table
        doesn't make untapped games reliable: the far ends' paint does.
        Next:
        - Tried in the follow cam (2026-11-09): `jointfit.py mirror`
          builds footage/rec7-joint and footage/rec4cal-joint (same video,
          the joint cameras and pitch; must-see boxes, goals and taps
          carried through the phones' pixels, boxes moved 0.07-0.36 deg;
          pass A redone), `jointfit.py convert-detect` carries a clip's
          ball candidates and roles across (not re-detected). Play bench,
          `goalkick,goalframe,unsure,ball,goalin,ballhold,roles,kickoff,
          peoplesurge` with ballwin's candidates: rec4cal 9/15 -> 12/15
          (mean coverage 68 -> 84%), rec7 4/5 -> 4/5 (85 -> 88%); median
          width 58 -> 59 and 52 -> 53 deg. Variant A alone: rec4cal 10/15
          both (different moments), rec7 0/5 both. rec4cal's fitted goals
          come out 7.19 / 7.57 m wide against 7.67 / 7.78 (full size is
          7.32). Seam paint (`jointfit.py stitch`, rec7, px at 4K, current
          -> joint): seg 1 3.52 -> 5.18 (the mount moved), 6 1.81 -> 1.98,
          11 2.77 -> 2.53, 15 2.47 -> 2.15: the joint fit doesn't fix the
          seam; refine_lines does that. A 20 s render of each looked
          alike, no seam faults. Not adopted yet: 20 moments, ball
          candidates found with the old geometry.
        - Checked and corrected (2026-11-10). The numbers above are for
          the taps each fit was given. `jointfit.py <rec> holdout` deals
          the taps into five groups and scores each by a fit that
          wasn't given it (from `--start <rec>/pre_joint` on the adopted
          recordings). Left-out taps at 4K, median / worst, old stitch +
          warped pitch -> joint (fitted with all in brackets): rec7 6.9 /
          20.6 -> 3.8 / 7.5 (1.6 / 7.2), rec4cal 2.5 / 35.4 -> 2.2 / 19.6
          (1.4 / 4.9; the left corner flag 19.6), rec6 4.9 / 16.5 -> 4.8 /
          9.6 (3.2 / 9.8), rec5-game 6.5 / 49.6 -> 6.1 / 29.7 (3.0 / 17.1;
          11 taps, length 95-106 m across folds). Median halved on rec7,
          unchanged on the rest; the worst tap 1.7-2.7x closer on all.
          The fit itself: `fit()` differentiated one-sidedly a paint term
          that is sampled from an image, and the solver stopped on xtol
          far out. Synthetic rec7 (paint drawn through the adopted
          cameras, exact taps, start at the pre-joint cameras): one run
          ended at cost 7.5 against 0.77 with central differences, 15 cm
          high and 0.9 m long with the taps at 0.9 px; repeating the last
          stage didn't help (7.53 -> 7.53), re-running all four stages
          did slowly (7.5, 6.9, 6.7, 4.4). Now `jac="3-point"`, and the
          last stage repeats until a pass gains under 0.1% and moves no
          parameter 0.05 of its scale (report.json "fit": passes, cost,
          converged; stderr says when it didn't). A second run from its
          own result, pitch length: rec7 101.98 -> 102.00, rec4cal 105.29
          -> 105.35, rec5-game 103.56 -> 103.58, rec6 104.73 -> 105.07
          (the paint term is flat there). The loss: soft-L1 covered the
          priors too, so one 10 sd out cost 2.9, not 50; it now covers the
          paint and taps only. Left-out taps, softened -> Gaussian
          priors: rec7 3.9 -> 3.8 px, rec4cal 3.4 -> 2.2. The lens offset
          prior stays zero-centred at 3 cm a side (the lenses are ~7 cm
          apart, the direction depends on the mount); with it Gaussian
          the offsets come out under 2 cm (rec6's was 4-6 cm).
          New fits against the 2026-11-09 ones: rec7 f 751.7 / 727.7 -> 750.6 / 725.8, Secondary k1
          -0.0103 -> -0.0010, pitch 101.85 x 59.81 -> 101.98 x 59.87 m,
          camera 6.47 m both. rec4cal f 746.3 / 744.6 -> 749.6 / 740.1,
          Secondary k1 -0.0223 -> +0.0012, pitch 105.22 x 61.95 -> 105.29
          x 62.02, camera 2.99 -> 3.07 m (measured 2.6: further off),
          fitted taps 1.2 / 3.4 -> 1.4 / 4.9 px, halfway far end 0.84 ->
          1.75 m on the ground. rec5-game pitch 88.7 x 59.4 -> 103.6 x
          64.9 m, worst tap 45.2 -> 17.1 px. rec6 104.0 x 68.7 -> 104.7 x
          69.2. Under the old objective the new fits cost less than the
          adopted ones (rec4cal 92.0 against 97.3, rec7 136.9 against
          137.9). rec4 traced benchmark, pre-joint -> adopted -> new: all
          4.5 -> 3.0 -> 3.7 median (90th 16.6 -> 16.3 -> 14.4), halfway
          17.1 -> 8.8 -> 3.6, circle 22.8 -> 1.5 -> 1.0, far touchline 2.5
          -> 2.5 -> 2.0, near touchline 7.0 -> 9.2 -> 9.2, goal lines 0.7
          -> 0.7 -> 0.9, boxes about the same.
          Lens table rebuilt from the new fits: Pixel 11
          747.5 +- 3.4 -> 748.6 +- 1.9 (n=4), Pixel 11 Pro 740.9 +- 5.2 ->
          741.6 +- 2.1 with k1/k2 scatter 0.0155 -> 0.0036 (rec4cal's
          -0.022 was the stalled fit), iPhone 14 Pro 718.5 +- 13.1 ->
          718.7 +- 10.0. f, k1 and k2 still trade off within a fit; half
          the horizontal field of view is what they agree on (per lens
          +- 0.1-0.3 deg across recordings) and `lenses` now records it
          (halfFovDeg) with the k1/k2 scatter (distSd), which the prior
          uses as its sd where it is over 0.01.
          Re-adopted on rec4cal and rec7 and lenses.json rebuilt (later
          on 2026-11-10). The four tapped recordings refitted into
          <rec>/joint/ (rec4cal and rec7 from pre_joint, rec6 on segment
          2; the 2026-11-09 fits kept in <rec>/joint_2026-11-09/), then
          mirror, convert-detect, convert-passa and `adopt <rec> <mirror>
          joint_2026-11-09_files` (the replaced files; pre_joint/ is
          still the stitch). Most of both recordings' video is off this
          disk (rec7 segments 0, 6, 11; rec4cal 2-6), so the panorama was
          drawn from the fit's cached per-phone backgrounds (rec7 segment
          11, rec4cal 12) and pass A carried across like the candidates
          (`convert-passa`: 99.6% of rec7's blobs, 97.5% of rec4cal's;
          the rest fall outside both 4K frames and keep their old
          angles), not redone. The move from the 2026-11-09 fit is small:
          angles 0.09 deg median, 0.14 worst on rec7 (0.10 / 0.32 on
          rec4cal), the same image point on the ground 4 cm median, 0.7 m
          worst (0.20 / 2.7 m, the far corners). Play bench with the
          carried candidates, `goalkick,goalframe,unsure,ball,goalin,
          ballhold,roles,kickoff,peoplesurge`, before -> after: rec4cal
          13/15 both (mean coverage 91 -> 92%), rec7 4/5 both (88 ->
          89%). Fitted taps: rec7 1.8 / 7.6 -> 1.6 / 7.2 px, rec4cal 1.2 /
          3.4 -> 1.4 / 4.9. Not rerun: ballwin on the new geometry (the
          candidates are carried), the rec5 no-stitch path with the new
          lens table (rough cameras take their focal from it), fullgame.
          The shared dataset and the S3 backup still hold the 2026-11-09
          pitch maps, cameras and boxes until `sharedata.py upload
          --annotations-only` and `footagestore.py backup` are run.
          Untapped fits not retried. `adopt` is still not atomic and
          `lenses` still drops recordings it isn't given.
        - In the engine for stitched games (2026-11-19): prepare runs
          `jointfit.py <rec> auto` between the lines-only pitch and the
          goals (step `cameras-joint`), with no taps and the lens table's
          priors, and installs the fit only if it passes a check
          (`auto_reasons`; the thresholds and the four recordings they
          come from are in FINDINGS section 2). Found on the 2026-11-18
          game (rec9; its pitch data is in `footage/bench/rec9`), whose near touchline ran 0.6 m off its paint by the
          camera with both stitch focals ~2% short; the tap refit didn't
          fix it. `<rec>/joint/auto.json` records the verdict and its
          numbers, `joint/auto/` the fit, `joint/stitch/` the replaced
          cameras and pitch. Only before the pitch is first asked about;
          `OSB_JOINT_AUTO=0` leaves it out. Open:
          - rec9 in the cloud (2026-11-19, the first job on Spot, image
            v13): prepare failed in the sync after 6.4 min. OpenCV 5.0's
            stitcher failed an assertion of its own (`type == CV_64FC2
            in function 'gemmImpl'`) on one pair of the per-segment
            mount check, after the calibration itself had stitched 8 of
            8 pairs. The Mac's packaged engine, same OpenCV, synced this
            game three times without it (the frames decode differently).
            `phase0.calibrate` now drops a pair OpenCV fails on, as it
            does one with no stitch.
          - Without taps it needs the lines-only pitch to be right, and
            that isn't repeatable: the same game prepared again from the
            checkout got 107.2 x 78.1 m where the app's prepare got
            101.6 x 59.8 (same pitch code, a slightly different
            background; the start search found the right pitch in one
            run only), and the fit was refused.
          - With taps (same day): after each round of marked points on a
            stitched game, `pitch.py taps` then `jointfit.py <rec> auto
            --taps` (step `cameras-joint-<round>`,
            `joint/auto_taps.json`), from the current cameras and the
            refitted pitch, under the same check plus the points no
            further from the pitch than the refit left them. Taken on
            the 2026-11-18 game as the app left it and, through the
            engine, on the copy whose lines-only pitch was wrong;
            refused on rec4cal and rec8 (FINDINGS section 2). The
            panorama is redrawn from the fit's two phone backgrounds, so
            answers applied with --no-footage get it when an earlier
            step left those in `joint/` (the untapped step does), and
            keep the stitch when it didn't. A game whose pitch is
            already approved is not touched: the 2026-11-18 game itself
            was approved at round 2 in the app while this was built.
          - A game asked about by an earlier engine and not marked again
            keeps its stitch (no untapped fit once questions.json is
            there).
          - rec8: its refused tapped fit says 101.7 x 59.7 m (the
            2026-11-18 field's size) against the adopted map's 113.3 x
            64.5, with the taps at 1.0 / 6.9 px against 11.7 / 70.6.
            Check whether the bench store's rec8 map is 11% long, and
            whether its taps.json is of its current cameras.
          - The size check is against the tap refit, which a stitch that
            is far off has already scaled (rec8's focal is 3.7% long):
            those are refused. With taps, closer points and more paint
            might be let to outweigh the size; one example so far.
          - The check's thresholds come from five recordings. Untapped,
            rec3 is refused for a 2.8% longer pitch; with its taps the
            fit is taken at 1.6% longer, so the longer pitch is likely
            right there.
          - The fitted cameras drop the line fit's per-segment record
            (kept as `stitchLineFit`; `mountMoved` carried over), and
            nothing looks for a moved mount with the new cameras.
          - No render compared across the seam (0.38 -> 0.44 px of paint
            on the fit's segment).
          - Lens table (2026-11-19): rec9's tapped fit added
            (`jointfit.py lenses footage/bench/rec9`): iPhone18,1 f 726.4
            (n=1, so +-3%; its reported field of view gave 720.8 +-8%),
            Pixel 11 748.6 +- 1.9 -> 748.7 +- 1.7 (n=5). `lenses` now
            adds to the table and keeps the fits of recordings it isn't
            given (their folders are off this machine), and reads the
            engine's `joint/auto_taps/` fit where a recording has no
            `joint/cameras.json`. rec9's untapped fit with the new
            table: 748.4 / 724.0 against 747.6 / 724.0, its taps 2.3 /
            5.9 px against 2.1 / 6.1. rec8's Secondary is an iPhone18,1
            too: its refused tapped fit has it at 724.9. The engines
            built before this (Mac app 0.1.14, cloud v12) carry the old
            table. Untapped fits are still not added to the table.
        - Adopted on rec4cal and rec7 (2026-11-09, `jointfit.py adopt`):
          the joint cameras.json, pitch.json, goals, taps (rebuilt in the
          new panorama's degrees), panorama, must-see boxes and pass A
          caches; every ball candidate and role file carried into the new
          angles. The replaced files are in <rec>/pre_joint/ (README; copy
          them back to undo). fullgame/, phases/ and older renders stay in
          the old geometry. footage/bench/rec4cal is unchanged (the
          standard bench baselines). ballwin rerun on the bench clips with
          today's code and each clip's original checkpoint, on both
          geometries (the old one in footage/rec4cal-old, rec7-old, built
          from pre_joint/; rec7 with OSB_JUDGE=judge_v4, as its 2026-11-05
          files were made): best variant rec4cal 11/15 -> 13/15 (mean
          coverage 73 -> 91%), rec7 4/5 both (85 -> 88%, aim at the ball
          64% both); 15/20 -> 17/20. Candidates per clip about the same on
          both geometries (rec7 5303 / 5336), so the geometry doesn't change
          what ballwin finds. (A first rec7 rerun with the standard judge
          gave ~2200 candidates and 0/5 on both geometries; d9634ff blamed
          ballwin's scan plan or Core ML for that, wrongly. ballwin now
          writes the judge into each ball file.)
        - Next: per-segment Secondary rotation (rec7 segments 0-1).
        - Paint in the phones' frames: line_mask's scales were tuned on
          the 0.03 deg panorama; rec5-game's far yellow lines and rec6's
          over-wide white mask (97% of model points "on paint") need a
          look before untapped fits can work.
        - More recordings with taps per phone model (iPhone 14 Pro has two,
          one of them soft).
- [ ] Players-only follow: `processing/spikes/follow.py` renders a 1080p
      virtual camera straight from both 4K sources. Cameras refined at
      1920 px (median error 11 to 4 px at 4K); each pixel comes from one
      phone along a per-frame seam that avoids players, since the phones
      never capture the same instant and blending doubled moving players;
      two-band blend hides the exposure step. Warping and blending run on
      the GPU (`gpu.py`, PyTorch: MPS locally, CUDA in the cloud), NV12 from
      hardware decode to hardware encode; 20 s of video in 64 s on an
      M-series Mac. Crosses segment boundaries since 2026-10-16
      (game_stream, decoder pre-roll).
- [ ] Follow cam aim, judged by eye on 2 minutes of the night game
      (segment 9, 60-180 s; 2026-10-15). Best so far: "A",
      `follow.py ... play goalkick,goalframe,unsure` (hotspot + goal kicks
      + goal in frame + zoom out when unsure): the only version that
      catches every key moment in the clip, but zoomed out at times
      (median 55 deg). Runner-up: `play goalframe`. All tuned on this one
      clip; check another stretch of the game. What each step fixed:
      - Speed-weighted players beat the median of all players (caught a
        quick counter; in play.py's test, ball in a 60 deg view 100% vs
        66%), but an average of 3-6 runners jumps between groups. The
        point the runners converge on did best at 50 deg on a 20 s test
        (78% vs 63-65%) but jumps more (aim error 12 vs 9.7 deg),
        scored against the early tracker only (509c43a); not wired in.
      - Hotspot of running (pooled +-0.5 s, weighted by speed, sticky:
        another spot must be 50% stronger for 0.7 s): followed the attack
        to the left goal; aim jumps > 40 deg/s dropped 435 -> 73 frames.
        Needed linear (not squared) speed weights and 0.5 s position
        smoothing: far-side jitter read as running.
      - Aim only from people inside the lines; spots by a touchline
        occupied >= 10% of the time (bench, subs) are ignored.
      - Lull hold: <= 1 runner for 1 s keeps the aim from just before.
        The background model learns over ~1 min instead of ~10 s, so
        still keepers stay visible longer (only partly: see roles).
      - goalframe: >= 4 players within 20 m of a detected goal while the
        hotspot is elsewhere: frame both and the goal mouth (<= 75 deg).
        Only worked once goals were detected (pitch.py goals): with the
        model's goal lines it framed the wrong place at the right end.
      - goalkick: a lone near-still player in/near a penalty area soon
        after play was at that end: frame taker and group, held as a
        state until 3 players run for 0.5 s (max 12 s). A keeper 50 m away
        is tracked only on and off, so the pattern is judged over +-1 s.
      - unsure: <= 1 runner near the hotspot keeps the view >= 55 deg,
        <= 2 >= 42 deg (a quick clearance leaves the players behind).
      - lead (aim 1 s ahead): no clear gain in this clip.
      - Hotspot weights, on `play goalframe` (2026-10-15): `nowalk`
        (players under 2 m/s weigh nothing) frames tighter (median 30 vs
        36 deg), goalframe fires ~20% less, and the aim moves elsewhere
        for a few seconds (0:29, 0:42, 0:57); `fastboost` (3x the slope
        above 4 m/s) changes almost nothing: fast runners already
        dominated and the switch rule damps them. Neither adopted.
      - ball (`ballclip.py` candidates from the fine-tuned detector at
        10 fps, `ball.py`'s chain, aim at the ball where tracked >= 0.5 s,
        goalframe and lull hold off there): on `play goalframe` it followed
        the attack to the left goal at :44 with the goal mouth in view,
        but the ball was tracked only 39% of the clip (none after 1:34),
        so it missed the 1:55 goal kick. Next: A + ball (the ball replaces
        unsure's widening where it's known), motion candidates and a
        better tracker to fill the gaps.
      Not solved without the ball: a long clearance until players react.
- [ ] Follow-cam evaluation set (2026-10-16): `playeval.py` builds a
      full-resolution panorama at chosen moments; the page in `evalpage/`
      records a reviewed "must-see" box per moment (panorama degrees);
      `playbench.py` plans every variant from cached player detections
      (seconds per clip) and scores it: moments captured (>= 98% of the
      box in view) and view width. 13 reviewed moments on two 2-minute
      clips (segment 9 from 60 s, segment 3 from 225 s, crossing into 4).
      Note the earlier renders' paths were ~0.7 s off the video (decoder
      frame repeat after a seek, fixed in frame_stream), so judgements of
      those renders don't line up with these scores. Results:
      - A (goalkick,goalframe,unsure): 4/13, median width 54 deg. Misses
        are aim, not width: the hotspot stays on the chasing pack while
        a lone runner has the ball, or the shot happens at the goal ahead
        of the pack; a throw-in taker at the bench is filtered out.
      - Hotspot tweaks without the ball (weak, nowalk, allnear, flow,
        lone, goalin, gk2, bigger bandwidth, no lull): none beat 4/13.
      - A + ball (fine-tuned detector + chain, 10 fps): 8/13 at 54 deg.
        A + ball + goalin (goal mouth kept in frame when the hotspot is
        within 30 m of a goal): 9/13, mean coverage 85%, same width:
        the best principled result. + nowalk (2 m/s) reaches 10/13 but
        wider (68 deg) and mostly by accident (a wide goal-kick frame).
      - Still missed: a goal kick where the ball sits in the keeper's
        hands (seg 9, 70 s: tracker loses it, camera lags), a throw-in
        taken from the bench spot by the camera (seg 3, 105 s: the taker
        is 0.1 m outside the line in a loiter cell), and the clip's first
        seconds (seg 3, 2.5 s: a lull at frame 0; not a full-game issue).
      Ball tracking (2026-10-16): the fine-tuned detector finds the match
      ball in 65-72% of clip frames (conf >= 0.1) but ball.py's chain
      keeps 23-39%: tracks fragment (median 1 hit; a 0.3 s gap ends one).
      Tolerating longer gaps raises coverage to 75% but captures fall
      (9 -> 4-6/13): the extra frames follow false tracks. `balljudge.py`,
      a 48 px crop classifier trained on the labels (4 min on mps, 1.5 ms
      per crop), ranks candidates about as well as possible (held-back
      moments: match ball top-1 in 62% with the stock detector's
      suggestions, near the 77% candidate ceiling) but filtering the
      tracker's candidates with it doesn't lift the captures (8/13).
      Motion candidates alone cap at 55%: half the misses are the ball
      merged into a player's blob; the detector finds 92% of those. So
      the production shape is detector in search windows around the
      track (+ periodic full scans), judge to clean candidates, tracker
      over confidence x judge. To tune the tracker itself we need ball
      ground truth along a clip (labels every ~2 s), not 13 play boxes.
      Clip ball labels (2026-10-16, `labelset.py clip`: a both-phone
      moment every 2 s along each clip, 120 moments, reviewed): with
      `balleval.py` the tracker is measured directly. Found at labelled
      moments, seg 9 / seg 3: as it was 32% / 26% (wrong 9 / 12); with
      the static filter at 30 s (at 4 s the ball placed for a goal kick
      was removed as a spare: 12 -> 18/37 on seg 9 alone, 6027fc8), a
      2-hit minimum, judge >= 0.3 and a 0.6 s gap: 54% / 62% (wrong 1 /
      8; with a looser tolerance 57% / 66%, wrong 0 / 4). Now the
      defaults. Label provenance: both clip sets were pre-marked by
      Claude from the detector and judge, then reviewed (on seg 9 the
      review moved 17 of 31 ball marks by 20-110 px, removed 2 and added
      13; unverified). 20 of seg 9's 118 frame labels and 33 of seg 3's
      102 still carry `draftBy: claude` (unedited drafts, mostly where
      the ball was too small to be sure), so the clip scores lean on the
      detector's own view in those frames. Still unmeasured on the
      labels: ball.py's body filter (BODY_FRAC 0.8, candidates in the top
      80% of a person's box dropped), though half of motion's misses are
      a ball against a player. Of the remaining misses about
      half have no detector candidate near the ball at all, the rest are
      balls on the near touchline just outside the pitch margin, in a
      player's hands (the judge scores those ~0), or in tracks the chain
      didn't pick. Also fixed: ballclip.py only read the first segment
      file, so seg 3's candidates stopped at 1:00; with the full clip
      A + ball + goalin captures 10/13 play boxes with the old tracker
      settings (mean coverage 93%), and 8/13 (90%) with the label-tuned
      ones (the seg 3 throw-in at 105 s 100 -> 37%: the judge rejects a
      ball in the thrower's hands; unverified). The trade was accepted
      because the labels measure the tracker directly and 13 boxes
      don't; round two below recovered the boxes.
      Search-window detector (`ballwin.py`, 2026-10-16): an online track
      on the pitch, a native 640 px window plus a 2x zoom window for
      small balls in each phone, full scans every 2 s or when lost. Same
      recall as full scans within a few points (seg 9 49% vs 54%, seg 3
      58% vs 58% with a 3 m pitch margin, now the default) at ~6-8x
      fewer tiles: 6.5 min for 2 min of 4K on the Mac instead of 30.
      Ceiling check: a usable candidate from either detector exists at
      only 24/37 and 32/53 labelled moments (~62%); the tracker reaches
      49-58%. The gap is detection: 27 of 34 no-candidate moments are
      balls under 8 px, 43-100+ m away; ~8 are judge false negatives
      (ball in hands, at the keeper, against a fence). Retraining the
      judge with the clip labels (train on one clip + the random set,
      test on the other) raises its crop AP on the held-out clip to
      0.92-0.96 but leaves the tracker's found-rate unchanged (seg 3
      55% vs 58%, seg 9 46-49% vs 49%): not the lever.
      Ball witnesses from other motion (2026-10-16/17, scored on the
      clip labels; `witness.py`, `flowcands.py`, `facing.py`):
      - Keeper bearings (the keeper stands on the ball-goal line): the
        "keeper" from pass A is a defender 14-17 m out, because a still
        keeper is absorbed into the background model; bearing errors
        11-52 deg median, the point 40-46 m off. Needs a real person
        detector; as a gate it only hurt the tracker.
      - Motion candidates (double difference over three frames, size and
        consistent step, judged): 264 blobs/frame before the judge, 0.6
        after; alone 11-19% found with 16 wrong; in union with the
        window detector 1-3 more moments have a candidate but the
        tracker does worse (43% vs 49%, 34% vs 58%): the extra blobs
        make wrong tracks. Differencing doesn't reach the 5 px far balls
        either; 54 min per clip on the Mac.
      - Net ripple (share of the goal mouth that changed per frame):
        the left goal flags the shot at 0:45-0:50 and the goalmouth
        scramble at 1:30; specific (1 of 23 far moments) but only fires
        when the ball reaches the net (2 of 8 and 3 of 18 near-goal
        moments). The far goal's region is too small at this resolution
        (noise: active at half the far-away moments). Useful as a
        shot/goal event for the follow cam's near goal, not as a ball
        position.
      - Facing direction (COCO keypoints on each tracked player, a ray
        from the shoulders and nose; facing found for ~75% of players):
        single rays within 30 deg of the ball 37-41% of the time (random
        17%), median 38-45 deg off; the best combination (a vote over
        rays) lands a median 28 m from the ball, within 8 m at 5/37 and
        9/53 moments. A weak prior only at this player size.
      None of the four moves the tracker's found-rate; the limit stays
      the detector's reach on tiny far balls.
      Follow cam, round two (2026-10-17, play boxes): the zoom floor
      raised from 30 to 50 deg (a 1080p view narrower than ~55 deg
      upsamples the 4K source: ~26 px/deg at a phone's centre, 65 deg
      for pixel-for-pixel), ballwin.py's candidates as the ball source,
      and "ballhold" (in a lull, stay on the ball seen in the last 2 s,
      with the players around it; the stillness test dropped) take
      "A + ball + goalin" from 8-10/13 to 11/13 captured at a 64 deg
      median width, mean coverage 98%. Misses: the seg 9 goal kick
      (76%: the ball in the keeper's hands, the camera lags) and seg 3's
      first seconds (95%). "netevent" (keep a goal in frame for 2-3 s
      after its net moved) is implemented but costs a box on seg 3 (a
      side-netting hit at 0:50 pulls the view off the dribble at 0:54):
      off by default.
      The view never crosses the canvas's left/right edge: it stops there
      and zooms in instead (EDGE_MARGIN_DEG 2, floor EDGE_MIN_HFOV 40).
      MIN_HFOV, SMOOTH_S, MAX_PAN_DEG_S and BALL_HOLD_S 2-6 were all
      neutral at 11/13 then.
      Ball stage cheaper (2026-10-17; transcript figures, no log kept):
      every other frame (5 fps) finds 16/37 and 30/53 against 18/37 and
      31/53, play boxes 10/13 against 11 (the 1:45 throw-in lost); full
      scans every 4 s (1 s when lost) instead of 2 s: seg 9 15/37 (41%
      vs 49%) at 4.6 tiles per frame. Neither adopted.
      Multi-frame heatmap detectors (2026-10-18, `ballheat.py`, scored
      per labelled frame on both phones: a candidate within 12 px or 1.5
      ball diameters of the label): WASB and TrackNetV2 with their
      authors' football weights (ISSIA-CNR: static 1080p cameras on a
      pitch, trained at 512x288), TrackNetV3 with its badminton weights,
      each run on 512x288 tiles of the 4K frame at native, 2x and 4x
      downscale (64 tiles per frame, ~5 s per frame per model on the
      Mac, unoptimised). The fine-tuned RF-DETR (ballclip.py full scans)
      at the same frames: seg 9 13/48 (27%; 44 of the 48 balls are under
      8 px) at 1.0 candidate per frame, seg 3 35/58 (60%) at 0.9. Raw,
      WASB finds more only with far more clutter (seg 9 23/48 at 70 per
      frame, seg 3 42/58 at 108; at <= 1 per frame it is below RF-DETR).
      With balljudge.py over its blobs (score >= 0.05, judge >= 0.3)
      WASB alone matches RF-DETR, 14/48 at 1.4 per frame and 35/58 at
      1.7, and the two are complementary: their union finds 21/48 (44%)
      and 45/58 (78%). Raw WASB at a low threshold finds nearly every
      ball of 8 px or more (seg 3: 23/25 vs RF-DETR's 15/25). TrackNetV2
      is a little behind WASB (union 44/58), TrackNetV3 far behind with
      10x the clutter. By scale, the far balls come from the 2x and 4x
      tiles, hardly from the native ones.
      Found on the way: labelset.py's images are 0.2-0.9 s later than
      their stored time. phase0.frames_at returns the first frame the
      decoder yields after a seek, up to a keyframe interval late: seg 9
      main +0.38 s, secondary +0.66; seg 3 main +0.86, secondary +0.17
      (ballheat.py measures it per frame by matching the image). Read at
      the nominal time RF-DETR's recall looks like 17% / 38% instead of
      27% / 60%.
      Label times fixed (2026-10-18): the measured offset is stored per
      frame in items.json ("dtS"; `ballheat.py <set> dt` writes it) and
      balleval.py reads the tracker at clipT + dtS of the phone whose
      image was labelled (the two phones of a moment differ; OSB_NOMINAL=1
      gives the old comparison). Same tracker and candidates, nominal ->
      label time, found / wrong / missed: seg 9 win 18/37, 4, 15 ->
      17/37, 1, 19; full scans 18/37, 1, 18 -> 17/37, 0, 20; seg 3 win
      31/53, 8, 14 -> 35/53, 1, 17; full scans 33/53, 8, 12 -> 37/53, 2,
      14. Most of the "wrong" were the clock: with `win` candidates the
      tracker is at 46% / 66% found with 1 wrong on each clip, and the
      rest are gaps (no estimate), not false tracks. labelset.py now
      grabs frames with a 1.5 s preroll (phase0.frame_at: the frame at t
      is identical with a 1 s and a 2 s preroll, and frame_at(t + dtS)
      reproduces the old label images to JPEG noise), so new sets carry
      dtS 0. The random set (labels/) is unaffected: its labels sit on
      its images and nothing reads its times except motion.py, which
      seeks the same way and lands on the same frame. Also fixed: an
      empty OSB_BALL_TAG matched `.both.json` by glob order in balleval.py
      and ballheat.py (the 2026-10-16 full-scan figures predate that file).
      WASB in ballwin.py (2026-10-25, `OSB_WIN_WASB=1`): the clip decoded
      at 30 fps so each 10 fps frame has its neighbours; WASB in fp16 with
      the crop, downscale and normalisation on the GPU (21 ms per tile on
      the Mac against ~80 ms in ballheat.py; same top peaks within a few
      px) on the 2x and 4x tiles in every full scan and one window around
      the prediction (2x below ZOOM_BELOW_PX, else 4x); peaks above 0.05
      (at most 30 per phone) not on an RF-DETR box become candidates,
      conf = the peak, judged inline. Ball stage ~1.5-1.7x (30 s of rec4:
      3.1 -> 5.3 min; WASB itself 30-40% of a run, the rest the 30 fps
      decode). Baselines (`base`) re-run with the same code for rec3
      seg0-0 and seg0-600, whose `win` files predated 2026-10-19; that
      alone moved rec3's play boxes 20 -> 18/26 (6:30 and 7:22 lost).
      Tracker on the clip labels: seg 3 39 -> 43/53 found (wrong 2 -> 1),
      seg 9 18 -> 19/37 (wrong 2 -> 1). Play boxes (peoplesurge default):
      rec3 18 -> 16/26 (gains 7:22; loses 22:36 100 -> 90%, seg 3 2.5 s
      100 -> 90% and 105 s 100 -> 47%), rec4 9 -> 10/15 (gains 18:27 0 -> 100%; 28:04 29 -> 0%), so
      27 -> 26/41. At the lost seg 3 moments the two paths agree within
      ~1 m (WASB has a 1 s gap at 103-104 s, a short bridge at 3 s): the
      change is in the framing, and the bench moves by +-2 on a candidate
      rerun alone. A better ball track, no play-box gain yet: off by
      default: fullgame.py doesn't set OSB_WIN_WASB (exporting it would
      reach ballwin.py, but the output keeps the `.win` name and chunks
      whose `.win.json` exists are skipped, so move those first). Also:
      ballwin.py exits without writing when no frame was decoded (the
      segment files not on disk), instead of an empty candidate file.
      Next: keep WASB candidates out of the raw-candidate rules
      (kick-off, far-ball goal-kick veto, which read conf >= 0.3 of any
      source), and calibrate their conf against RF-DETR's in the path's
      node cost.
      WASB fine-tuned with the background (2026-10-27, `heattrain.py`):
      a median of 25 frames per segment and phone (the empty pitch, 2x
      downscale) as a fourth input frame, its first-layer weights zero
      at the start (so the stock model exactly); trained 3000 steps at
      batch 8 (0.8 s a step on the Mac; batch 16 needs ~22 GB and swaps)
      on 512x288 crops at 1.6-4.5x from 4K, half around a ball, WASB's
      disk target and weighted BCE. Data: the clip sets and the random
      set's frames whose segments were on disk (163 of 408; the S3
      sign-in had expired), 347 frames, 6 GB. Held out per clip (the
      other clip and the random set minus 20 s around it), full scans
      at 2x/4x: seg 3 at ~1.6 peaks a frame 19% -> 62% of in-play balls
      (stock at >= 0.3, tuned at >= 0.5), judged best 40% -> 67%; seg 9
      17% -> 38%, judged 19% -> 38%. Through ballwin.py and the path it
      does not carry over: the tracker found 62/90 with stock WASB and
      61/90 tuned (both with WASB not steering the online track, so
      the RF-DETR candidates are the same in 1135-1197 of 1200 frames).
      Why: of the tuned run's 29 misses, 13 have no candidate within 2
      frames, mostly 50-100+ m out, because WASB looks only in the
      window around RF-DETR's track between full scans; scanning every
      frame (OSB_WASB_EVERY, 32 tiles, +28 min per 2-minute clip) cuts
      those to 10 but the path then skips usable candidates at 12 and
      found falls to 52/90 (wrong 9): with more candidates the linker,
      tuned on RF-DETR's confidences, picks wrong. Letting confident
      tuned peaks pass the judge is worse (seg 9 9/37). Found on the
      way: drop_jumps kept a 0.8 s blip 4 m nearer the players over a
      29 s run of the match ball; now the players decide only when one
      run is >= 10 m (JUMP_PLAY_MARGIN_M) farther from them, else the
      shorter run goes (base and stock-WASB scores unchanged, play
      boxes 27/41 unchanged moment by moment, 20:27 kept). Also:
      ballwin.py's WASB no longer steers the online track by default
      (OSB_WASB_STEER=1 for the old behaviour); OSB_WASB_CKPT loads a
      tuned model, OSB_WASB_MIN (0.3 for a tuned one) its threshold.
      Next: the linker, not the detector. Score each candidate as a
      probability of the ball from (source, conf, judge, size) fitted
      on the labels, use that in the path's node cost, and re-tune the
      path costs with dense candidates (every-frame WASB); then the
      remaining random-set segments (`aws sso login --profile sbv`)
      and pseudo-labels from long confident runs.
      Linker fixes (2026-10-28, `ballpath.py`, `ball.py`): a learned
      P(ball) per candidate has nothing to learn from yet: at the
      labelled moments almost every candidate the path sees is the
      ball (a handful of negatives in 90 moments). The misses instead
      fall in three groups, each fixed in the linker. (1) The match
      ball beyond the 3 m pitch margin: far balls whose depth is
      metres out and balls just over a line, with judged candidates
      thrown away (6 moments); PITCH_MARGIN_M 3 -> 10. (2) A ball at
      rest (goal-kick spot, free kick) the detector loses for just
      over SKIP_MAX: a candidate may now follow one within REST_M (2 m)
      up to REST_SKIP_S (2 s) earlier, bridged. (3) Widening the margin
      let one run stray onto an off-pitch ball at its end; drop_jumps
      then dropped the next 9.6 s run of the match ball as the shorter
      "second ball". Two runs both >= JUMP_KEEP_S (5 s) are now both
      kept, but only when distance from the players cannot tell them
      apart (rec4's spare ball at 20:27, 50 m from play against 23 m,
      is still dropped; keeping all long runs cost that box). Tracker
      found, seg 3 + seg 9: base 57 -> 66/90 (wrong 4 -> 5), stock WASB
      62 -> 70 (2 -> 3), tuned WASB 61 -> 69 (3 -> 3). Play boxes 29/41
      before and after (the same moments; today's base bench reads 29,
      not the 27 of earlier runs). Path costs (NONE_COST, GAP_PENALTY,
      BRIDGE_S, MIN_JUDGE) re-swept on top: +-1-2 each way, within the
      noise of 90 labels, left as they were. WASB's linker gap is
      closed (70 vs 66 base), but it still does not move the play
      boxes; the remaining misses are mostly moments with no candidate
      at all (50-100+ m) and fast balls seen every few frames.
      Far balls and scan rate (2026-10-28/29, `ballwin.py`, scored on
      seg 3 + seg 9's 90 labels). On the labelled frames themselves a
      native full scan finds 38 of the 77 balls under 8 px (49%), a 2x
      pass over the far band 43, and any method, a 2x window right on the
      ball included, 44: close to this detector's single-frame limit.
      2x far band (OSB_FAR_ZOOM=lost|full, off by default: the 320 px
      crops covering the on-pitch pixels where the ball would be under
      ZOOM_BELOW_PX): found 66 -> 67/90 either way, ball stage ~30%
      slower. Scanning more often while lost (OSB_LOST_SCAN_S, found /
      wrong): 0.5 s 66/5, 0.3 s 66/5, 0.2 s 70/3, 0.2 s + far band 70/4.
      0.2 s costs 13-29% more time per clip (rec3's three 10-minute bench
      clips 164.5 -> 192.4 min, +17%). Play boxes on rec3 with fresh
      candidates (the old `.win` files give 20/26): 0.5 s 18/26, 0.2 s
      19/26. The two boxes lost (6:30, 7:22) were tracked densely in
      the fresh candidates and then removed by ball.static_spots: span
      and hit count ignored gaps, so the match ball crossing the same
      spot twice 30 s apart was a "static" ball (190 spots in rec3 0-10
      min at 0.5 s, 73 in the old files). Fixed: a spot is static only
      when a run of sightings with no break over STATIC_GAP_S (10 s)
      meets the span and hit minimums (spots 190 -> 24, 73 -> 22).
      Found / wrong with the fix: old `.win` 66 -> 68/90, 3; 0.5 s
      66 -> 68, 3; 0.2 s 70 -> 71, 3 -> 5. Play boxes: old `.win` 29/41
      unchanged; rec3 0.5 s 18 -> 20/26, 0.2 s 19 -> 20/26 (coverage
      88% -> 90%); rec4cal 0.5 s 9/15, box for box the old files' score,
      0.2 s 10/15 (gains 18:27 0 -> 100%; 28:04 24 -> 14%, 16:37 95 ->
      90%; coverage 68% -> 74%), so 29 -> 30/41. On rec4cal 0.2 s costs
      more: 63.5 -> 87.9 and 69.3 -> 94.2 min per 10-minute clip (+36-
      38%; twice the full scans, the ball is lost more at night).
      0.5 s stays the default for now: 0.2 s buys one box and a label
      or two for 17-38% more ball-stage time, and the far band nothing.
      Orange ball (2026-10-29/30): rec5's match ball is orange, and the
      judge, trained on rec3's white ball, rejected it (5% of frames
      judged ball, path 7% of rec5 0-10 min when rescored with today's
      ball.py; the render itself aimed at the ball 3% of the time). On-
      pitch candidates in 26% of rec5's frames against 52-59% on rec4cal
      (conf >= 0.7: 7% vs 23-29%); 300 confident candidates the judge
      scored < 0.1 were crisp crops of the orange ball. Rescored without
      the judge the path covered 43% of the 10 minutes (unverified): the
      judge was the main block. 98 labels on rec5's Pixel
      (labelset.py ball mode; 71 ball) went into a detector trained on
      rec3 + rec5 (rec5 x3, ballmerge.py; 275 white boxes, 54 orange) and
      a judge on rec3's crops + rec5's (x3, `balljudge.py merge`). rec5
      path 7% -> 34% (old detector + new judge 25%; 29/32 sampled path
      frames on the real ball). White-ball games: rec4cal play boxes
      9/15 for every combination (aim at the ball 39/25% -> 37/22%, new
      judge alone 42/27%); rec3 boxes 20 -> 20/26, balleval 68 -> 67/90
      found, wrong 5 -> 6 (today's base reads 5, not 3; new judge alone
      21/26 but seg9 23 -> 19). The pair is the standard for every game
      since 2026-10-30 (footage/models/). Next: a second orange-ball
      game, and more varied labels so one model gains on both.
      Daylight (2026-10-31/11-01): rec6, the first daylight game, gave
      100 random moments labelled on both phones (196 frames, 83 ball
      boxes). Detector and judge retrained on rec3 + rec5 x3 + rec6 x2
      (balltrain_v3, judge_v3; effective mAP 0.351, judge valid AP
      0.910). Against the rec5 pair: rec6 0-10 min path 30% -> 52%
      (30-31/32 sampled path frames on the real ball; some labelled
      moments fall in those 10 minutes), rec5 39% -> 39%, rec4cal play
      boxes 9 -> 10/15 (aim 37/22% -> 36/19%), rec3 boxes 20 -> 20/26,
      balleval 67 -> 63/90 found, wrong 6 -> 3. The new detector with
      the old judge was worse (rec6 29%, rec3 58/90), so they go
      together. Standard since 2026-11-01 (footage/models/). rec3 seg3
      lost 4 found (46 -> 42/53): watch white-ball games. judge_v3's
      effective mix was rec3 x4, rec5 x9, rec6 x2 (the merge bug below).
      Judge with the expected ball size (2026-11-01): the pitch map's
      expected ball diameter at the candidate as an extra judge input,
      trained with the same seed and weights as without it. Found on the
      way: `balljudge.py merge` read rec5-game's crops.npz, itself a
      merge, so the standard judge_v3 trained on rec3 x4, rec5 x9, rec6
      x2, with duplicates across valid/test (fixed in 95eeac3:
      crops_<rec>.npz). v3 / fixed mix (v3b) / fixed + size (v3d): rec6
      path 52 / 49 / 48%, rec5 39 / 41 / 40%, rec4cal boxes 10/15 each
      (aim 36/19, 30/18, 40/21%), rec3 boxes 20 / 20 / 21/26, found 63 /
      65 / 65 of 90 (wrong 3 / 2 / 4); held-out clip AP 0.915 / 0.915 /
      0.936 (`footage/benchscan/judge_dist.log`). No clear gain: the size
      input was dropped, the merge fix kept, judge_v3 stays the standard.
      Yellow ball (2026-11-05, rec7: white vs yellow kits, yellow match
      ball, night): the first render aimed at the ball in 0-1% of each
      10-minute piece, and 0/5 reviewed play boxes on piece 2 (set
      seg0-1484). The detector finds the yellow ball (conf 0.7-0.86); the
      judge, which had never seen one, scores it 0 (752 of 805 on-pitch
      candidates at 0). 119 frames labelled on both phones (labels_seg6:
      seg 6, 100-220 s; 72 balls) and a judge_v4 trained on rec3 + rec5 x3
      + rec6 x2 + rec7 x4 (valid AP 0.896, held-out clip 0.92). Confident
      candidates passing the judge: 0-5% -> 55-57%. Piece 2 (contains the
      labelled clip, so not independent): aim at the ball 1% -> 64%, play
      boxes 0/5 -> 4/5 (unverified; the miss, 3:21, is a lost track).
      Re-rendered with OSB_JUDGE=judge_v4 from piece 2: aim 40, 28, 43,
      48, 63, 46, 61% on pieces 3-9. Benched against judge_v3 on the
      same saved candidates (2026-11-09): rec3
      play bench even (A+ball 17/26 both; A+ball+hold+nowalk 20 -> 21,
      but play 3 drops 90% -> 0-33% in every ball variant); rec3
      balleval seg3 found 42 -> 41/53, seg9 21 -> 16/37 with wrong
      1 -> 4; rec4cal play bench the same (best 11/15 both); ball path
      share rec5 39 -> 40%, rec6 52 -> 45%; rec7 engine chunks
      1200 / 3000 / 4800: 1 / 0 / 0% -> 47 / 17 / 40%. So it fixes the
      yellow ball but costs on rec3 seg9 and rec6: not the standard yet.
      Each new ball colour has so far needed its own labels.
      Offline path tracker (2026-10-19, `ballpath.py`; the default
      in balleval.py and follow.py, OSB_BALL_CHAIN=1 for the chain): the clip is on disk
      before tracking runs, so instead of ball.py's greedy online chain
      (tracks die after 0.6 s, median one hit) the match ball is one
      minimum-cost path (Viterbi) through the same filtered candidates:
      a node per candidate at -log(conf x judge), a "no ball" node at 2
      per frame, edges to a candidate up to 10 frames back (a skipped
      frame costs the same as "no ball" but needs no gap penalty),
      entering or leaving "no ball" 2. Motion between candidates of one
      phone is angular in that phone's view (linear, 2 deg per frame
      costs 1, steep beyond 8): on the pitch plane a ball in the air
      runs out and back along the camera's ray at 5-14 m per frame, and
      any metric cost rejected the long clearance at seg 9 0:06-0:08;
      between phones it is metric (2 m per frame) plus 1. Under a
      second per clip. Found / wrong, same candidates and filters, the
      chain at this commit -> the path: seg 9 full scans 16/37, 0 ->
      21/37 (57%), 2; win 14/37, 0 -> 18/37 (49%), 2; seg 3 full 36/53,
      2 -> 38/53 (72%), 2; win 36/53, 1 -> 39/53 (74%), 4; coverage
      31/28/70/66% -> 44/40/70/72%. Two of the wrongs on each clip are
      7-8 m from a label 45-58 m away (hit radius 5-6 m). Sweeps: found
      is flat over no-ball cost 2-3, gap penalty 1-3, motion scale 2-3
      deg and skip reach 10-30 frames (only wrong moves, 2-6); a no-ball
      cost of 1 drops short confident runs (the clip's opening track),
      0.75 drops everything; consecutive-only edges collapse to 5/37;
      interpolating the skipped frames (as ball.py's 1 s bridge) is
      worth 6-11 moments; a near-player bonus, a stillness charge and a
      backward smoothing of the positions change nothing. Holding a
      run's end position 0.5 s into the frames around it (HOLD_S) lifts
      found to 24/37, 23/37, 41/53, 39/53 at 3-5 wrong, but that is a
      stale estimate follow.py already supplies itself (ballhold), so
      it is off. Ceiling on the filtered candidates: one within the hit
      radius at the labelled frame exists at 15/37 and 31-32/53
      moments, within +-0.5 s at 27-28 and 41-42; the path's misses are
      9/37 and 10/53 moments with no candidate within +-0.5 s, plus 3-8
      with a lone candidate 1-5 frames off. The remaining gap is
      detection. Play boxes, same run, chain -> path (ballwin
      candidates): A2 11/13 -> 9/13, A2 + roles + kickoff 12/13 ->
      10/13, mean coverage 98-100% -> 96-97%, median width 61-63 deg
      either way; the path aims at the ball in 39% / 70% of the clips
      against 27% / 65%. The two lost boxes are both on seg 9: 1:57
      (67%): the path tracks a slow ball in the left corner at
      1:54-1:56 (judge 1.0 on the secondary phone, 25 m from the goal,
      which the chain never links), and the goalkick rule's far-ball
      stop (GK_BALL_FAR_M) ends the keeper's framing a second before
      the kick; and 0:13 (95%): identical targets, a slightly
      different smoothed camera. So at first the chain stayed the
      default and the path sat behind a flag. Reviewed on the side-by-side render (2026-10-19): the
      path's camera is right at 1:54-1:57, the ball is in the corner
      and a keeper framing need not hold, so the 1:57 box was removed
      from the seg 9 set (12 moments now), and the 0:13 box was redrawn
      to the clearance itself (its old left edge held two bystanders
      the path's camera clipped at 95%). On 12: chain and path both
      11/12, mean coverage 100%, missing only the seg 3 opening (95%);
      the path is narrower at the captures (55 vs 60 deg median) and
      aims at the ball in 39% / 70% of the clips against 27% / 65%. So
      the path is now the default ball linker in follow.py and
      balleval.py (OSB_BALL_CHAIN=1 gives the chain back); ball.py's
      filters and ballwin.py's online track stay as they are (the
      search windows need the online prediction). Still open: the
      goal-kick far-ball stop (GK_BALL_FAR_M) treats a slow ball in the
      keeper's corner as play elsewhere; stopping only on a ball moving
      away would be truer, but no box measures it now.
- [ ] Teams from kit colour (`teams.py`, 2026-10-17): RF-DETR people on
      the clip label sets, torso patches white-balanced against the turf
      beside the player, colour features, a Gaussian mixture of 8. The
      kits come out clean on both sets (blue; solid green; green/white
      stripes; pink referee + pink keeper together; yellow keeper), the
      rest are grass-dominated far torsos, skin and bench. Sides by
      headcount (the two-way split of the kit components with the most
      equal numbers moment by moment; kit components are those with
      >= 2.5 on-pitch people per moment, saturated and tight in chroma):
      seg 9 gives blue vs green + stripes with a 44% margin, which is the
      right answer (the stripes are the green team's second kit). The
      "kit component" criteria are thresholds tuned by eye on one game.
      Wired in (`roles.py` + follow.py "roles"): people along a clip at
      half resolution with side / keeper / referee (keeper vs referee by
      goal-area position; a far, small, saturated person in a goal area
      counts as the keeper). Referees are dropped before tracking; a
      keeper in their area with the ball triggers the goal-kick framing.
      Play boxes 11/13 -> 12/13 (the seg 9 goal kick); keepers seen in
      85-99% of frames. ~12 min per 2 min clip on the Mac (another
      ~6 h on a full game; the stage could share ballwin.py's decode).
      Kick-offs ("kickoff", 2026-10-18): the ball parked at the centre
      spot for 3 s with hardly anyone running, and with roles both sides
      nearly in their own halves, holds the centre circle until play has
      moved off it. The sides alone were not enough: at the first
      kick-off (1:09) the stragglers were still crossing while the ball
      had sat at the centre since 0:18. Fires at 0:46-1:10, 8:54-9:05
      and 50:01-50:12 (the second-half kick-off), not at the ball's
      brief stops at 4:12 and 34:24. Whether 8:54 follows a goal is
      unconfirmed. A keeper alone is no longer a goal kick (they are at
      every kick-off), and no goal kick is framed within 8 s of one.
      Next: the close-pairs rule as a second vote, team as a matching
      cost in the player tracker, keeper bearings as a ball witness with
      the real keeper. When the margin is small, ask once in the app.
      Other games: automatic sides failed on every one since. rec4
      (2026-10-22, red vs white): the split picked two shades of red as
      the two sides, since the saturation floor drops white kits; set by
      eye in `teams/seg9/sides.json` (red vs white, the teal keeper in
      with white, yellow referee). The warm-up chunk's roles are
      lopsided (training gear, not kits). rec5 (2026-10-29, blue vs
      white, soft iPhone half): one kit component (white under the
      saturation floor), "fewer than two kit components"; set by eye.
      Over 10 min roles gave white ~2x blue, so the white group also
      takes subs and spectators. rec7 (2026-11-05, white vs yellow): with
      5 components the two kits merged (white reads yellowish under
      floodlights); with 8, kits [0] and [2] at 10.6 vs 5.8 a moment,
      still wrong by eye; set by hand (A white [0,7], B yellow [1,2],
      keeper/referee [5,6]); on unseen footage (segment 10) white still
      runs low. roles.py now runs without goals.json (goal-line
      centres). The kit-component thresholds need more than one game.
      The app no longer asks (2026-11-12): the engine
      runs on teams.py's own sides, right on rec3 only. On a game like
      rec4 or rec7 that means no keeper/referee group (the referee is
      followed as a player) and sides that fail the kick-off rule's
      own-halves test; with one kit component (rec5) side B is empty
      and that test is skipped. Getting white kits and the two-shade
      split right is now the only way to better roles.
- [ ] Camera-log review of the second full render (2026-10-18/19,
      `camlog.txt`: one line per change of the rule driving the camera):
      - 25:05 framed a goal kick at the right end during open play at
        the left (the keeper alone + "play near that goal 11 s ago",
        the goal at 24:54). Fixed: a confident raw ball candidate far
        from a goal, with none near it, vetoes a goal kick there (the
        chain often fails to link those candidates). A lull-based guard
        was tried first: no help, and it cost a play box.
      - 54:32 and 54:41 followed the two spare balls by the bench (just
        inside the 3 m pitch margin, seen only when a scan passed, so
        the static filter missed them). Fixed: in loiter cells a ball
        still for 8 s with 3 sightings is static; elsewhere 10 sightings
        over 30 s regardless of gaps. Excluding loiter cells outright
        lost the throw-in box (the thrower stands in one).
      - ballwin.py's online track accepted a 22 m jump, got a 33 m/s
        velocity and flew off the pitch, refusing good candidates for
        1.4 s; in the full run its windows sat on the bench ball for 7 s.
        Fixed: velocity capped (20 m/s), decayed while unseen, prediction
        kept on the pitch, big jumps need conf >= 0.6. Clip recall a wash
        (seg 9 46 -> 38%, seg 3 66 -> 68%), 25:04-25:26 now tracked.
      - 53:42 (a long ball ahead of the players) and 54:02 (a lull hold
        after the keeper gathered) were correct.
      Follow-up: restart_taker flashes 95 deg wide for 0.4-2 s in short
      lulls (54:27-54:50); gate it like the goal kick (far-ball veto,
      minimum lull length). Done differently on 2026-10-23: the taker
      must be where play just was (rec4 follow cam item below). The
      ball-stage changes mean a full re-render
      needs the ball candidates regenerated (~45 min per 10 min chunk).
- [ ] Play boxes, round three (2026-10-19): 13 more reviewed moments
      from the first 23 minutes (sets seg0-0, seg0-600, seg0-1200; the
      page now lists game time for sets that start at the game's start),
      25 in all. The default (A2 + roles + kickoff) captures 19/25,
      players-only 11/25. Of the six misses, four had the ball detected
      but unused: a throw-in (10:02, in hands for 4.5 s, judge 0), two
      single-frame sightings (14:05, 19:36), one short run; two (7:34,
      7:51, the left penalty area 51 m away) have no candidate at all.
      Halving ballpath.py's gap penalty (2 -> 1) lets isolated sure
      sightings join the path: 20/25, and on the ball labels the same
      found-rate with fewer wrong (seg 3: 4 -> 2). Adopted. Tried and
      not adopted: a longer ballhold (5-8 s: loses two boxes to stale
      holds), no judge filter (loses a box and 11 points of recall),
      the path's no-ball cost 1.5 (loses a box).
      Player-movement heuristics (off by default): "surge" (>= 60% of
      >= 4 running players heading the same way along the pitch: aim
      5 m ahead of the frontmost) fires in 19% of frames but moves the
      smoothed aim only 4.5 deg at the median (the hotspot's running
      pool already sits near the front); neutral on the boxes with the
      ball (20/25), +3 without it (14/25 vs 11). Stricter agreement or
      a 10 m lead: no change. Reframed to show the SURGE_FRONT_N
      forward-most non-keeper players plus 5 m ahead (2026-10-19): with
      the ball 19/25 at N = 3 or 5 (the surge view pulls off boxes the
      ball rule had, 19:36 to 76-81%) and 20/25 at N = 7; players only
      14/25 either way (vs 13 with roles alone). A modest fallback where
      the ball isn't tracked, never a gain on top of it; off by default. "sideline" (hotspot within 10 m of the
      near touchline and 25 m of a goal line: frame everyone in that
      corner, padded) fires in 0.6% of frames, since the hotspot drifts
      to the pack even when play is on the touchline; neutral on every
      box, and a wider zone (18 / 40 m) costs coverage at 14:05. The
      trigger would have to come from the ball or the thrower (roles),
      not the hotspot.
      Open at 10:02: the throw-in sits in a judge-rejected gap; a judge
      that accepts a ball in hands, or a thrower rule from roles (a
      player on the touchline with a ball candidate overhead).
      7:22 added (2026-10-20, a counter down the near-left wing): captured
      by the ball rule (two confident sightings 1.5 s apart, bridged by the
      path), 21/26. Surge would also have fired there (10-16 runners,
      82-94% heading left) but the ball was 5-10 m ahead of the front
      five. Surge can't fire at 7:34: only 0-4 players run around it (a
      set piece), but the five forward-most stand at the left goal line,
      x -49..-34, 40 m beyond the hotspot: a positional trigger (the
      forward-most players bunched far from the hotspot) would target
      7:34 and 7:51. Not built.
- [ ] rec4 follow cam (2026-10-22/23; must-see boxes drawn by the user:
      10:00-20:00 six moments, 20:00-30:00 nine; TESTING-PROCESSING.md
      section 2). Pitch and cameras for this game are in the lens and
      pitch-map items.
      - First run (first camera model, rec3's detector and judge): 0/6
        at 10:00-20:00 (unverified); ball stage 62-68 min per 10-minute
        chunk (rec3 42-58). Re-planned with the corrected cameras, the
        h26 pitch and fitted goals: 3/6 (16:54's false goal kick gone:
        off-pitch people by the near touchline had counted as on the
        pitch).
      - The rec3-trained detector loses the ball for 4.5-6 s at a time
        before 16:37 and 17:11; the judge rejects nearly every candidate
        (1 in 30 above 0.5); a spare ball sits by the far touchline.
      - Pass A's motion tracks see 7-12 of the 24-29 people roles.py
        detects; at 17:11 three players breaking toward the right goal
        are untracked. roles.py runs at half resolution: far-touchline
        players are ~20 px tall, 161 detections there in 10 min against
        ~34,700 mid-pitch. Full resolution for the far band not tried.
      - peoplesurge (c57d4d8): surge on roles.py's people (no referees
        or keepers), each with a velocity from the nearest person 0.5 s
        before and after within 4 m (~18 per roles frame). At 17:11 the
        tracks' front sat at x -14..+16, the real front at +40..+44.
        10:00-20:00: 5/6 against 3/6 (16:37 and 17:11 gained; 18:27
        still a false far-left ball); surge chooses the aim in 10.5% of
        frames, ~1 s per chunk. Needs roles; off by default (fullgame.py's
        default features lack it).
      - The overnight full-game run with peoplesurge scored 0/8 on
        20:00-30:00 (28% best); a cold start on 25:00-30:00 alone 5/8
        without peoplesurge, 4/8 with (both unverified). Cause: the loiter
        filter is computed per clip, and its 4 m grid, dilated a cell,
        reached ~7 m into the pitch by the near bench: it dropped 32% of
        detections over 10 minutes and 49% over 5
        (`footage/rec4cal_cmp/follow_*.log`). Replaced (494ffdc) by bands
        along the lines: only detections outside a line or < 0.5 m inside
        (2 m on the far touchline) in a 4 m stretch busy >= 10% of frames;
        ball.py's static spots use the same test. On 25:00-30:00 it drops
        nothing; 25:10 gained, 29:56 lost to a restart "taker" that was a
        leftover background blob 50 m from play.
      - Two balls (fa81780): at 20:25 the path jumped 55 m in 1 s from the
        match ball to a second ball a group in pink bibs kicked in the
        empty half, and the ball rule followed it for 5 s. Runs <= 3 s
        apart (JUMP_GAP_S) whose join needs > 35 m/s keep only the one
        nearer the players. On four rec4 chunks it cut jumps of 55, 75
        and 91 m/s and kept all up to 32 m/s (refined 2026-10-27 with
        JUMP_PLAY_MARGIN_M, above).
      - Restart taker must be where play just was (aa2dff1): play = the
        ball seen in the 5 s before the lull, else the held hotspot; a
        throw-in taker within 20 m of it along the line, a corner taker
        at its end, a goal-kick taker at its end with play within 30 m of
        that goal line. At 25:20 the right keeper, alone 40 m from
        everyone, had been framed as a goal kick while play was at the
        left end. Restart time on 20:00-30:00 30 -> 18 s. Alone it loses
        rec3 seg 9 0:12-0:13 (captured before only because an idle
        keeper's 95 deg framing happened to cover play).
      - Surge frames its runners (0c96b43): the front five of everyone
        included subs on the near touchline and a lone player upfield
        (28:47: three subs 30 m from any runner), so it aimed at empty
        ground. Now it frames the runners heading the surge's way plus
        5 m, dropping the rearmost to fit 70 deg. Alone: rec3 21/26 vs 20
        (13:50), rec4 20:00-30:00 1/9 vs 0 (28:47), 10:00-20:00 4/6 vs 5
        (16:37 at 95%, captured before by a sub widening the view).
      - Each change alone, peoplesurge on (rec3 /26, rec4 10-20 /6, 20-30
        /9): committed 20, 5, 0 = 25/41; loiter 21, 5, 2; jump 20, 5, 0;
        restart 18, 5, 0; surge 21, 4, 1; all four 20, 4, 5 = 29/41. Jump
        and restart only pay off together (20:27 and 25:20 captured only
        with all four). Without peoplesurge 28/41. A full render with the
        four (fullgame_v2, 3.7 h with ball and roles reused) scores the
        same as the bench on both rec4 sets. Still missed: 18:27 (false
        far-left ball), 26:31 (a second ball by the left touchline),
        26:49, 28:04 (29%), 29:56.
      - Scoring caveat: a box counts as captured when 98% of it is
        anywhere in view (16:57 sat in the left quarter). A centred or
        minimum-size test was proposed, not built.
- [ ] Local footage removed (2026-10-21): the phones' segments (48 GB,
      in S3, checked byte-for-byte), both full renders, the clip and
      comparison videos and the spare training checkpoints went to the
      Trash (128 GB). The benches, the tracker scorer and the pitch test
      run without them (docs/TESTING-PROCESSING.md section 5); renders,
      new detectors and new label sets need segments back from S3.
- [ ] Skip what isn't play (`phases.py`, 2026-11-08). `features` makes a
      CPU + hardware-decode pass (Main's audio for whistles; both phones
      at 1 fps / 640 px, motion per pitch cell, NX x NZ = 6 x 3, and
      contact sheets every 15 s); `segment` splits pre / half / break /
      half / post and writes phases/phases.json. Truth by eye in
      phases/truth.json (rec7 whole; rec3 kick-off 1:05; rec5, rec6 begin
      in play). Next:
      - Whole games to test on: only rec7 has all its video on disk (rec3
        0-6, rec4 2-6, rec5 0-2, rec6 0-2 of their segments; ~50 GB per
        game, 23 GB free). Fetch segment by segment and delete, or run
        the pass where the video is.
      - Half ends run late (rec7 +107 s, full time +97 s once kept to the
        end): players walking off and huddling by the mount read as play.
        End-of-half whistles come in clusters (rec7 50:07, 50:16, 50:17
        1.0 s); a cluster score, or the pitch emptying over the next
        minutes, may place them.
      - Whistle pitch on short or quiet recordings: rec4-6 partials chose
        2.2-2.7 kHz. Require a minimum count, fall back to motion alone.
      - Pass cost: decoding every frame for 1 fps is ~22 min a game; try
        keyframes only (`-skip_frame nokey`) once the phones' keyframe
        interval is known.
      - Wire into `fullgame.py` as ranges to render (it has only
        `--start`), padded (60 s used here) and never cutting inside a
        half.
      - Any number of periods, and breaks that have to be shown
        (2026-11-10). `split` was five states (halves 20-55 min, one
        break 2-25 min) over a play score scaled between each recording's
        own 10th and 90th percentile. It is now a DP over any number of
        periods (up to 8, each 8 min or more, breaks 2 min or more, no
        upper limits) where every stretch that isn't play (pre-game, a
        break, post-game) costs BREAK_COST = 20 bins of full play score,
        and a break between periods is scored against a lower threshold
        (THR_BREAK: the pitch empties; a warm-up or a lull only slows).
        The play score is motion as a share of the recording's 90th
        percentile with 0.45 of it as zero (rec7's own 10th percentile is
        0.46 of its 90th, so rec7 scores as before; rec3-rec6, all or
        nearly all play, are 0.40-0.59, which is why their lulls read as
        breaks). `refine` runs for exactly two periods and only moves a
        kick-off earlier or an end later, so the equal-halves prior can't
        shorten a half to match one the recording cut. phases.json gains
        "periods" (start, end, whether each was seen, its whistle) and
        "play" (all / some / none); "found" keeps k1/e1/k2/e2 for one or
        two periods; "refereeHz" is null, not NaN, when no whistle
        qualifies; a Main file with no audio track is split on motion
        alone (it crashed in ffmpeg).
        Real recordings, old -> new: rec7 9:01 / 52:04 / 56:14 / end both
        (errors +1, +107, +1, +97 s; no play lost; 9-10% cut). rec3 (33
        min on disk) ended play at 23:10, now keeps all of it: the
        contact sheet shows play at the far end until the recording
        stops (read by eye, 2026-11-10; truth.json has only the
        kick-off). rec4 (segments 2-6) cut 9:29-14:30, now keeps it:
        quiet, probably before kick-off, no truth; a loss of 5 min of
        saving if so. rec5-game, rec6: all kept, both.
        Made-up recordings (motion at a play or a quiet level, 0.9 s
        whistles at the changes; `processing/tests/test_phases.py`),
        old -> new: extra time (45+45, then 15+15) all 30 min after the
        game -> four periods; two games of 2 x 30 on one recording, 11
        min cut from each -> four periods; one 60-min period given a
        3-min half-time -> one period; a 12-min stoppage ending the half
        2.5 min early -> a break; 4 x 12 quarters merged in pairs ->
        four; 40 min of play given a 7.5-min half-time -> all play.
        Limits, each erring toward keeping: on motion alone (no
        whistles) a break needs ~5 min of empty pitch (2-min quarter
        breaks and a 2-min extra-time break merge; a 5-min half-time
        between 15-min halves is missed); under 8 min of play at the
        edge of a recording next to a break isn't a period, so a
        recording that starts or stops within 8 min of a break loses
        those minutes; a recording with nobody on the
        pitch throughout reads as all play (the score has no absolute
        level: rec7 plays at 0.026 of pitch pixels moving, rec3-rec6
        at 0.055-0.065); more than two periods get no whistle
        refinement (rec7's second kick-off was 3 min late without it).
        How sure (rec3, rec4, rec7): no setting tried cut rec7's play
        (BREAK_COST 10-40, QUIET_FRAC 0.35-0.55, THR 0.4-0.6, THR_BREAK
        0.1-0.5, MIN_PLAY_S 5-20 min; the worst is its second kick-off
        53 s late, inside the 60 s pad). rec7's pre-game is cut only at
        BREAK_COST 10-20 and QUIET_FRAC 0.45-0.55; rec3's false
        post-game returns at BREAK_COST 10 or QUIET_FRAC 0.55. Still one
        whole game.
- [ ] Full-game runner (`fullgame.py`): name each piece by the
      configuration it was rendered with (a hash of the feature string
      and the constants it uses, plus the candidate and roles file
      versions), so a later run re-renders only the chunks whose inputs
      changed; today a changed rule means re-rendering the whole game
      (~5 h with the ball candidates reused). Also merge roles.py into
      ballwin.py's decode (both read the same frames; from scratch the
      two stages are ~68 min per 10 min chunk). Two hangs seen at the
      end of the last segment file (the decoder at EOF): the last chunk
      now stops 1 s short, and the stages exit hard after writing.
      rec5 whole game (2026-10-30/31, 92.3 min, rec3 + rec5 models, sides
      by hand): 11.0 h on the Mac, ball stage 44-82 min per 10-minute
      chunk. Aim at the ball by chunk 36, 45, 39, 29, 36, 31, 23, 32, 25,
      27% (against 3% on the first 10 min with the night-game models).
      Weaker after the hour (light fading on the orange ball, or
      scrappier play: not checked). No play boxes for rec5, so the share
      is coverage, not accuracy.
      rec7 (2026-11-05, 95.2 min from segment 1, standard models): ball
      stage 70-75 min per 10-minute chunk, follow 27-29 min, ~2x
      rec4cal's pace (cause unchecked: the iPhone half, or the ball lost
      more and scanned more). With judge_v4 the ball
      stage fell to 38-51 min (a held track needs fewer full scans, 6.5
      vs 9.2 tiles per frame). labelset.py clip and playeval.py make had
      read Secondary from the file with Main's segment number; with a
      300 s iPhone that is often the wrong file. Both now use
      follow.phone_at (1a12e90).
- [ ] Follow cam: clip further in from the left and right edges. The edge
      rule stops at the canvas boundary (where a phone's frame ends, less
      2 deg), but the last several degrees of each phone are poor: lens
      fall-off and vignetting, the radial distortion's fold-back limit
      (`Camera.r2_max`), softer focus at the frame corners, and the
      vertical edges of the panorama are the frame corners' diagonals.
      Measure where the usable image ends (sharpness and brightness per
      column near each edge, and r2_max in degrees), set the margin from
      that, probably per side (the phones differ: focal 1507 vs 1485 px,
      the Secondary mounted upside down), and check with a render of a
      near-edge moment (seg 3 at 0:25-0:55 right, 1:40-1:55 left). The
      zoom floor at the edge can stay at 40 deg: pixels per degree are
      highest there.
      Next: tiny far-side balls are the limit. Fine-tune the detector
      (not the judge) with the clip labels as extra tiny-ball examples
      (cross-clip to measure), try 3-4x zoom windows for the far third,
      and plan more pixels per degree at capture. Also a restart rule for
      takers in loiter cells, and more labelled moments from other
      stretches before tuning further.
- [ ] Pitch map (`pitch.py`): background median, white-paint mask, fit
      of camera position/height, pitch rotation, ground tilt, length and
      width, plus a smooth vertical-angle correction (`warpDeg`, what one
      flat pitch and the camera model can't explain). Goals (`pitch.py
      footage/rec3 goals`, once per game): goal-shaped white structures
      near each end are candidates; each left/right pair is tried by
      refitting so they stand mid goal line; the pair that keeps both
      ends' goal line and 6/18-yard boxes on the paint wins (stored goals
      and other pitches' fail). The goals then correct the map: the right
      end was ~20 m off before. Night game: 109.3 x 60.5 m, camera 2.7 m
      up, goals 7.6 and 7.4 x 2.44 m. Still one-off parts:
      - The starting pose was hand-read from the panorama (a guess can be
        passed as pitch.py's third argument since 845c4a5). Since
        2026-11-05 (1a12e90) pitch.py tries START_POSE at camera heights
        1.9-10 m and keeps the plausible fit that lies best on the paint:
        rec7 6 m (+0.39, the others <= +0.16), the same fit as a hand
        start; rec6 4 m, 105.0 x 71.4 m, nearer its taps fit than 1.9 m's
        84.9 x 61.3. map_pitch (the fixtures) still starts at 1.9 m. Still
        to automate from the centre circle ellipse + halfway line, with a
        tap-two-points fallback in the app (centre spot, a corner).
      - Assumes a regulation layout and full-size goals; youth and
        small-sided pitches need a pitch type or more free sizes. The
        lines alone don't fix the scale: with the markings' size free the
        night game fits equally well as 88 x 43 m with markings x0.61
        (5.0 vs 4.8 px; unverified), so the regulation 9.15 m circle sets
        it (ec9cefb). A youth pitch with scaled markings needs the scale
        from elsewhere (gravity tilt, a tapped distance, or goal size).
      - Thresholds tuned on one game; every other field so far needed
        taps (below).
      - Goals moved mid-game (portable) would need a per-segment re-check.
      rec4 (2026-10-22): from rec3's START_POSE the fit settles in a wrong
      minimum (98.7 x 62.7 m, the near touchline off); a start guess gives
      100.7 x 61.1 m at 2.09 m up, but with the camera 0.7 m behind the
      near touchline (really ~3 m) and the model touchline off the
      panorama's edges. The far paint was mostly lost by the mask (far-band
      line pixels 10,200 against rec3's 53,500; unverified): thin far lines
      stay saturated (S < 60 dropped them) and Main's colour cast put far
      grass at hue 25-30, outside turf() (> 30). line_mask now uses S < 100
      and hue > 20 (637b3ba; this is what broke the regression test,
      below). Goals detected as 6.0 x 2.0 and 5.2 x 1.7 m, rejected. The
      painted near touchline is a great circle on Main's half (0.03 deg
      rms) but bends 1-3 deg on the Pro's.
      Taps (2026-10-22, 8c77fbf; the pitchtap page, 12 at the ends then 15
      with the centre): automatic junctions found only the right 18-yard
      box, so the ends come from taps. With them the ends are right but
      the near touchline falls inside its paint; one height offset for the
      whole near touchline explains it (-39 cm, rms 3.54 -> 0.24 deg, both
      phones within 3 cm; not lens, not a crown: wrong sign). The mount was
      measured at 2.6 m. Height held at 2.6 m ("h26"): 105.5 x 62.3 m,
      markings 3.4% large, near touchline and ends right, centre circle
      ~19 px (0.6 deg) off; a crown term (+6 cm) doesn't fix it; heights
      2.6-2.9 m trade circle for ends. With all 15 taps and height free:
      3.11 m, circle and ends right, near touchline off. No flat pitch
      holds both: the near touchline sits 2.6 m below the camera, the
      centre and ends 3.1 m. h26 is used (follow.py has no curvature).
      Goals fitted to the white posts from the tapped post base: 7.67 x
      2.64 and 7.78 x 2.68 m, so h26's scale at the ends is 5-9% small
      (the night-2026-10-21 fixture README and baseline_scores.txt).
      Other fields need taps too (2026-10-29/31). rec5 (yellow paint,
      portable spare goals): lines-only fits run off; with 11 taps 88.3 x
      59.3 m, camera 2.27 m up, most taps within 0-10 px but the right 18-
      and 6-yard corners 44-50 px off (unverified): those boxes are
      shallower than regulation and the model scales all boxes and the
      circle by one markingScale. Goals not run (`pitch.py goals` would
      overwrite the taps refit, and spare goals stand along the far side).
      rec6 (daylight): the lines-only fit diverged (camera 0.94 m up, 84.9
      x 61.3 m); from taps 104.7 x 68.9 m, camera 2.43 m up, after swapping
      two circle taps the page had recorded the wrong way round. The near
      touchline still sits a little outside its paint at the bottom of the
      panorama.
      rec7 (2026-11-05, camera ~6.2 m up after the taps refit): from START_POSE (1.9 m) the
      lines-only fit ran off (camera 0.58 m up); the multi-height start
      above fixes that. With 15 taps and w3 (a depression term in the
      warp, fbf3655): near touchline within 0.27 m (was 0.5 m), worst tap
      21.5 -> 16.1 px, mean 7.5 -> 6.6, camera 6.6 -> 6.2 m, w3 6.2 deg
      (expected ~1; it trades with the camera height, so it is not a lens
      measurement). Free in the lines-only fit, w3 ran the pitch to 136 x
      69.5 m, so it is fitted only with taps. Fit 102.3 x 60.5 m. Goals:
      frames found at x +-50.8 m, both rejected (end lines 10.0 / 4.9 px
      off); the fallback goal-line centres are within 0.35 m, so left as
      is.
      Regression test: `processing/tests/test_pitch_regression.py` reruns
      the whole mapping on saved background panoramas and checks goals,
      size, camera and 15 key points (<= 0.1 deg) against results checked
      by eye. Fixtures hold footage, so they stay out of git
      (`footage/fixtures/pitch/<name>`, made by `pitch.py <rec> fixture
      <dir>`; back them up privately). One so far: the night game
      (`night-2026-10-14`). It has failed 4 checks since 637b3ba
      (2026-10-22): the right goal 7.8 m wide against 7.4, length +1.1 m,
      lines-only key points up to 0.37 deg; the fixture's left goal was
      updated to the new mask (7.6 -> 7.4 m), the right kept until the
      right goal is sorted out.
      Coloured paint (2026-10-29, b74f2a1; rec5: football in yellow beside
      red and blue lines for other sports): colour_mask finds paint of any
      colour in PAINTS by its Lab direction against the turf;
      pitch/paint.json sets it, white without one (the night game's white
      mask bit-identical). Under floodlights the far yellow paint differs
      from the haze by 1-3 b* units, so only the near touchline and most
      of halfway are found, and a yellow lines-only fit runs off (202.7 x
      49.2 m, camera below the ground). Choosing the colour by which
      finder fits best picked white on all three games, wrong on rec5
      (white catches pale far yellow and floodlight noise); scoring only
      the near markings tied on two games. What works: take the best
      plausible fit of any colour for where the lines are, then measure
      the paint under its near markings against the turf beside it: b*
      -10 (rec3) and -12 (rec4) -> white, +3 (rec5) -> yellow (cut-off +1:
      a small margin). With yellow and a hand start pose the fit converges
      (86.2 x 54.4 m, camera 2.0 m). The tap page shows the choice for
      confirmation. Orange, red and blue are untested on real fields.
    - Five points instead of 13 (`pitchfive.py`, 2026-12-01): would the
      four corners and one point on the halfway line near the camera do
      for the pitch check? Each set refitted with the lines as taps mode
      does, from the engine's first fit and from no fit, clean and with
      the points moved 3 px (10 draws). Near corners are the real taps;
      far corners and the halfway point come from the recording's own
      pitch.json, which flatters the corner sets. Ground disagreement
      with the reference over the pitch, 90th percentile, 13 taps / 5
      points, from the first fit: rec7 0.17 / 0.39 m (moved: 0.36 /
      0.54), rec9 0.11 / 0.09 (0.24 / 0.21), rec3 2.1 / 1.8 (2.3 / 1.9),
      rec4cal 3.6 / 3.6 (3.6 / 3.7), rec6 1.1 / 18.4 (the first fit is
      88 m long and 122 px off the taps; 13 taps pull it back, five
      points leave the camera 0.95 m up; from no fit 1.0 / 3.8). rec8:
      both far corners are above the panorama's top edge, and three
      points fail. On rec4cal against the traced paint
      (night-2026-10-21) five points are as good at the ends (1.4-1.9 px
      against 1.4-1.5) and better near the camera, where the 13 taps have
      no point: halfway 8.3 / 13.5 px against 37.5 / 90.3, near touchline
      11.0 / 21.2 against 45.8 / 54.5. Four corners without the halfway
      point: halfway 18.1 / 44.0. From no fit, 2 of 10 moved draws on
      rec4cal ran to a 160 m pitch. So: enough on the high mounts (6 m)
      with all four corners in view; not on their own at 2.4-2.7 m or
      when a far corner is out of the picture. Not tested: real taps on
      the far corners; the cameras-from-the-pitch path (no stitch).
    - Five points are what the pitch check asks for (2026-12-02):
      `pitch.py review` lists the four corners and "halfway line near
      the camera" (`FIVE_POINTS`, `review_points`), so the web and Mac
      apps, which draw whatever the engine lists, and `pitchtap`
      (`--all` for the older keypoints) ask for those. The halfway point
      is fitted to its line, as a post base to its goal line
      (`on_a_line`, also in `jointfit.py`). Corners don't fix the size:
      with all four tapped and no box or circle keypoint, the taps-alone
      fit holds the length and takes the size where the boxes and circle
      lie best on the paint (`fit_taps_alone`, `sized_off_paint`), and
      the choice among starts and the near-touchline fit's acceptance
      also count those markings (rec9 with its points moved 3 px took a
      92 x 55 m pitch under a 2.6 m camera for its own: boxes 13-16 px
      off the paint against 1.1). A corner the fit puts off the panorama
      is offered at its edge (`pointsOffPanorama`; left there it counts
      as not seen), and then, or after a corner was skipped, the older
      box and circle keypoints are offered too. On copies, near flags
      from the real taps and the other three points from each saved map
      (flattering), clean and moved 3 px three times: rec3 109-110.5 x
      60-61 m (saved 109.3 x 60.5), rec4cal 101.0-102.9 x 59.6-60.5,
      camera 2.6 m, rec7 101.5-101.8 x 59.6-59.7, rec9 101.6-102.0 x
      60.0-60.3; all goals 7.32 m but one 7.6 (rec4cal, one draw). rec6:
      109.0 x 71.9 m, goals 6.4 and 7.6 m (its 13-tap map is doubtful
      too). rec8's panorama (not levelled) has both far corners out of
      view: three points give 106 x 66 m, 95 px off; the older keypoints
      are then offered. No post bases are asked for: the goals are
      found within 3 m of each goal line's middle. rec8 on its
      levelled copy (far corners in view; they and the halfway point
      from a 13-tap refit there that is itself off its near touchline,
      so a poor reference): 68.4 x 40.3 m, camera 2.58 m, on the taps
      (3 px) and the stripe (1.1 px) and 104 px off the real taps. The
      size is not found: refits from ten sizes, 60 to 120 m, all sit on
      the five points and the stripe, with the boxes and circle on 52
      to 59% of the white, yellow and orange paint together at every
      size (the field is painted for several sports; the orange mask
      holds 5% of the boxes). So five points size a pitch only where
      its boxes and circle stand out in the paint. Open: a point that
      carries the size (a centre-circle crossing in place of the free
      halfway point, or the pitch's size asked for); real taps on
      far corners and the halfway line (none exist); the
      cameras-from-the-pitch path (`jointfit.py taps`/`search`) with
      corners only, where nothing yet sizes the pitch; pitches without
      a halfway line.
    - The game's format asked in the pitch check, and the pitch sized
      by that format's goals (2026-12-11). Why: five points and a
      touchline fit a pitch of any size, the paint settles it only
      where boxes and a circle stand out (not rec8), and younger
      players' pitches and goals are smaller. `pitch.py` `FORMATS`
      (11v11: 7.32 m goals, 85-125 m long; 9v9: 6.40 or 4.88 m, 55-85 m;
      7v7: 5.64, 3.66 or 4.88 m, 40-70 m; the lists are from memory of
      US Youth Soccer and FA sizes and not checked against either),
      `pitch/format.json`, `goal_width_seen` (one width for both ends,
      height a third of it, the frames found as the goal finder does),
      `size_by_goals` (the first of the format's goals that leaves the
      pitch a length the format has), `refit_with_taps(goal_dt, fmt)`.
      11v11: the paint sizes the pitch first and the goals overrule it
      past 10% (`GOAL_OVER_PAINT_TOL`); 9v9 and 7v7: only the outline
      and halfway line are fitted and drawn (their boxes aren't
      modelled) and the goals alone size the pitch, "size not known"
      (`sizedBy: unknown`) when none are found. The engine asks
      (`questions.pitch.format`), takes `format` with points, refuses
      an approve that changes it (`answer --format`); the web check and
      the Mac app show the three choices. Measured on the six saved
      bench maps, each grown to 0.68, 1 and 1.3 times its size: the
      goals give back the saved length within 1.1% on rec3, rec4cal,
      rec7, rec8 and rec9 (rec8 from 68%: 102.2 m for 101.3); rec6
      -7.3%, +3.7% and nothing found (its map is already doubted).
      Through the whole five-point refit from maps shrunk to 0.7 (near
      flags real, the rest from the saved maps): rec3 110.5 x 60.8,
      rec4cal 100.6 x 59.4, rec7 101.5 x 59.6, rec9 101.7 x 60.0, goals
      7.32 m on all four; rec6 109.0 x 71.9 with goals 6.4 and 7.6 m.
      With a 4% tolerance over paint rec3 went from 110.5 to 115.7 m
      (goal width reads 3-5% differently between fits of one pitch),
      hence 10%. Player height as a second source, from `people.json`
      on the saved maps: median upright height 1.71 (rec3), 1.65
      (rec4cal), 1.77 (rec7), 1.81 m (rec8), about +-5%, and it leans
      on knowing the players' age: a check at most, not used. Not
      tested: any real 9v9 or 7v7 footage (none
      exists; synthetic tests only); a pitch whose goals are not its
      format's. Open: 9v9/7v7 boxes and centre circle modelled per
      format; `goals_on_lines`' width list limited by format; the
      format asked once per team or venue rather than per game; the
      cameras-from-the-pitch path sized by goals.
    - rec8's mount was turned during the game, and its stitch is off
      at the seam (2026-12-11). Each phone's view against segment 0 at
      150 s (features matched every 30 s over segments 0-3): still from
      75 s, then Main -230 px and Secondary -207 px at 4K (about 6 deg
      of yaw) from 6.6 minutes in (Main segment 1 between 105 and 135
      s), and still again. The phones did not turn quite together (23
      px apart in x, 11 in y). `setup_cameras` calibrates on segment 0
      and refines on frame pairs from across the game, so rec8's
      cameras are a compromise between the two positions: 8.3 px median
      at 4K after refine, against 3.5 px when stitched and refined on
      segments 2 and 3 only, where the lines then meet at the seam
      (they step 20-25 px with the compromise). The line fit, which
      would also say the mount moved, never runs on rec8: `paint_lines`
      finds almost no paint under the floodlights (Secondary: 8000
      points on a patch of turf texture and none on a line; Main: a few
      short pieces), so every segment has 0 to 190 points in the
      overlap for the 1500 needed, with any gate. The bench's rec8
      picture (2026-11-12) is from after the turn, drawn with those
      cameras; its two halves are 0.45 deg apart in yaw against the
      segment 2-3 stitch, and the 15 taps were made on it. A rebuild
      from segments 2 and 3 (levelled, 3.9 deg forward; taps carried by
      a rotation per half, 2.2 px median) is kept beside the bench
      files in `pitch/post-turn-2026-12-11/`, not adopted: 101.4 x 60.5
      m, camera 2.87 m, taps 6.3 px median and 21.2 worst (5.2 / 21.5
      on the bench map), the near stripe clean (straight to 1.0 px)
      but not met with the taps (camera 3.82 m with it, a tap 40 px
      off), right goal found at 6.4 m on its rear frame. The bench
      files are as they were (a first rebuild from segment 0, before
      the turn, was put in and taken out the same day:
      `pitch/before-2026-12-11/` holds the same files as the bench).
      Five points on that first rebuild: paint sized it 116-126 m, the
      goals 102.7-104.0 m. To do: (1) find a turned mount before
      calibrating (each phone's view against its settled start, as
      above) and calibrate per stretch, or fail the recording's later
      part loudly; refine only on pairs from one stretch; (2)
      `paint_lines` under floodlights and on coloured paint (the grass
      mask and the 25 grey-level contrast drop the lines); (3) rec8's
      taps made again on the post-turn panorama, then the bench
      adopted and its caches remade; (4) goals limited to the format's
      widths (rec8's right goal).
    - A turned mount found before calibrating, and paint found under
      floodlights (2026-12-11; (1) and (2) above). `follow.py`:
      `mount_stretches` looks through each phone every 60 s (SIFT at
      960 px against the stretch's first view; moved when what both
      show has shifted 15 px at 4K and the next look agrees, or when a
      view shares nothing with the first and is the same as the next: a
      phone still in hand) and `setup_cameras` fits the cameras on the
      longest still stretch only: the stitcher, refine's pairs and the
      line fit's backgrounds all from inside it, a WARNING naming the
      spans the cameras don't fit, and `mount` (stretches,
      calibratedOn) in cameras.json. With a moved mount the stretch's
      three fullest segments are each stitched and the stitch that
      carries the phones' matches across best is kept (rec8's segment
      1 alone gave focal 451 for 368 and the line fit stayed there:
      paint 1.1 px, lenses 4.8% apart). `pitch.background` draws from
      inside the calibrated span (another segment if the asked one is
      outside). `paint_lines`: contrast also 2.5 times the turf's own
      grain around the point (151 px at 4K), and `turf_mask` takes the
      picture's own turf colour when most of the lower picture has it
      and it is a yellow-green to green (rec8: hue 18-35, grass mask
      0.3% and 4.5% of the two pictures, now 50% and 45%). rec8 from
      nothing (segments 0-3, the whole ones the bench holds): still
      for 0-35, 35-395 and 395-1140 s, fitted on the last; stitch from
      segment 3 (80.0 deg, focal 365/386), refine 3.7 px, line fit on
      segments 1-3 with 6000 paint points each in the overlap (0 to
      190 before): 0.55-0.60 px median at 4K, lenses 2.8% of the
      camera height apart; the lines meet at the seam. With the paint
      fix alone and no mount check the line fit already ran (0.66-0.76
      px on segments 1-3) and flagged segment 0. Other recordings,
      cached cameras, detector before -> after: rec9 seam 0.37 -> 0.39
      and 0.36 -> 0.36 px with 7104 -> 8287 and 6169 -> 8147 points in
      the overlap; rec3 890 -> 4131 and 411 -> 4084 points (4.35 ->
      3.37, 5.28 -> 3.03 px: its line fit, skipped until now, would
      run); rec4cal 652 -> 1257 and 662 -> 1326 (still under the 1500
      needed), Main's 20143 points of grain down to 2676. Mount check:
      no move on rec9 (43 minutes looked at in order; its first 65 s,
      a phone being set, is a stretch of its own, and a stretch under
      120 s is not a moved mount: calibration then goes as it always
      has), rec3, rec4cal. rec9 from nothing on segments 0, 4, 5, 8:
      line fit 0.35-0.46 px (its cached cameras: 0.35-0.47).
      `tests/test_mount.py` (8). Not done: cameras per stretch (the
      spans outside the longest have no cameras: rec8's first 6.6
      minutes); the engine telling the user about them; rec3's and
      rec4cal's cameras remade; the check on a game with a slow drift
      or a windy pole (none in the bench); rec7, whose first segments
      are on another mount and aren't in the bench.
    - rec8's bench cameras and panorama replaced with that calibration
      (2026-12-12). `phase0/cameras.json` and `pitch/background.png`
      are the engine's own from 395-1140 s; the 15 taps are carried
      over by the rotation between the old and new panoramas (2.2 px
      median on 6000 shared features; each marked `carried`) until
      they are tapped again on the new picture (`pitch-tap-rec8`,
      port 8822); `pitch.py taps` and `goals` from those: 101.7 x
      60.1 m, camera 3.17 m, taps 8.5 px median and 16.6 worst (6.3
      and 21.2 on the old picture's cameras), yellow near touchline
      1.7 px, both goals 7.32 m. The files replaced are in
      `pitch/before-2026-12-11/`. **The mount moved a second time**:
      Main's view in segments 10-14 (2850 s on) is 29-33 px at 4K
      from its view in 395-1140 s, steady through all five. Two of
      rec8's four play clips (3000 and 3600 s) and its ball label
      set (segment 11) are in that later stretch, and Secondary's
      video for it is not in the bench, so it can't be calibrated
      from the store. Not done: the caches under `bench-cache/rec8`
      (stale on cameras, pitch and goals; the pass A caches for 3000
      and 3600 s can't be remade without Secondary's later
      segments), `bench.py stamp`, the play bench rerun and rec8's
      baseline.
      Five points tapped on the new picture the same day
      (`pitch/taps_five_2026-12-12.json`) are not the map's: the far
      corners can't be seen, `pitch.py taps` from them gave 109.4 x
      65.5 m with both far corners 40 px off, and the November
      goal-mouth points lie 13 and 7 px off the goal lines the new
      corners give. The map is from 16 points: the 13 carried
      ones that aren't corners, the two near corner flags and the
      halfway point as tapped anew, no far corners: 101.4 x 60.1 m,
      camera 3.07 m, taps 8.5 px median and 17.0 worst, both goals
      7.32 m (`pitch/taps_all_2026-12-12.json` has all 18). The two far
      corner flags were then put in `taps.json` where that fit has
      them (`fromFit`), as the tap page's accept does; the map was
      not refitted for it. The tap page now draws each side between its two
      tapped corners (a great circle, no fit) and the halfway line
      through its point; not the near touchline, whose flags are 173
      deg apart as the camera sees them.
    - The stitch levelled to gravity (`follow.level`, in
      `setup_cameras` right after the stitcher, 2026-12-01). Why: rec8's
      pitch panorama cuts through the far goals. The window is 2 deg
      above the horizon to 38 below in the stitcher's frame, which on
      rec8 is tipped forward (the pitch fit's tilt is 6.5 deg), so the
      far touchline (tapped at -1.94 deg) is on the top edge and the far
      corners above it; the phones' frames reach 28 deg higher. The
      manifest's "settled" gravity readings, put through each phone's
      stitched rotation, say how far each stitch is tipped forward
      (against the fitted pitch's tilt): rec3 -0.3 (1.4), rec4cal 0.0
      (0.3; its cameras were levelled by hand), rec6 -2.0 (-1.5), rec7
      3.2 (3.5), rec8 4.6 (6.5), rec9 0.3 (0.2); roll within 1 deg; two
      phones on one mount within 0.5 deg of each other. Each phone's
      median over its settled locks (rec9's first is 2 deg off the
      rest); the device's own `orientation` only without locks (rec8
      Main's is 44 deg down on its side, rec9 Secondary's 16 deg: in the
      hand); right-way-up phones only (an upside-down phone's tilt and
      roll in its upright frame are unchecked: rec3, rec4cal and rec6
      level on Main alone). Before `refine` and `refine_lines`, which
      keep Main as the world reference, so the lens offset is fitted
      with the ground level in the frame it assumes. cameras.json gets
      "levelled" (the turn and which phones). `tests/test_level.py`
      (12); the suite passes (241; test_pitch_regression's 4 known
      failures unchanged). rec8 on a copy (segments 0-3, the ones whole
      in the bench store; cameras.json removed, `pitch.py <copy> 1`):
      "tipped +5.0 deg forward, rolled +0.7"; the panorama shows the
      whole pitch with the trees behind it; the taps, carried over as
      phone pixels (`jointfit.py taps`, `taps_in_angles`), put the far
      halfway end at +2.95 deg (was -1.94). The lines-only fit is as
      wrong as before (99 x 69 m, tilt -13.8 deg; before 103 m, camera
      8 m). `pitchfive.py`'s tap refit (no post bases): 6.2 / 17.5 px,
      102.1 x 59.8 m, as in the old frame (6.6 / 15.1, 101.6 x 59.7);
      `pitch.py taps` from the wrong lines-only start settles at 128.5 x
      70.1 m with taps up to 74 px off, tilt 0.5 deg (the adopted
      old-frame fit: 113.3 x 64.5, worst 74.7 px): rec8's tap refit is
      unsound in both frames and is not this change's doing. All five of
      `pitchfive.py`'s points are now in view; from them alone (cold)
      10.1 / 52.7 px, 113.6 x 61.9 m, where three points gave nothing.
      Open: the follow cam and `jointfit.py` on a levelled recording;
      bench recordings keep their cached cameras (rebuilding one redoes
      its taps, pitch, goals and detections).
    - Cameras without a stitch start from the mount's readings
      (2026-12-01): `jointfit.py rough` took each device's own
      `orientation`, on rec8 Main the in-hand one (44 deg down, on its
      side). It now takes the median of the settled locks, as the
      levelling does (`follow.mount_readings`), and the device's own only
      without locks. Tested in `tests/test_level.py`; not run on a
      recording whose stitch fails.
    - Tap refit from the taps alone as well (`pitch.refit_with_taps`,
      2026-12-01). `pitch.py taps` refitted the lines and taps from the
      current fit only, and a current fit that is far off holds it in
      the wrong place whatever the taps say: rec8's adopted fit is 113.3
      x 64.5 m, camera 5.35 m, taps 9.7 px median and 74.7 worst. Now
      also fitted from the pose that puts the keypoints on their taps
      with no paint and no warp (from the current fit and START_POSE at
      2-8 m up; needs 6 keypoints, 2 of them on a box or the circle),
      and the fit that leaves the taps closer (median + worst / 4) is
      kept. From each recording's fit before its taps, median / worst
      px, current fit -> taps alone: rec3 3.9 / 10.6 -> 3.3 / 11.7,
      rec4cal 5.2 / 16.2 -> 3.5 / 15.7 (102.7 x 60.3 m), rec6 4.4 / 14.0
      -> 4.2 / 15.4 (current kept), rec7 2.0 / 7.7 -> 1.9 / 7.7, rec9
      4.0 / 23.4 -> 4.3 / 27.0 (current kept), rec8 10.4 / 28.3 (106.8 x
      61.3 m, camera 4.14 m) -> 5.9 / 16.9 (102.2 x 59.9 m, 2.89 m); the
      levelled rec8 copy 14.1 / 45.0 (119.4 x 65.2) -> 6.2 / 16.1 (101.8
      x 59.7 m, 2.96 m). rec8's field then measures what rec7's and
      rec9's do (102.0 x 59.9, 101.8 x 60.1), and in the levelled
      panorama the far touchline is 2.95 deg below the horizon, which a
      camera 3 m up and 62 m away gives (5.35 m up would be 104 m away).
      So rec8's adopted pitch.json was wrong. Replaced 2026-12-02 in the
      bench store (`pitch.py taps` from its fit before taps, then
      `goals`): 102.2 x 59.9 m, camera 2.89 m, taps 5.9 / 16.9 px. The
      old pitch.json and goals.json are in `pitch/before-2026-12-02/`.
      That refit's near touchline lay on no paint, between the white
      line and the orange one (no tap is on the near side, and the white
      mask pulled it towards another sport's line). The football
      markings on this field are orange: `pitch/paint.json` now says
      yellow (the mask that finds them). Lines and taps refitted on that
      mask with everything free put the camera 3.42 m up (tilt 5.4 deg)
      and the goal frames no longer fitted (left rejected, both 5.49 m);
      with the height held at the white refit's 2.9 m: 101.6 x 60.2 m,
      taps 6.4 / 16.0 px, near touchline on the orange line (0 px
      median, 5 px at 90%), tilt 4.57 deg (the phones' gravity: 4.6),
      goals both found, 6.2 and 6.0 m wide at x +-50.8. That is the map
      then. It was wrong: "on the orange line" was measured at points
      spread evenly in metres, nearly all far away, and by direction the
      near touchline was up to 250 px (7.5 deg) off close to the cameras,
      covered by a bottom-of-frame warp (w3) of 9.9 deg. Measured by
      direction (one point per 3 deg of yaw along the stripe's centre):
      each phone's half of the orange line is straight to 2-3 px, the
      two halves are 1.8 deg apart, and one straight line through both
      leaves 13.5 px rms (28 max). Taps plus those points, no lines
      term, in a scratch script: rigid 7.3 / 43.0 px taps, near line
      12.8 px rms; with w1, w2 free (-1.13, -0.62 deg) taps 6.4 / 18.8
      px, near line 3.7 px rms (12 max), 101.7 x 60.0 m, camera 3.56 m,
      3.44 m behind the touchline; w3 and a crowned field change
      nothing. That is the map now (`pitch.py taps` would not reproduce
      it; the height-held one is `before-2026-12-02/pitch_height_held.json`).
      The goals do not fit it: left rejected (5.49 m), right 5.8 m, and
      the drawn frames are narrower than the real ones. With the camera
      at 2.9 m they were found (6.2, 6.0 m) but the near line is 200 px
      off. That conflict is the goal finder's, not the map's (2026-12-02):
      both crossbars are above the panorama's top edge (a 2.44 m bar
      would be at rows -18 and -9), and `goals_on_lines` scores frame
      points outside the panorama as 8 px from white, so a frame small
      enough to be all in view wins; and it takes the tapped post's
      place from where the tap's ray meets the ground, 1.1 m along the
      goal line from the post for a tap 4 px off the line (left goal).
      With the post at the nearest point on the goal line and only the
      part in view scored (about 30%: the lower posts), both goals are
      7.32 m, centred within 0.2 m, 0.0-0.1 px from white, on this map
      and on the 2.9 m ones alike: the posts' feet do not measure the
      camera's height. Both are now in `pitch.py` (`frame_fit`,
      `post_on_goal_line`; a frame needs 25% of itself and of each
      post in view; the crossbar may sit up to 0.2 m above standard
      when scored), and rec8's saved `goals.json` is redone: 7.32 m
      both, z -0.04 and +0.12. On copies of the six recordings all
      twelve goals come out 7.32 m and valid. The tap refit now also
      fits the near touchline's own paint, found from the tapped
      corner flags and measured every 3 deg of yaw (`near_stripe`,
      `near_line_px`), with w3 held at 0, starts at several camera
      heights chosen on taps plus stripe, and the paint colour chosen
      among white, yellow and orange when `paint.json` is absent.
      `pitch.py taps` from rec8's `pitch_before_taps.json` with no
      `paint.json`: 101.3 x 59.9 m, camera 3.59 m, taps 5.2 / 21.5 px,
      near touchline 2.9 px rms (6.8 worst); this is now the
      saved map, goals 7.32 m at z -0.07 and -0.03 (the hand script's,
      101.7 x 60.0 m, is `before-2026-12-02/pitch_hand_script.json`).
      rec4cal: near touchline
      84 -> 2.6 px rms, camera 3.11 -> 2.61 m, worst tap 15.7 -> 23.8
      px. rec7: 1.7 -> 0.8 px rms, median tap 1.9 -> 2.3. rec3 has no
      clean stripe and is unchanged. Open: rec6 and rec9 find a stripe
      281 and 114 px rms from their maps' near touchline but no fit
      meets it and the taps together (the stripe fit is kept only
      within 1.3x of the plain refit's tap score), so they keep the old
      fit; the model's halfway line is 0.25 m (rec4cal) and 0.5 m
      (rec8) to the side of its paint at the near touchline, where
      nothing observes it; rec8's camera height sits in a flat valley
      (3.5-3.8 m); posts-only goals pass the same 3 px bar as full
      frames. The white-mask refit is kept as
      `before-2026-12-02/pitch_white_refit.json`.
      Not remade: rec8's bench caches (`bench.py check` reports them
      stale, so its play score of 13/16 is from the old map until pass
      A, ball candidates and roles are remade and stamped), `teams/`,
      and the off-pitch marks in its label sets. The Mac app's own
      folder for the game still has the old map.
      `tests/test_pitch_taps.py` (5); the suite passes (247;
      test_pitch_regression's 4 known failures unchanged). Not run: the
      engine's pitch check end to end.
      Goal sizing on a fit of any size (2026-12-13): a fit from an
      outline and five points has nothing holding its size, and the
      same start came out 132 m on a Mac and 237 m on CI's Linux. At
      237 m a 7.32 m goal is 17 m in the fit's metres, outside the
      widths `goal_width_seen` looks for, so the pitch was left 237 m
      long. `size_by_goals` now brings a pose outside the format's
      lengths to the middle of them first: 103.7 x 61.1 m from the
      237 m fit.
- [ ] Ball labelling: `labelset.py` (300 random moments, RF-DETR
      suggestions, stitched panoramas; unlabelled frames turned into
      both-phone moments) and `label/server.py` (local page: panorama
      plus a magnifier per phone; every ball marked, the match ball
      flagged; repeat figments hidden after the first few labels).
      408 of 409 frames labelled (183 with the match ball).
- [ ] Ball detection (night game, 2026-10-15):
      - Off-the-shelf RF-DETR "sports ball" on 4K tiles: 58% of match
        balls at conf >= 0.2 with 2.1 wrong suggestions per frame.
      - Motion (`motion.py`: difference from the median of +-1 s and from
        the neighbouring frames, blobs of ball size for the distance):
        55% of match balls but ~120 candidates per frame, and ranking by
        contrast is poor (top 10: 6%). Detector + motion together: 77%.
        Decode natively (`-fps_mode passthrough`): ffmpeg's frame-rate
        filter repeats the first frame after a seek, hiding all motion.
      - Fine-tuned RF-DETR Medium (`balldata.py` 640 px COCO tiles with
        hard negatives, `balltrain.py`, batch 2 x 8 accumulation on mps,
        ~7 min per epoch, early stop at 26, best epoch 18; mAP50 0.64).
        On held-back moments (`ballcompare.py`, 42 match balls): 76% of
        match balls at conf >= 0.1 with 1.1 wrong per frame (stock: 69%
        with 10.5); the top suggestion is the match ball 69% of the time
        (stock 40%). On training moments 96%: overfit to this game, so
        label a second game before training more. Its confidence means
        something: ~60% of match balls still found at 0.4-0.6, 57% at 0.7
        (stock 36%); it finds fewer of the spare balls (all balls 73% vs
        81% at 0.1). Unverified (transcript output).
      - Next: the tuned detector as a judge of motion candidates, and a
        tracker with ball physics (ground rolls, lofted balls projecting
        long).
- [ ] Ball and roles stage speed, from a profile (2026-11-06). One
      10-minute chunk (rec4 0 1800 600, `fullgame.py`'s arguments: ball
      at 10 fps, roles `seg9` at 4 fps), run on a scratch copy of the
      recording with GPU-synchronised timers wrapped around the spikes
      (no source changes). An App Store install was using CPU during
      the run; the stages are GPU-bound.
      - ballwin.py, 42.4 min (Oct 22's run of the same chunk: 39.7 min at
        5.9 crops per frame pair, now 8.7). RF-DETR 34.3 min (network
        30.8): 52,106 crops in 12,746 calls. Full scans (42 crops per
        frame pair, 984 of them) are ~41k of the crops; windows and zooms
        ~11k, mostly one crop per call. NV12 -> RGB of the whole 4K frame
        on the GPU 4.5 min (~23 ms per call); the frame copied to the CPU
        for judge crops 2.6 min; the judge itself 0.2 min; waiting for
        decode 0.02 min.
      - roles.py, 23.8 min: RF-DETR (stock Medium, 8 crops of the
        half-resolution frame per phone) 22.6 min; teams.features 0.6
        min; CPU colour conversion and resize 0.1 min; decode wait
        0.02 min.
      - follow.py could not run (rec4 segment 0 is no longer on disk; the
        exposure match reads it). rec7's chunks of 2026-11-05: ~25 min per
        10 minutes, pass B render ~880 s (48 ms/frame), pass A warp+blend
        ~320 s, seam ~150 s, background ~90 s, encode ~28 s.
      - RF-DETR network per crop on MPS (random input, after warm-up):

        | Model | batch 1 | batch 8 | batch 16 | batch 8 fp16 |
        |---|---|---|---|---|
        | Medium (576) | 46.0 ms | 32.5 | 30.7 | 28.1 |
        | Small (512) | 38.3 | 24.9 | 23.5 | 21.6 |
        | Nano (384) | 24.6 | 14.1 | 13.1 | 12.6 |

      Ideas, each to be checked on the play boxes and ball labels:
      - Fewer full scans: the lost-ball rescans (every 0.5 s) fire for
        much of the clip, and scans are ~79% of the detector's crops. The
        4 s / 1 s cadence already exists as env settings; a cheaper lost
        scan (only the band where the ball can be, or the last-seen area
        first) is the larger lever.
        Benched 2026-11-07 on all 46 must-see moments (rec3, rec4, rec7),
        fresh candidates per cadence (`OSB_FULL_EVERY_S` / `OSB_LOST_SCAN_S`):

        | Full / lost scan | Captured (rec3/rec4/rec7) | Ball stage, 8 clips | Full scans | Labels seg3 / seg9 |
        |---|---|---|---|---|
        | 2 s / 0.5 s (today) | 33/46 (21/8/4) | 235 min | 4,386 | 81% / 62% |
        | 4 s / 1 s | 32/46 (19/9/4) | 178 min (-24%) | 2,365 | 75% / 62% |
        | 2 s / 1 s | 32/46 (19/9/4) | 195 min (-17%) | 2,834 | 77% / 59% |
        | 2 s / 2 s | 32/46 (19/9/4) | 166 min (-29%) | 1,920 | 72% / 57% |

        The same moments change in all three: rec3 14:05 lost (100 -> 0),
        rec3 7:51 lost (100 -> 95), rec4 18:27 gained (0 -> 100). At 14:05
        the ball is kicked ~45 degrees across at 14:03; the 0.5 s rescan at
        14:04.5 finds it, the 1 s rescans each find a parked ball by the
        sideline (yaw 84, judge 1.0) and the windows lock onto that until
        14:09. Next: 4 s full scans with the lost scan kept at 0.5 s, to
        see how much of the speedup survives without that loss; and keep a
        static, off-play ball from winning the lost scan.
      - [x] Smaller full scans, planned from the pitch map (2026-11-07,
        now `ballwin.py`'s default). 93% / 77% / 61% of rec3 / rec4 / rec7's
        accepted balls sit in the top tile row (y 760-1100, 6-11 px wide);
        below y 1400 they are 24-73 px wide but cost 14 of the 21 tiles.
        The plan: the fewest 640 px tiles covering every on-pitch pixel
        where the expected ball is under 20 px (`OSB_SCAN_HALF_PX`), the
        fewest 1280 px crops shrunk to 640 covering the rest of the pitch,
        nothing off the pitch. rec7's phones see the ball small further
        down the frame, so it keeps more full-size tiles.

        | Scan | Cadence | Crops per scan (rec3/rec4/rec7, both phones) | Captured | Ball stage, 8 clips | Labels seg3 / seg9 |
        |---|---|---|---|---|---|
        | grid | 2 s / 0.5 s | 42 / 42 / 42 | 33/46 | 235 min | 81% / 62% |
        | pitch map | 2 s / 0.5 s | 22 / 19 / 33 | 34/46 | 183 min (-22%) | 83% / 65% |
        | pitch map | 4 s / 0.5 s | 22 / 19 / 33 | 33/46 | 176 min (-25%) | 81% / 65% |

        Per recording at 2 s / 0.5 s: rec3 -21%, rec4 -30%, rec7 -10%. No
        moment got worse; rec3 seg3 5:30 rose 0 -> 100 and rec7's second
        moment 33 -> 80. With 4 s full scans rec3 7:51 fell 100 -> 90 for 3
        more points of speed, so the cadence stays at 2 s / 0.5 s. Most
        scans are now lost-ball rescans; a cheaper rescan (near the last
        sighting first) is the next lever.
      - [x] ~~Local lost-ball rescans~~ (2026-11-07, tried, not adopted;
        prototype on branch `ballwin-local-rescan`, `OSB_LOST_LOCAL=1`).
        With the pitch-map scan, the ball is seen in 36% of frames, missing
        under 1 s in 26% and lost (>= 1 s) in 38%; 77% of full scans are
        lost-ball rescans (rec4 20:00-30:00: 93%). The prototype limited
        those rescans to the crops seeing pitch within R0 + V x seconds
        lost of the last sighting, with a whole scan still every 2 s.

        | Rescan | Clips | Local scans | Ball stage | Captured | Labels seg3 / seg9 |
        |---|---|---|---|---|---|
        | whole (default) | 8 | - | 10,959 s | 34/46 | 83% / 65% |
        | local, 10 m + 10 m/s | 8 | 2,557 of 4,360 | 11,020 s (+0.6%) | 34/46 | 83% / 65% |
        | local, 5 m + 5 m/s | first 4 of 8 (stopped) | 634 of 1,314 | 3,792 s vs 3,878 (-2%) | - | - |

        Every moment's coverage matched the default. Tiles per frame pair
        fell 5-9%, but time did not follow: after the pitch-map plan, scans
        are only ~half the detector's crops (~1.9 of ~3.9 per frame pair;
        the rest are the tracking windows), and per-frame work (decode, the
        whole-frame NV12 -> RGB, the 4K copy to the CPU for the judge, the
        windows) now dominates at ~0.28 s per frame pair. Further cuts to
        the scans have little left to give; the NV12 crop and GPU judge
        crops above are the next speed levers.
      - roles.py on RF-DETR Small or Nano in fp16 (~1.5-2.6x faster
        detector), or at 2 fps.
      - Done (2026-11-08): ballwin.py converts only the windows, tiles
        and judge crops from NV12 (`detect.nv12_crop_to_rgb`, each region
        with a 1-pixel chroma margin so it matches the whole-frame
        conversion bit for bit), and the judge's crops are copied to the
        CPU as small patches (`balljudge.crops_from`) instead of the 4K
        frame. Default; `OSB_CROP_RGB=0` for the old path. The ball
        output is unchanged: 1,078 of 1,078 judge crops identical to
        cutting them from the whole frame, and the candidates of rec3m
        3:45 and 1:00 (2 min each) identical to the pitch-map default's,
        so the must-see bench is unchanged (34/46) by construction. Time:
        those two clips 524 s against 687 (-24%); the 2-minute rec3m
        10:00 profile 3.9 min against 6.2 (-37%): NV12 -> RGB of the
        crops 0.18 min, judge crops 0.03, and the detector's network now
        77% of the stage.
        Tried first: the judge's crops cut and resized on the GPU (INTER_AREA
        as weight matrices, as MPS has no area pooling at uneven sizes).
        Judge scores within 0.021 of the CPU's (3 of 1,711 crops crossed
        0.3), the ball stage -20% over the 8 bench clips (8,730 s against
        10,959) but 32/46 captured against 34. The accepted ball differed in
        only 54 of 20,400 frames, yet the camera follower carries state
        forward: a 5 s difference at rec3m 10:03 changed the camera path
        from 12:00 on (up to 60 degrees; the follower itself is
        deterministic) and lost 14:05 (100 -> 0), with 7:51 100 -> 95 and
        10:02 10 -> 38. Not adopted; the exact patches are faster anyway
        (4.3 min on the profile clip against 3.9). The bench's single
        moments are fragile to tiny ball changes, so compare variants on
        captures over all 46, not moment by moment.
      - All of one frame pair's crops in one `predict` call (both phones,
        window and zoom); a small gain, as the scans are already batched.
      - fp16 for the ball detector (~10-14%); a smaller ball detector is
        riskier, as Nano's 384 px input shrinks far balls further.
      - The ball detector exported to ONNX and Core ML (2026-11-08, M2 Pro,
        macOS 27.0.1, rfdetr 1.11.2, torch 2.15, onnxruntime 1.31.1,
        coremltools 9.0; script, logs and exported models in
        `footage/onnxbench/`). All five exports worked first time
        (`model.export`, 3-12 s each). Network only, random input, ms per
        crop (3 warm-up + 12 timed calls, as in the table above):

        | Backend | batch 1 | batch 8 | load |
        |---|---|---|---|
        | PyTorch MPS fp32 (today) | 44.9 | 31.5 | - |
        | PyTorch MPS fp16 | 43.1 | 27.2 | - |
        | Core ML fp32, GPU | **25.8** | **21.8** | 0.5 s |
        | Core ML fp16, GPU | 23.0 | 18.1 | 0.4 s |
        | Core ML fp16, all units / Neural Engine | 29.6-29.7 | 33.5-33.9 | 4-24 s |
        | Core ML fp32, Neural Engine | 79.2 | 77.6 | 0.7 s |
        | ONNX Runtime, Core ML provider (GPU or all) | 31.0 | 26.5 | 27-44 s |
        | ONNX Runtime, Core ML provider, Neural Engine | 84.8 | 85.7 | 28 s |
        | ONNX Runtime, CPU | 180.8 | 181.7 | 0.3 s |

        Parity on the 451 tiles of `balldata_rec3_rec5_rec6/valid` (113
        balls), every backend's raw outputs decoded the same way at
        FLOOR 0.1 and compared with PyTorch MPS fp32 (74 / 58 / 51 balls
        found at 0.1 / 0.3 / 0.5; the top detection is the ball on 66 of
        71 tiles): Core ML fp32 and every ONNX Runtime backend give the
        same 150 detections with the same confidences (to 4 places).
        PyTorch fp16 matches 149/150 (confidence within 0.009). Core ML
        fp16 drifts: 133-144 of 150 matched, up to 13 new ones,
        confidence off by up to 0.63, balls found at 0.5 down to 47-50.
        So Core ML fp32 on the GPU is the candidate: 1.74x faster at
        batch 1 (the tracking windows), 1.44x at batch 8 (scans, roles),
        same answers. ONNX Runtime's Core ML provider runs 940 of 946
        nodes in Core ML but is slower than native and recompiles on
        every load (its model cache was not tried). The Neural Engine is
        no use for this model. Estimated effect from the per-frame
        numbers above (~1.9 scan and ~2 window crops per frame pair at
        ~0.28 s): ball stage about -20%, roles about -30%. Not measured
        in the pipeline: crops would leave PyTorch as CPU arrays (8 x 576
        x 576 x 3 floats is 32 MB a batch; unified memory, but a copy and
        a sync per call), so check it in ballwin.py before adopting.
      - Half precision and a compiled ball detector on an NVIDIA GPU
        (2026-11-14, g5.xlarge A10G, rfdetr 1.12, torch 2.15; three
        10-minute chunks of the 2026-11-11 game, each run against the
        full-precision uncompiled one at the same roles batch). Minutes in
        the network per chunk:

        | | ball | people (64 crops a call) |
        |---|---|---|
        | fp32, eager | 3.9 / 7.1 / 8.1 | 4.0 / 5.2 / 4.7 |
        | fp16, eager (`OSB_DETECTOR_HALF=1`) | 3.5 / 5.7 / 7.1 | 1.6 / 2.0 / 2.4 |
        | fp32, CUDA graph at batches 1, 2, 4, 8 (`OSB_DETECTOR_COMPILED=ball=1,2,4,8`) | 2.8 / 5.0 / 5.6 | - |

        The ball pass sends 1.4-1.6 crops a call, so it is bound by the
        cost of a call, which compiling cuts and half precision doesn't;
        the people detector is bound by arithmetic. Compiling costs
        26-61 s per chunk, and padding to the next batch size runs about
        20% more crops. The game step: 4,261 s both off, 3,581 s both in
        fp16, 3,667 s with the ball compiled and people in fp16 (one run
        each, so the last two are not told apart).
        What changed: fp16 on the ball detector left 6-14% of detections
        per chunk without a match and changed 9-18% of frames (the Mac's
        149/150 did not carry over; the pass compounds a difference by
        looking where it last found something). The compiled fp32
        detector left 0.1-2.5% unmatched, 0.3-2.6% of frames. fp16 on the
        people detector: 0.8% of people appear, disappear or change role.
        The share of time aimed at the ball stayed 19 / 43-44 / 41%. None
        of these has been through the must-see bench, and all are off by
        default.
      - The follow pass profiled on its own (2026-11-14, g5.xlarge, one
        10-minute chunk with 16 players a frame, `OSB_FOLLOW_PROFILE=1`,
        which waits for the GPU between parts): 790 s, of which the
        background model 241, render 131, labelling blobs 103, path
        planning 103, warp 54, encode 49. GPU 45% busy, CPU 65%: one
        thread stepping through the frames. Then, with the camera path
        byte-identical throughout:
        - The background model as one CUDA kernel (`mog2_kernel.py`,
          through CuPy): 241 -> 51 s. Built for the CPU the same C gives
          OpenCV's mask and the PyTorch version's model to the bit; on
          the GPU 1,063 pixels in 18,000 frames differ from the PyTorch
          version (not traced; `OSB_MOG2=check` counts them).
        - The seam search as a CUDA kernel (`seam.GpuSeams`): the Python
          search, 15 ms a frame in its own process, had become what pass
          A waited for. 0 of 18,000 seams differ (`OSB_SEAM=check`).
        - Blobs labelled on two threads: 103 -> 1 s.
        - Path planning, 104 -> 45 s: its time follows the players in
          view (10 s on a chunk with 1-4 a frame). Detections projected
          to the pitch a frame at a time, not one by one (794,000 calls),
          and a frame's six hotspot climbs stepped together.
        The pass is now 450 s: pass A 171 (waiting on the decoder), path
        45, render 157, encode 49. Next: the final video step re-encodes
        the whole game with only the encoder busy (246 s for one chunk).
      - Pass A's pitch from the fitted pitch, not the background's colour
        (2026-11-14). In the 2026-11-11 night game pass A found a median
        of 1 and 4 players a frame in the second and third ten minutes,
        where roles.py's people detector found about 22: blobs are kept
        only where "the pitch" is, and that was the largest green,
        saturated area of the learnt background, which under floodlights
        was a patch by the camera (23% of the panorama). The first ten
        minutes looked fine by accident: with no warm-up the background
        is the first frame, the phones still pointing at the grass.
        `follow.pitch_field` takes the pitch from pitch.json (feet within
        FIELD_MARGIN_M of the lines); colour remains for a recording with
        no fitted pitch (`OSB_FIELD=colour` to compare). On 60 s of that
        game: median 0 -> 26 blobs a frame, 62 -> 40,493 detections inside
        the lines. On 40 s of rec7 (daylight) the detections inside the
        lines are the same 28,030. A player's long shadow under the
        lights gives several blobs; not yet looked at. The same game has
        no team A or B in roles.py's output at all (everyone "other"):
        open.
        The app's full-game run of that game (2026-11-15, 03:26-04:57)
        still shows the colour pitch: a median of 0 players a frame in
        every ten minutes from 50:00 on, 2-3% of roles.py's people
        standing in the colour patch, and 60:00-70:00 on `lull` for
        354 s of 600. It was most likely made by the app build before
        this change (the installed app's engine has `pitch_field`,
        files dated 17:00 that day); the game has not been processed
        again. 60:00-70:00 replanned with the pitch from pitch.json
        (the app run's ball candidates and roles): players a frame
        median 0 -> 18, running 0 -> 3, `lull` 354 -> 133 s, `hotspot`
        18 -> 178 s; `goalkick` fires 16 times there (68 s, mostly
        without the ball; not looked at).
        Play benches (2026-11-15), each planned from the old pass A
        caches (colour pitch) and from pass A redone with the fitted
        pitch, on mirror folders with their own `follow/`
        (`footage/rec8-run3[-old]`, `footage/fieldfix[-old]/`; rec4's
        segments 0 and 2-6 pulled back from S3 for it). The night
        game's 16 missed-play boxes (features
        `goalkick,goalframe,unsure,ball,goalin,ballhold,roles,kickoff`)
        4 -> 13, mean share of the box in view 29% -> 89%, width at
        captures 50 -> 62 deg, nothing lost (10:00-20:00 2/10 -> 10/10;
        still missed: 0:00-10:00's two at 24% and 95%, 60:00-70:00's
        third at 10%). Standard bench (the same plus `peoplesurge`)
        29 -> 32/41: rec3 20 -> 21/26 (two gained, from 0% and 95%;
        one lost, 100% -> 86%), rec4cal 9 -> 11/15 (two gained, from
        24% and 95%; nothing lost). Not a clean measurement of this
        change: the checkout moved to main part-way, so rec8, rec4cal
        and rec3's first clip ran a duplicate of it written that day
        (the same test, a 2 m margin) and rec3's other four clips ran
        `pitch_field`; and the old caches were made by older pass A
        code, so other pass A changes since are in the differences
        too. Worth a rerun on main before quoting.
        Rerun on main (2026-11-16, `38d6771`, the same commit at the
        start and the end, nothing uncommitted): pass A redone for all
        twelve clips on fresh mirrors (`footage/mainbench/`; rec4's
        segments 0 and 2-6 and rec7's 0 and 4-7 pulled from S3). rec8
        13/16 (mean share 89%, width at captures 62 deg; missed, as
        above: 24%, 95% and 10%). Standard bench 36/46: rec3 21/26,
        rec4cal 11/15, rec7 4/5, so the 21 and 11 above hold on one
        code version. No colour-pitch run on the same code
        (`OSB_FIELD=colour`), so the "before" is still the old caches.
        The 33/46 baseline quoted elsewhere (rec3 20, rec4cal 9) is
        three lower; not traced, probably pass A caches made before
        the fitted pitch.
        Checked in ballwin.py (2026-11-08): `OSB_DETECTOR_COREML=<folder
        of the b1 and b8 fp32 exports>` (run with `--with coremltools`)
        swaps the detector for Core ML, batch 8 for calls over 6 crops,
        batch 1 otherwise. On the 451 tiles in ballwin-sized calls it
        matches `predict()` 150/150 (confidence within 0.00003), 29.8 vs
        48.8 ms per crop including preprocessing and the copy. On the
        must-see clips, same settings as the crop variant, back to back:
        rec3 seg 3 237 -> 157 s, rec3 seg 9 301 -> 227 s, rec4 10:00-20:00
        1355 -> 888 s (detector 21.9 -> 13.9 min); the ball stage is
        25-35% faster overall. Candidate files hold the same values,
        apart from 36 of ~104k that differ in the last rounded digit
        (up to 0.01); play boxes 33/46 and seg3 / seg9 labels 44/53 and
        24/37 for both.
        Roles too (2026-11-08): the wrapper moved to
        `detect.CoreMLDetector` and also takes uint8 RGB tiles;
        `OSB_PEOPLE_COREML=<folder of the stock model's fp32 exports>`
        (footage/onnxbench/people_fp32) in roles.py. On the 451 tiles in
        calls of 8 at roles' 0.4: all 2,253 detections (1,771 people)
        match, same classes, confidence within 0.001; 28.8 vs 40.4 ms a
        tile (always full batches of 8, where PyTorch is at its best).
        On the must-see clips: rec3 seg 3 730 -> 500 s, seg 9 679 -> 481
        s, rec4 10:00-20:00 at 4 fps 1346 -> 949 s (detector 21.6 -> 15.0
        min), 29-32% faster; the same people (113,837 both ways) and the
        same role tallies apart from one person in seg 9 (B -> other);
        play boxes 33/46 for both. Not yet tried: a full game, the
        render running alongside.
        Now the default on a Mac (2026-11-08): `detect.coreml_detector`
        exports fp32 on first use (~10 s a batch size) to
        ~/Library/Caches/opensportsball/coreml, keyed by the checkpoint
        (size, mtime) and rfdetr's version, and falls back to PyTorch
        with a message if anything fails. `OSB_DETECTOR_COREML` /
        `OSB_PEOPLE_COREML` = "0" keeps PyTorch, a folder uses the exports
        there. coremltools is in both scripts' dependencies on macOS
        only. Checked with plain `uv run` on a 20 s clip: ball
        candidates byte-identical to PyTorch, roles the same people and
        roles; a bad folder falls back.
        The ONNX Runtime CPU figure (~5.8x slower than the GPU) is a first
        hint for a machine without a usable GPU.
      - Pieces rendered at game.mp4's height on NVIDIA, and joined as
        they are (2026-11-16). The final step scaled the 1080p render up
        to 1440p: a decode and an encode of the whole game with little
        else on the GPU busy (598 s for 30 minutes). `follow.py` now
        renders at the height fullgame.py hands it (`OSB_RENDER_HEIGHT`;
        accel.render_height: the game's own height on NVIDIA, 1080p
        elsewhere, where it is not measured). 1440p has no more detail
        either way (the 4K source is ~26 px a degree). Three chunks of
        the 2026-11-11 game on a g5.xlarge, against the run before it:
        chunks 3,143 -> 3,382 s (pass B's render 206 -> 296 s on the
        first, its encode 53 -> 90 s; pass A and the path the same),
        join 598 -> 239 s, game step 3,741 -> 3,620 s; game.mp4 is the
        same 10.16 GB (45 Mbit/s). `OSB_RENDER_HEIGHT=1080` is the old
        way (not run on the GPU since). Nobody has watched the 1440p
        render yet.
        The 239 s was three writes of the video (pieces -> video.mp4 ->
        game.mp4, then the index moved to the front). Pieces at
        game.mp4's height now go straight into it from the list, with
        no video.mp4 (also a 1080p game's, on any platform); the disk
        check counts that (~49 GB for 100 minutes still).
        Pass B's frames are written to the encoder by a thread of its
        own (follow.NV12Encoder), which also copies them down from the
        GPU: that hand-off held the render loop for 104 s of a busy
        chunk at 1440p (12 s copying, 92 s writing; 61 s at 1080p) with
        the GPU idle. Same bytes in the same order; a failed encoder
        now fails the pass.
        The same three chunks with both (2026-11-16): join 239 -> 185 s
        (one write and the index's rewrite, about half each), the
        follow pass 815 / 795 / 565 -> 720 / 700 / 495 s (the loop
        waits 2-15 s a chunk for the encoder; its thread is busy
        100-155 s), chunks 3,383 -> 3,276 s (ball and roles, 1,015 and
        1,065 s, are the longer side of the second and third), game
        step 3,620 -> 3,460 s, mean GPU use 73 -> 78%. game.mp4 is the
        same size to the byte as the run before (contents not
        compared). The follow pass is still 25-50 s a chunk slower than
        at 1080p, all in pass B's render.
      - The detectors as TensorRT engines (2026-11-17, g5.xlarge A10G,
        TensorRT 11.5, rfdetr 1.12's export; `OSB_DETECTOR_TRT`,
        detect.TrtDetector: one engine per batch size, each replayed as
        a CUDA graph, built on first use). The same three chunks of the
        2026-11-11 game, against the compiled fp32 ball detector and the
        fp16 people detector at 64 crops a call (production's settings),
        one run each. Minutes in the network per chunk:

        | | ball | people |
        |---|---|---|
        | production's settings | 2.8 / 5.0 / 6.1 | 1.6 / 1.7 / 2.1 |
        | TensorRT fp32, batches 1, 2, 4, 8 | 3.0 (first chunk only) | - |
        | TensorRT fp16, ball at 1, 2, 4, 8, people at 8 | 1.0 / 2.0 / 2.2 | 1.4 / 2.3 / 2.3 |

        At full precision TensorRT is no faster than the compiled
        detector, and 0.4% of frames differ. In half precision the ball
        network is 2.5-2.8x faster and the ball pass 3.8 / 7.3 / 8.9 ->
        2.0 / 4.3 / 4.5 min, but 12-23% of frames differ from the
        baseline's and the camera's aim is over 10 degrees away in 3-8%
        of frames: the same cost fp16 had in PyTorch, not through the
        must-see bench. The people engine at 8 crops a call (4,800 calls
        a chunk) is slower than PyTorch's fp16 at 64; a 64-crop engine
        could not be built in the job's 14 GB (the first run was killed
        there). The game step: 2,866 -> 2,656 s, with 276 s of engine
        builds in the first chunk (69-78 s for a first fp16 engine,
        35-47 s for the next sizes; fp32 21-25 s each) and the chunks now
        waiting for the follow pass or roles.
        Nothing says TensorRT's fp16 is closer to fp32 than PyTorch's
        was (9-18% of frames then, against the uncompiled fp32 detector):
        the same rounding, compounded the same way by a pass that looks
        where it last found something. It found a judged ball on the
        pitch in 1-5% fewer frames a chunk than the baseline (4,950 /
        2,833 / 2,220 against 5,005 / 2,972 / 2,255). What differs is
        the price: PyTorch's fp16 cut the ball network 10-20%, this
        2.5-2.8x. From these runs, the ball on TensorRT fp16 with people
        left on PyTorch would take the three chunks from about 40 to 33
        minutes (not run).
        Not taken further (2026-11-17). The switch stays in detect.py,
        off, but the image does not carry TensorRT: it took the image
        from 3.7 to 7.8 GB. To run it again, `rfdetr[tensorrt]` in
        packaging/cloud/requirements.in (pinned then: tensorrt 11.5.0.63,
        onnx 1.23.2, onnxruntime-gpu 1.32.0, polygraphy 0.53.6,
        onnxconverter-common 1.16.0); without it the stage says TensorRT
        is unavailable and uses PyTorch. Engines are kept for the job
        only (OSB_TRT_CACHE), so every job would build them again. If it
        is picked up: the must-see bench on the fp16 ball engine first;
        untried, a build that keeps some layers in fp32 or rfdetr's int8
        export, and a people engine at 64 crops built with more memory.
        The fp16 run's job failed after the game step, sending the result
        to S3 (botocore's UnseekableStreamError on a retried upload in
        cloud.py); not looked into, and not the detectors.
      - A whole game on a Spot instance, profiled (2026-11-19, rec9, the
        2026-11-18 game, 96 min; image v14, engine `5cd6c0e`; job
        `e3c256d6`; one run). Prepare on a g5.xlarge (A10G, $0.70/h),
        the tap refit on Fargate, the run on a g6.xlarge (NVIDIA L4,
        $0.71/h; the first job on an L4). No reclaim.

        | | seconds | what limits it |
        |---|---|---|
        | prepare: wait for an instance / boot to start | ~660 / 164 | Spot capacity |
        | prepare: sync / pitch / lens fit / goals / review | 378 / 398 / 60 / 40 / 4 | CPU; the GPU at 0% throughout |
        | refit (Fargate, 2 vCPU) | 57 | |
        | run: wait for an instance / boot to start | 1,805 / 175 | Spot capacity |
        | run: footage from S3 (50.8 GB) | 375 | disk: 135 MB/s |
        | run: kit sample / kits | 148 / 48 | CPU (ffmpeg) / GPU |
        | run: ball and follow, 10 chunks | 10,166 | GPU 88%, CPU 70% of 4 |
        | run: join into game.mp4 (32.5 GB) | 1,153 | disk: CPU 3%, GPU 0% |
        | run: video to S3 | 251 | disk: 129 MB/s |
        | run, whole job | 12,157 (3 h 23 min) | |

        - The scratch disk was the root volume, not the instance's
          NVMe drive: the profile reads `/dev/nvme0n1p1`, 215 GB, on
          both instances. The launch template's version 2 has the
          mount (opensportsball PR 47), but the compute environment
          asks for `$Default`, which is still version 1, so no GPU job
          has had the fast drive. gp3's default 125 MiB/s is what the
          download, the join and the upload all ran at: 1,779 s, 15% of
          the job. The join reads and writes the 32.5 GB twice (the
          copy, then the index moved to the front), ~130 GB at that
          rate. The compute environment now takes the template's latest
          version (deployed 2026-11-19); no GPU job has run since, so
          the mount itself is untried: read `machine.scratch` in the
          next job's profile and measure again.
        - The ball stage (with roles) sets the pace: 1,015-1,115 s a
          10-minute chunk with the follow pass beside it, 700 s for the
          first chunk on its own. The follow pass takes 725-765 s and
          then waits. On the A10G the 2026-11-11 game's chunks took
          1,015 and 1,065 s (2026-11-16), so the L4 is no slower here,
          on another game. CPU seconds: follow.py 10,451, its ffmpeg
          6,459, ballwin.py 5,864, roles.py 3,423 (2.6 of 4 cores over
          the step). GPU memory peaks at 7.3 of 23 GB, the hardware
          decoder at 11% and encoder at 8% mean: neither is a limit.
        - Prepare never touches the GPU (15 min of CPU work), yet it
          waited 11 min for a GPU Spot instance and paid for one. On a
          CPU queue it would start in about a minute, as the refit does.
        - Waiting for Spot was 41 min of the evening against 3 h 38 min
          of work: `UnfulfillableCapacity` repeatedly, and g5 asked for
          in us-west-2d, where it isn't offered. Quota is one instance.
        - Cost: about $2.45 for the run's instance (3.44 h) and $0.25
          for prepare's.
        - The video: 32.5 GB, 45 Mbit/s, as set for 1440p. The camera
          aimed at the ball in 55% of frames (47-69% by chunk), the
          ball detected in 34-54%. Nobody has watched it yet.
        - The lines-only pitch fit was wrong in the cloud (94.9 x 68.5
          m), so the untapped lens fit was refused, rightly; with the
          Mac prepare's 15 taps the refit took the fit (focals 740.7 /
          714.9 -> 747.6 / 727.1, taps 2.1 / 10.1 -> 0.9 / 6.3 px,
          pitch 101.4 x 59.8 m).
      - Peak memory (2026-11-07, rec7 2-minute clip, `footprint` sampled
        every 2 s, GPU included): ball 5.2 GB (Python 4.3, GPU 3.1; each
        ffmpeg decoder ~0.6), roles 3.4 GB (GPU 1.2), render 3.3 GB (GPU
        1.0); ball stage and render overlapped 8.4 GB, with the render 2x
        slower (89 -> 171 s) and the ball stage 9% slower. Levers if a
        smaller cloud GPU needs them: smaller detector batches, fp16, the
        NV12 crop above, running the stages one after another. The render
        keeps per-frame data, so check its peak on a full 10-minute chunk.
      - Run-to-run variation (2026-11-15, rec8, the whole game twice by
        the Mac app 0.1.8, engine `ed0d4d4`, same footage, pitch answers
        and features `goalkick,goalframe,unsure,ball,goalin,ballhold,
        roles,kickoff`; the second run after deleting `fullgame/`,
        `detect/` and `follow/`; first run 2026-11-14 12:38-17:33, second
        23:57-04:57). The roles files are byte-identical in all 10
        chunks. The ball candidates are not: 33,439 of 59,713 frames
        (56%) hold different detections (35-69% by chunk); in 7,821 of
        those the boxes are the same and only scores differ (the first
        frame's judge score is 1.0 in one run, 0.996 in the other). The
        camera follower turns that into different games: rec8's 10
        missed-play boxes score 0/10 on the first run and 4/10 on the
        second (15:02, 17:39, 1:02:04, 1:03:02 at 100%; 13:11 0 -> 57%).
        Of the six still missed, the camera is in `lull` at 13:11, 14:51
        and 17:33, has no tracked ball at 13:28 (`ballhold`) and 1:04:27
        (`hotspot`), and at 54:37 follows a tracked ball outside the
        box (labelled since, `labels_seg11-136`: the user's reading is
        that the tracker was on a wrong detection; the real ball
        crosses Main's frame right to left and leaves it by 54:41). Not found: where the ball stage's difference starts (the
        Core ML detector, the judge, or the decode). Until it is, a
        must-see score from one full-game run can move by this much
        with no change at all. First run's candidates, camlog and paths:
        `footage/rec8/{detect,fullgame}`; second run's: the app's game
        folder, paths also in
        `footage/rec8/playeval/*/paths/fullgame_2026-11-15.json`.
      - Look-ahead to the next tracked ball (2026-11-15, `follow.py`
        feature `ahead`, off by default). After every rule has set its
        per-frame aim: a frame without the ball whose rule is `lull` or
        `ballhold`, with the ball tracked again within `AHEAD_S`, drops
        that aim; the run of dropped frames is filled by a straight line
        (aim, tilt, width) from the frame before it to the frame after
        it. `aheadhot` drops `hotspot` and `unsure` frames too. Scored
        with `playbench.py` on rec8's 16 missed-play boxes (six added
        that day: 9:29, 9:44, 11:31, 12:18, 13:13, 13:42), features
        `goalkick,goalframe,unsure,ball,goalin,ballhold,roles,kickoff`,
        on each full-game run's ball candidates (`footage/rec8`, and
        `footage/rec8-run2` whose `detect/` links to the app's game
        folder). First run's candidates: baseline 2/16, `AHEAD_S` 1 s
        2/16, 2 s 2/16, 3 s 4/16 (gained 13:13 and 1:02:04, 65 -> 100%).
        Second run's: 4/16, 5/16 (17:33), 5/16, 7/16 (13:11 57 -> 100%,
        13:13). No box lost in either; median width 50 deg throughout.
        `aheadhot` captures the same boxes (9:29 reaches 24% at 3 s).
        Still missed at 3 s on both: 9:29, 9:44 (`goalkick`), 11:31 (a
        20 s lull), 13:28, 14:51, 54:37, 1:04:27. Standard bench with
        `peoplesurge`: 29/41 with and without `ahead,AHEAD_S=3` (rec3
        20/26, rec4cal 9/15, every moment the same). Longer, on the
        second run's candidates only (the user's word: the first run
        had a processing flaw): 4 s 6/16 (12:18 at 95%, 14:51 at 19%,
        and 17:33, gained at 1-3 s, back to 0%), 5 s 8/16 (12:18 and
        14:51 at 100%; 17:33 still 0%: the lull before it holds 42.6
        deg and the ball returns at -58 deg, so a longer ramp starts
        from farther back). `aheadhot` the same boxes (9:29 52%,
        1:04:27 31% at 5 s). Standard bench at 4 s and 5 s: 28/41, one
        rec3 moment lost (`seg3-225`'s first, clip 0:02.5, 100 -> 90 -> 76%). Not
        tried: a speed or distance limit on the jump, interpolating on
        the pitch instead of in camera angles.
        With the fitted pitch in pass A (2026-11-16, main `38d6771`,
        pass A redone on `footage/mainbench/`), `ahead,AHEAD_S=3`
        changes no score: rec8 13/16 with and without, standard bench
        36/46 with and without (rec3 21/26, rec4cal 11/15, rec7 4/5),
        every moment's share the same. It still fires: 34-574 frames
        a clip become `ahead` (88-383 of 18,000 on rec8's four) and
        the aim moves by up to 17 deg, but not at a boxed moment;
        on rec7's clip it never fires. So the rec8 boxes it gained
        above (2 -> 4, 4 -> 7) were probably lulls the colour pitch
        caused, which the fitted pitch fixes without it (not checked
        box by box).
      - Lower running threshold (2026-11-15, `play.RUN_SPEED=1.5`
        instead of 2.5 m/s; the one constant sets who counts as running
        for lulls, the hotspot's pool, the zoom and the surge). rec8's
        16 boxes on the second run's candidates: 8/16 against 4/16
        (gained 13:11, 13:13, 13:42, 17:33; 13:28 at 43%), nothing
        lost. With `ahead,AHEAD_S=3` on top: 8/16, the same boxes
        (13:28 back to 0%): the two changes fix mostly the same lulls
        and don't add up. Standard bench with `peoplesurge`: 27/41
        against 29/41, with or without `ahead` (rec3 17/26: three
        captured moments fall to 52-90%; rec4cal 10/15: two gained,
        one lost at 9%). Median width 53 / 55 deg against 55 / 58.
        For lulls only (`LULL_RUN_SPEED=1.5`, a new constant, 0 =
        `play.RUN_SPEED`; hotspot, zoom and surge stay at 2.5): rec8
        the same 8/16 and the same boxes, with or without `ahead` at
        3 s, so all of rec8's gain is from fewer lulls. Standard bench
        still 27/41 (rec3 18/26: two captured moments fall to 16% and
        53%; rec4cal 9/15: one gained, one lost at 48%), so the losses
        are lulls that were holding the right aim, not the hotspot.
        `LULL_RUN_SPEED=2`: rec8 4/16 (the baseline's boxes; 7/16
        with `ahead` at 3 s, as `ahead` alone), standard bench 26/41
        (rec3 18/26, rec4cal 8/15), worse than either 2.5 or 1.5.
        rec7's 5 boxes (in the standard bench from this day: 46
        moments, baseline 33/46): 4/5 for the baseline, `ahead` at
        3 s, and `LULL_RUN_SPEED` 2 and 1.5 with and without
        `ahead`, every moment the same. So on 46: baseline 33,
        `ahead` 3 s 33, lull 2 m/s 30, lull 1.5 m/s 31.
- [ ] Measure how much lead-in a must-see moment needs (asked
      2026-11-18, to see whether the play bench could run on short
      windows round its 62 moments instead of whole 10-minute clips:
      104 minutes of game, 52 GB of video). No video needed: from each
      clip's pass A cache, ball candidates and roles in
      `footage/bench-cache/`, plan the path again from 30, 60, 120 and
      300 s before each moment (slice the three by time; `plan_path`
      takes pass A's detections and the clip's start) and score the
      moment's boxes as `playbench.py` does. The answer is the shortest
      lead-in at which all 62 verdicts, and each moment's coverage to a
      few points, match the whole-clip run. From the rules, about a
      minute is expected: pass A's background warm-up 20 s
      (`WARMUP_S`), the longest look-back 15 s (`GK_RECENT_S`; the goal
      end 10 s, a restart framing up to 12 s, no goal kick for 8 s after
      a kick-off), and up to ~10 s for the pan cap (20 deg/s) to cross
      the field from a cold start. One rule can't run on a short window
      as it is: loiter drops the touchline stretches occupied in 10% of
      the clip's frames (`LOITER_FRAC`), which in a minute is one
      player's wait at a throw-in; measure it with the whole clip's
      loiter stretches passed in, and say how long a window it needs on
      its own. Not measured is the warm-up itself (the caches are made
      after it): that needs pass A rerun from video on a few moments.
      If short windows hold, the bench's video could shrink by a third
      or more; the baselines would be remade (docs/BENCHMARKS.md).
- [ ] Follow cam speed, further ideas (a full game is ~2.5 h locally
      today, half in each pass):
      - Profile (2026-11-08, rec7 0 2084.88 600, follow.py alone on the
        M2 Pro, GPU-synchronised timers patched in from outside, no source
        changes): 18.4 min for the 10-minute chunk, against ~25 min in
        fullgame.py next to the ball stage (pass B 28.3 ms a frame alone,
        44.6 ms there). Pass A 524 s: warp+blend 300 s (16.1 ms, of it
        the uploads 2.2), seam 134 s and background 60 s on the CPU,
        blobs 31 s. Path 44 s. Pass B 531 s, per frame:

        | Step | ms | share |
        |---|---|---|
        | Blend: weights 2.2, two-band lowpass 3.9, blend 3.5 | 9.6 | 34% |
        | Grids: project, upsample to full size (3 channels, fp32), normalise; both phones | 8.5 | 30% |
        | Upload two 4K NV12 frames | 4.0 | 14% |
        | Geometry (directions, seam offset) | 2.0 | 7% |
        | `grid_sample`, both phones, Y and UV | 1.5 | 5% |
        | Gain 1.3, pack 0.7, copy to CPU 0.6, encoder pipe 1.2 | 3.8 | 13% |

        The sampling itself is cheap; the time is many full-frame (1080p)
        elementwise steps, each a pass over GPU memory. First tries, in
        PyTorch: upsample the coarse grid in fp16 with two channels and
        the validity mask at coarse size; the lowpass from a smaller
        image; fewer intermediate tensors in the blend. Then one fused
        kernel per pixel (Metal on the Mac, the PyTorch path kept for
        CUDA), with the decoder's frames used in place (IOSurface) rather
        than copied up.
      - Pass A (detection, seam) at 10 fps, reusing results for the frames
        between: about a third of its cost. Check that the seam's player
        margin still covers fast play near the overlap.
      - Pass A's panorama: scale on the GPU in the decoder (`scale_vt`)
        instead of in software; download it smaller (luma only, or half
        size) or move background subtraction onto the GPU.
      - Seam search in compiled code (numba) or on the GPU instead of a
        Python loop over rows.
      - Fixed mount: precompute a direction -> source pixel lookup once per
        game, so per-frame geometry is a lookup into it.
      - Fuse the render's elementwise steps (`torch.compile`, or a custom
        Metal/CUDA kernel); render in fp16 throughout.
      - Run passes A and B concurrently (B lagging A by the path's
        smoothing window), so decode and GPU work overlap across passes.
      - In the cloud: NVDEC/NVENC and CUDA on the Batch GPU instance, and
        split a game across instances by segment.
- [ ] Clap test on the mount: confirm audio sync also aligns video (each
      phone's audio-to-video offset in the file is assumed equal).
      Indirect check (2026-10-15, unverified): matching motion across the
      overlap agreed with the audio offset within ~1 frame where it
      correlated clearly (4 of 9 probes), noise elsewhere. Capture-side,
      untested: the phones expose up to half a frame apart and the
      upside-down phone's rolling shutter runs the other way (60 fps or
      both phones the same way up would shrink both).

## Phase 3: processing pipeline

- [x] Engine commands for the Mac app and the cloud job (`engine.py`,
      main repo `docs/MAC-APP-PLAN.md` step A), 2026-11-09: `prepare`,
      answers as files, `run`, `status`; platform choices in `accel.py`.
      rec7 from a fresh copy, with a stop and resume, to `game.mp4` with
      no hand edits (FINDINGS section 7).
- [x] The engine for a script or a model with no app (main repo
      `docs/MAC-APP-PLAN.md`, "Using it without the GUI"), 2026-11-10:
      every question says in words what is asked and how to answer
      (`ask`, `howToAnswer`); each pitch keypoint has a close-up with the
      fit drawn on it and each kit group one contact sheet; `questions`
      prints what is pending as one document, `answer` writes an answer
      from flags (a keypoint as a pixel of its close-up, groups by
      number), checked against the question, with sharing off unless
      asked for; `status` names the next command
      ([ENGINE-AGENTS.md](ENGINE-AGENTS.md)). Questions written from
      rec7's pitch and kit groups read well as pictures; unit tests only
      otherwise.
  - [ ] Not yet tried: a model answering a whole game's questions
        unaided (does it mark keypoints within a few pixels? does it
        judge the kit groups as a person does?), scored against the
        answers given by hand on rec4, rec5 and rec7.
- [x] Engine side of the checks and contributions (step B), 2026-11-09:
      `label ball` / `label moments` sets from a finished game, label
      answers stored as `labels.json` / `boxes.json`, `share` lists per
      result. On rec7: 50 ball frames across all 10 chunks, a moments set
      with the camera's view at each moment, four share lists (pitch
      10 MB, kits 417 crops 1.6 MB, ball 8.6 MB, moments 2.9 MB).
- [ ] The frame stream runs behind the times its frames are filed under
      (found 2026-11-20; `footage/ballmiss/stream_offset.py`, which
      matches `follow.game_stream`'s frames against `labelset.grab`'s,
      the clock label pictures are on). Two parts. One video frame
      (1/30 s) of lateness throughout: cause not confirmed (the fps
      filter's grid starting at the first decoded frame is the guess).
      And at each segment switch `game_stream` sends
      `round((duration - t) * fps)` frames and starts the next segment
      at 0, so the frames after it are filed up to half a frame step
      (0.05 s at 10 fps) early or late, adding up over the switches of
      one stream. Measured on rec3: seg3 clip Main +1 before the switch,
      +2 to +3 after; full game from 4800 s Main +1 before, 0 after;
      Secondary up to a frame more after a switch (not explained).
      Scores don't move (labels looked up 1-3 video frames earlier:
      seg3 41/48 throughout, rec3 `labels` 115-119 of 152), and every
      stage reads the same function, but two readers that start their
      streams at different places or rates (the ball stage's 10 fps
      chunks, the render) can be up to ~0.1 s apart: not measured in a
      real run. It also put the incident sheets' boxes off fast balls
      and leaves up to one detector frame of error in the judge's clip
      negatives.
      - Carry the remainder over a switch (start the next segment at
        the true time, not 0), so nothing accumulates.
      - Find the cause of the constant frame and pin the stream's grid
        (as `phase0.frame_at`'s `start_time=0` does).
      - Every candidates file, people cache and bench baseline shifts
        and must be remade (hours of ball stage per game): do it with
        the next detector or judge retrain, not on its own.
      Done when `stream_offset.py` reads 0 for both phones before and
      after a switch on rec3, and the bench is re-baselined.
- [ ] Retrain and bench with unmarked off-pitch suggestions left out of
      the negatives (`balldata.py`, `balljudge.py data`, 2026-11-11;
      TESTING-PROCESSING.md section 3). Untested: no model has been
      trained on data built this way. It removes 41-87% of the hard
      negatives on the random sets, so compare against
      `OSB_OFF_PITCH_NEG=1` data before the standard detector or judge is
      replaced: held-out labels (`ballheat.py`), wrong suggestions per
      frame just outside the lines (cones, bags, bottles within the
      tracker's 10 m margin), and the must-see bench. The judge's crop AP
      is not comparable across the change (its test negatives change
      too). Stray balls inside the lines are not covered: the app stores
      one ball per picture ("Can't tell / Multiple balls" for those), and
      marking several would need the app, the answers schema and
      `engine.py label` to change.
      Benched 2026-11-13 (`footage/ab_offpitch/`): a detector and judge
      trained on data built this way (rec3 + rec5 x3 + rec6 x2, as the
      standard pair) against the standard pair, both scanned with today's
      ballwin.py. Not adopted. rec3 held-out seg9 found 24 -> 18/37,
      wrong 2 -> 7, a ball placed at 0 -> 3 of 12 "none" moments; seg3
      44 -> 43/53, wrong 2 -> 3; must-see boxes rec3 23 -> 19/26, rec4cal
      11 -> 13/15 (34 -> 32/41); ball path rec6 55 -> 62% of frames, rec5
      43 -> 47% (unchecked: no held-out labels there). The new detector
      has a candidate on the real ball as often (28 against 27 of 37
      moments) but makes 20-85% more candidates per frame, and all 7
      wrong answers are on the pitch, 13-77 m from the ball: 4 are
      moments neither detector saw the ball, where the standard pair
      says nothing. Confident candidates 0-10 m outside the lines: rec3
      2-6 -> 18-30 per 100 frames, rec4cal 5 -> 8-11, rec6 5 -> 13, rec5
      7 -> 25. Judges swapped on seg9: standard detector with the
      new-way judge 24/37 wrong 2; new detector with the standard judge
      22/37 wrong 3, with a judge retrained the old way 18/37 wrong 9.
      No detector was retrained the old way, so run-to-run noise is not
      ruled out. Likely cause: the left-out suggestions were also most of
      what taught "small and bright but not a ball" (rec3 hard-negative
      tiles 479 -> 309, rec6 259 -> 53).
- [ ] Triage the unmarked off-pitch suggestions (`offpitch.py`,
      2026-11-13): 1,596 on the random sets (rec3 865, rec5 38, rec6
      693) in about 370 spots, as the phones don't move. Each gets a
      verdict: "ball" (a positive), "not" (a negative again) or "unsure"
      (left out as now). Drafts by Claude from contact sheets: rec3 233 /
      391 / 240, rec5 17 / 19 / 1, rec6 74 / 332 / 287; they gave the same
      object different verdicts from frame to frame (one rec6 spot: 54
      ball, 17 not, 17 unsure), so only verdicts reviewed on the page
      (`offpitch_page.py`) are used in training. Then rebuild, retrain
      and bench as above. Motion candidates off the pitch (the judge's
      data: 22,578 on rec3) are still left out. Many of rec3's are spare
      balls by the bags on the near touchline, which the standard models
      learnt as "not a ball".
      Reviewed 2026-11-13, all four sets: rec3 412 ball / 433 not / 20
      unsure, rec5 20 / 18 / 0, rec6 125 / 415 / 153, rec7 `labels_seg6`
      59 / 385 / 2. Repeats of one spot are capped (`balldata.py`
      `plan_verdicts`: verdicts of one phone within 8 px are one spot; at
      most 10 frames of a spot count; a ball spot stays on one side of
      train / valid; a ball not used is hidden, and one marked 5+ times
      is hidden in the frames without a verdict too). rec7's last 40 s
      are now held out (`holdout.py mark ... seconds`; 20 of 60 moments,
      17 with the match ball) and the rest trained (detector x3, judge
      x4). One detector run (early stop at epoch 14, best epoch 6) and
      judge run "a" of two, against the standard pair, ballwin scans:
      | | standard | capped triage |
      |---|---|---|
      | rec3 seg9 (held out) found / wrong of 37 | 24 / 2 | 23 / 6 |
      | rec3 seg9 ball placed at 12 "none" moments | 0 | 4 |
      | rec3 seg3 found / wrong of 53 | 44 / 2 | 41 / 4 |
      | rec7 held-out moments found / wrong of 17 | 0 / 0 (7 / 0 judge off) | 8 / 6 |
      | rec7 trained moments found / wrong of 35 | 0 / 0 (18 / 2 judge off) | 30 / 1 |
      | must-see boxes rec3 (26) | 23 | 18 |
      | must-see boxes rec4cal (15) | 11 | 15 |
      | ball path, share of frames, rec6 / rec5 | 55% / 43% | 55% / 49% |
      | candidates per 100 frames, rec3 seg9 | 121 | 399 |
      Not adopted: no gain on anything held out, more wrong answers, 2-3x
      the candidates (so slower window scans). The judge now accepts
      rec7's ball, but only the moments it trained on improved. Without
      its judge the capped detector places a ball at all 12 "none"
      moments of seg9 (standard 5). Not ruled out: run-to-run noise (one
      detector per arm), and an early stop that may have come too soon.
      The capped judge on the standard detector's candidates
      (`balljudge.py clip`, no rescan) is the better pair: rec3 seg9 24
      found / 3 wrong (4 of 12 "none" moments placed), seg3 43 / 2, rec7
      24 of 52 found with 0 wrong (held-out 7 / 0 of 17, trained 17 / 0
      of 35), where the standard judge finds 0. Ball path, share of
      frames: rec6 55 -> 59%, rec5 43 -> 42%; usable candidates 0-10 m
      outside the lines per 100 frames rec6 8 -> 13, rec5 13 -> 15. Not
      run on the must-see bench. (`balljudge.py clip` writes a file even
      when the clip's video is not on disk: check the "candidates
      judged" lines.)
      Adopted 2026-11-13 as the standard judge (`judge_v5`,
      `footage/models/README.md`, pinned in `packaging/cloud/models.json`);
      the detector stays. Still to do: the cloud image and the Mac app
      carry the old judge until they are built again.
      The video of rec3, rec4, rec5 and rec6 was gone from disk on the
      evening of 2026-11-13 (folders emptied 11:12, cause unknown);
      fetched again for the scans.
- [ ] The standard judge doesn't know rec7's yellow ball (until
      `judge_v5`, standard since 2026-11-13, which finds it in 24 of 52
      labelled moments with the standard detector; the full game is not
      rerun): run from a
      fresh copy with the standard models, the camera aimed at the ball
      31% of chunk 0 and 0-2% of every other chunk (`ballAimShare`
      0.035); rec7's own judge_v4 gave 28-64%. The detector still finds
      the ball (6 of 8 sampled no-judge suggestions are on it); the
      judge rejects it. Bench judge_v4 (rec3 + rec5 + rec7) as the
      standard on rec3, rec4cal and rec6. The app now offers ball labels
      early (2026-11-10): `run` emits a `ball` event per followed chunk
      with `ballLow` from the second (under 10% over the chunks after the
      first; a threshold from this one game, to check on more), `status`
      lists each chunk (`chunkDetails`), and `label ball` works while the
      game is still running. `label ball` now fills a set
      from the detector's candidates without the judge when the ball
      path is thin (`judged: false` in the set).
- [ ] Pitch check: the keypoints the user can mark are all on the far
      side and the ends (corners, boxes, halfway far end, circle, post
      bases), so a wrong near touchline can't be corrected. On rec4,
      after the taps the far side sat on the paint but the near
      touchline was ~1.7 deg off under the camera (the field drops away;
      no flat fit holds both). Add near-side points (the halfway line's
      near end, the near corners) and the curvature term.
- [ ] Engine on rec4 and rec5 (step B's "done when"), 2026-11-09, fresh
      copies, first chunk rendered:
      - rec4: prepare 13.6 min. Pitch: lines-only fit wrong (near
        touchline far off); one tap round fixed the far side (104.1 x
        60.8 m, camera 3.27 m) but not the near touchline (below). The
        fixture's taps were made under the old calibration and sat ~2
        deg off the new panorama (a tilt); moved by matching each tap's
        patch (scores 0.83-0.99). Kits: k=8 put white with red and white
        with yellow, and proposed red against red (purity 0.837); after
        split, 10 groups, merged to white (6) against red (2), the
        yellow referee and a mixed group marked (0.969). Run: 47 min for
        the chunk, ball stage 9.2 min, aim at the ball 60%. Untouched.
      - rec5 (Pixel + iPhone): stops at the pitch step,
        `calibration_failed` (the stitcher can't match the phones: 0/8
        pairs, as when rec5 was first processed; its cameras were set by
        hand). The engine now names this failure instead of "pitch
        failed (exit 1)". With rec5-game's hand-made `cameras.json`
        copied in (the one hand edit), the rest ran: lines-only fit 105.1
        x 64.3 m; with rec5-game's 11 taps 104.4 x 65.4 m, goals at the
        boxes' centres. rec5-game's saved tap fit is 88.3 x 59.3 m from
        the same taps: not explained. Kits: the soft iPhone half blurs
        the crops; split then merge to blue against white, purity 0.772
        then 0.645. A per-phone-model lens table (FINDINGS section 1) is
        what would let rec5 through untouched.
        The joint fit (`jointfit.py`, PR #21) doesn't replace the stitch:
        it starts from phase0/cameras.json. Tested 2026-11-09 from rough
        cameras with no stitcher instead (each phone's tilt and roll from
        the manifest's gravity sensor, focal from `lenses.json`, the two
        phones N deg apart, Main left or right), rec5-game's 11 taps
        (pitch/taps_src.json) and START_POSE at 1.9 / 3 / 8 m, ~10 s a
        fit: from 80-84 deg, Main right, taps 1.0-3.5 px median, 17-30 px
        worst, fitted 80-83.5 deg apart (the hand cameras: 81.0); the fit
        from the hand cameras gives 2.9 / 45.2. The fit keeps the start's
        angle (70 stays 70, worst tap 77-85 px; 90 stays 90, 60-91 px)
        and the wrong side diverges, so a grid over side and angle,
        keeping the lowest tap error, finds both. Pitch from the good
        starts 96-103 x 62-64 m against the hand start's 88.7 x 59.4:
        rec5's yellow paint isn't found in the phones' backgrounds (paint
        median 40 px, the truncation, in every fit, the hand start's
        too), so the fit is the taps' alone and rec5's size stays
        unsettled. Fallback for the engine: when the stitch fails, rough
        cameras (side from the seam's continuity, or ask) for the
        panorama the user taps on, taps required, then the joint fit over
        a grid of angles. Built 2026-11-09 (on top of PR #21): engine
        prepare asks which phone is on the left (the panorama both ways), `jointfit.py
        rough / search / install`, the pitch question's approveAllowed;
        on rec5's taps the search picks 80 deg, fitted 80.8 (hand 81.0),
        taps 2.7 / 19.8 px, in 2 min. End to end on a 4-segment copy of
        rec5 (segments 2-5, untouched): prepare 26 s to the cameras
        question; with "secondary on the left" the rough lines fit 108.9
        x 67.4 m and kits as usual (8.5 min); with rec5's 11 taps (placed
        where they fall on the rough panorama) the search took 88 s and
        picked 80 deg, fitted 80.6, taps 3.2 / 17.5 px, pitch 100.6 x
        64.2 m, 2.67 m up, the lines on the yellow paint; round 2
        approved. The question shows the panorama drawn both ways, not
        two stills: rec5's views cross, so side by side Main's inner edge
        looked like it joined Secondary's (it doesn't), while the wrong
        panorama shows two broken halves. Not yet run through `run`.
- [x] The packaged engine for the Mac app (step D), 2026-11-10, unsigned:
      `packaging/mac/` builds `osb-engine/` (CPython 3.12 from
      python-build-standalone, the 73 pinned packages, an LGPL ffmpeg 8.0.1
      with VideoToolbox and no Homebrew libraries, the code, schemas and
      models, RF-DETR's COCO weights): 1.5 GB, built in under 2 min after
      the first download. accel.py's OSB_PYTHON / OSB_FFMPEG_DIR replace
      `uv run` and the PATH's ffmpeg. As a clean Mac (`test_clean.sh`: empty
      environment, system PATH, a fresh home, model downloads off) on an
      8-segment copy of rec3: prepare 13.7 min to the questions (nothing
      downloaded, nothing written to the home folder), then one chunk of
      `run` in 52 min (ball 15.3 + roles 15.7 min on Core ML, converted on
      first use in ~25 s in all; render 20.4 min), game.mp4 1080p H.264 +
      AAC, 600 s, the intermediates deleted (2.4 GB). Found on the way:
      phase0.py's stitch preview and play.py used x264's `-crf`, which an
      LGPL ffmpeg doesn't have; both use accel.h264_args now.
- [ ] Sign and notarize the engine (needs a Developer ID Application
      certificate; packaging/mac/README.md), then test on a second Mac or a
      macOS VM. coremltools 9 warns it is untested with torch 2.11 (and
      with 2.15, the Mac engine's since 2026-11-16, FINDINGS.md): the
      exports worked, but pin torch to what coremltools supports if one
      ever fails (detect.py falls back to PyTorch, ~30% slower).
- [ ] The render waits on the ball stage about half of a game (44 vs 24
      min per chunk; roles is 15 of the 44). Run roles in a third worker,
      or alongside the ball stage, so a game takes ~6 h, not 8.5. Check
      the peak memory with all three overlapped (8.4 GB with two).
- [x] Disk: a game needs ~46 GB of output besides its footage at the end
      (rec7: pieces 11 GB, `video.mp4` 12 GB, `game.mp4` 23 GB at 1440p).
      Done 2026-11-09 (engine.py): `run` checks the free space it still
      needs first (remaining pieces + video.mp4 + game.mp4 at 16 / 33
      Mbit/s, ~49 GB for 100 min; `not_enough_disk`), and once game.mp4
      is as long as the chunks it deletes the pieces, video.mp4 and
      audio.m4a (job option keepIntermediates) and writes
      fullgame/done.json so a rerun doesn't render again.
- [x] Verify each segment's SHA-256 against the manifest on download.
      Done 2026-11-09 in the engine (prepare and run; `footage_corrupt`,
      exit 2), each file once (engine/verified.json, by size and
      modification time): 20 GB of rec3 in 6.4 s, the check again 0.3 s.
      The app's download (step E) should check too, to fetch a bad file
      again at once.
- [ ] Android footage: expect ~150 ms missing at every segment switch and
      start times that drift by that much per switch (see the gap-free
      recorder item in the main repo's backlog). Re-sync each segment to the other phone by audio
      cross-correlation rather than trusting `startedAtDeviceMs`, and
      tolerate the undecodable leading frames at the start of segments
      after the first.

## Phase 4-6

- [ ] Ball detection: fine-tune on youth-game footage; Kalman tracking;
      blended camera target.
- [ ] Investigate Roboflow Universe datasets for the ball detector
      (2026-11-09; https://universe.roboflow.com, search "soccer ball",
      "football", "ball"). Community datasets with ball boxes, mostly from
      TV broadcasts, some from fixed or amateur cameras (e.g.
      quince-imaging/soccerballdetector). Licence per dataset (often
      CC BY 4.0, some non-commercial or unstated) and label quality vary.
      Caution: FUT-HEROS found a broadcast-only fine-tune worse than the
      stock model on amateur footage (1/8 goals against 3/8).
      To find out:
      - Which sets are wide, fixed, full-pitch or amateur views like ours
        (ball a few to ~20 px), rather than broadcast close-ups; how many
        ball boxes each has; and whether the licence allows training a
        model we ship (CC BY / CC0 / Apache yes, NC no).
      - Label quality on a sample: missed balls, spare balls, boxes on
        boots or heads.
      - Uses, in order of risk: an extra test set (scored like
        SoccerTrack, never trained on), "not the ball" negatives from
        broadcast frames, then training data mixed with ours. Score any
        retrained detector on every held-out set (rec3 seg9, SoccerTrack),
        with and without the judge.
      - Record each set used in docs/DATA.md (External datasets) with its
        licence, version and what it was used for.
- [ ] Investigate SAM 3 as a teacher that auto-labels balls, to retrain
      RF-DETR on far more and more varied labels (2026-11-09). The
      standard detector is trained on 398 distinct ball boxes from three
      games (rec3 275, rec5 54, rec6 69; footage/models/README.md), few
      for fine-tuning; it still found the ball in 54% of SoccerTrack's
      frames, so the backbone carries and labels are the limit. The judge
      exists mostly to reject ball-sized look-alikes (white boots, line
      crossings, nets: 9 -> 1 wrong on rec3 seg9); enough labelled
      negatives could teach the detector that instead, and the judge
      doesn't carry to new footage (SoccerTrack: 3-4% of real balls kept).
      Prior art: FUT-HEROS
      (https://huggingface.co/build-small-hackathon/futheros-ball-rfdetr)
      tracked the ball with SAM 3 (video, text prompt "ball"), kept frames
      where an independent RF-DETR detection agreed within 35 px, then
      added SAM 3-only frames of the fast, blurred ball in flight; goals
      found on amateur footage 3/8 (stock) -> 7/8 -> 8/8.
      To find out:
      - Licence: SAM 3 is under Meta's SAM License (custom; said to allow
        commercial use with restrictions). Read it before its labels train
        a shipped model.
      - Does it hold our ball? Run it on rec3 seg3 and seg9, rec5 (orange)
        and rec7 (yellow) clips and score its track against the hand
        labels (balleval-style found / wrong) and on SoccerTrack. Speed
        and memory on the Mac (~0.86B parameters, unconfirmed), or a cloud
        GPU.
      - Label rules: agreement with our detector (and the other phone),
        a size check against the pitch map, spot-checks on a sample, and
        what to do with balls in hands, spare balls and balls in flight.
        Negatives: detector candidates SAM 3 rejects where it holds the
        ball elsewhere.
      - Scale: thousands of frames across every game we have (rec2-rec7),
        all colours and light, and later the engine's games. Never from
        held-out time (holdout.py) or SoccerTrack.
      - Retrain RF-DETR on them and compare with today's detector on every
        held-out set (rec3 seg9, new held-out clips) and SoccerTrack,
        with and without the judge. Pairs with the learning curve (25 /
        50 / 100% of today's labels) to see whether label count is still
        the limit, and with upscaled tiles for balls under 8 px, which
        labels won't fix.
- [ ] Investigate SoccerTrack v2 for the follow cam and play analytics
      (2026-11-09; [paper](https://arxiv.org/abs/2508.01802),
      [data](https://huggingface.co/datasets/atomscott/soccertrack-v2),
      [code](https://github.com/AtomScott/SoccerTrack-v2)). 10 full
      university games (934 min) from fixed panoramic cameras (BePro,
      4096 x 1504, 25 fps), the closest public match to our product.
      CC BY 4.0 (data) and MIT (code): commercial use with credit. Per
      frame: every player's and official's pitch position, ID, jersey,
      team and role; 21,428 ball events (12 classes: pass, drive, shot,
      out, throw-in, free kick, goal, ...) with frame and acting player;
      per-game calibration. No measured ball positions (its ball track is
      interpolated between events), so no help for the detector or
      judge. 13.4 GB per game, ~145 GB in all; benchmark split: test
      128057 + 132831, validation 117093 + 132877. Its MMSports 2025
      challenge is player tracking only (Deep-EIoU starter, winner
      GTATrack at HOTA 0.60); no published weights.
      To find out:
      - Follow cam: at each ball event, is the acting player's position
        inside the virtual camera's view? Thousands of scored moments a
        game, against our 26 + 15 hand-drawn must-see boxes. Needs a
        single-panorama input to the pipeline (their panorama and
        calibration in place of our two phones and stitch).
      - Phases of play: out, throw-in, free kick and goal times as a
        test set for detecting restarts and stoppages from footage
        (phones on the mount take no input during a game).
      - Play analytics: player positions and roles to check `roles.py`,
        team sides and our centre of play, and as ground truth for any
        stats we add later (possession, passes, heat maps).
      - Whether players' and officials' positions and the events could
        also train anything (licence allows it), and whether a camera
        this different still predicts how our phones do.
      Start with one test game (128057, 13.4 GB): keep it held out, never
      trained on.
- [ ] The judge doesn't carry to a new camera (2026-11-09, `stbench.py`
      on SoccerTrack, an outside dataset held out for testing: see
      FINDINGS): it keeps 3-4% of real balls the detector found and ranks
      candidates worse than the detector's confidence alone (AP 0.34-0.36
      vs 0.81). Before more per-colour judges: a judge that generalises
      (colour and grayscale augmentation, recoloured white balls, blur and
      scale jitter, fair sampling across games instead of xN copies, or a
      pretrained backbone), scored on every game's held-out labels and on
      SoccerTrack; and check whether follow.py does better trusting the
      detector more where the judge is unsure. Measured since (FINDINGS):
      on rec3's held-out seg9 the judge cuts wrong picks 9 -> 1 (white
      boots, feet, line crossings: ball-sized, so a size check doesn't
      replace it); on rec7's yellow ball judge_v3 finds 0/52 where the
      detector alone finds 38/52 with 1 wrong. Next: the judge as a soft
      weight with a floor, so it can't veto a confident detection, and
      the look-alikes as detector negatives (SAM 3 item below).
- [ ] Held-out ball labels on every game (rule from 2026-11-09, in
      `docs/TESTING-PROCESSING.md`): only rec3's `seg9` is held out;
      rec5, rec6 and rec7 have no independent ball test. Label a held-out
      clip on each (`labelset.py ... clip ... --heldout`; rec6 first:
      daylight). Enforced in code since 2026-11-09 (`holdout.py`: the
      training-data builders leave held-out time out and stamp their
      output; training refuses unstamped or stale data; the engine's
      ball sets hold out the last quarter of each chunk). Every crops.npz
      and balldata/ built before then must be rebuilt before the next
      retrain.
- [ ] Panoramic video: let viewers pan and zoom the whole field
      (2026-11-18). Today no stitched video is kept: `follow.py` samples
      the two phones directly and its only panorama is pass A's
      (0.08 deg/px, in memory). `pano.py` renders one through pass B
      instead (a fixed equirectangular view, follow.py's cameras, gain and
      seam). First clip, rec8 10:00-11:00, both phones: 189 x 73 degrees,
      4024 x 1544 at 21.3 px/deg (an 8K sphere's density; the phones have
      ~26 at the centre), H.264 at 60 Mbit/s, 454 MB a minute; 106 ms a
      frame in pass B on the Mac, about 5 min for the minute with pass A.
      The seam down the halfway line was clean in the frames looked at.
      As 360 video on YouTube (`pano.py --youtube`: padded to 7680 x 3840
      HEVC, 542 MB, tagged by our own code) it uploaded and played as 360
      with no trouble, but YouTube's rungs are for the whole sphere:
      2160s is 10.7 px/deg (a 90 degree view ~960 px across), 4320s 21.3.
      On Auto it was very soft; picking 2160s by hand was much sharper
      (AV1). Whether 4320s is offered, and how the far side looks zoomed
      in at 2160s, were not checked. The flat clip holds the 8K sphere's
      detail in a file of 4K size, since none of it is black.
      To find out:
      - YouTube: is 4320s offered and does it play on phones and TVs; is
        2160s enough zoomed in on the far goal. Viewers get Auto, and an
        uploader can't set the rung. Tagging the 189 x 73 degree band as
        a whole sphere would double every rung's detail at the cost of
        wrong geometry (view starts ~2x zoomed in, lines bend towards the
        top and bottom): untried.
      - Our own player (main repo, `web/`): the flat panorama, pan and
        zoom as a crop. A WebGL view can straighten lines as the 360
        player does, a CSS crop can't. Phones need a lighter copy than
        60 Mbit/s H.264 (HEVC at 15-20 Mbit/s, unmeasured); wider than
        4K needs HEVC/AV1 or tiles.
      - The render: a clean rectangle instead of the scalloped black
        edges; straight to 8K instead of a re-encode for the 360 copy; a
        level horizon from the pitch map; what to show where Secondary
        has no footage (rec8's second half is Main alone: black on
        Secondary's side today).
      - Cost in the cloud (unmeasured), and ~30 GB per 100 min at
        40 Mbit/s to store and serve.
      Built since (2026-11-30): the whole game's panorama as an engine
      output. The job's `output.panorama` (a switch in the Mac app's
      Settings) writes `fullgame/game-panorama.mp4` with the game's sound
      and `game-panorama.json` (what the frame covers). `fullgame.py
      --panorama` renders it in follow.py's pass B beside the follow
      view, from the same frames and seams (`OSB_PANO`,
      `gpu.PanoRenderer`); `--panorama-only` renders it alone for a game
      already done (follow.py's aim "pano": pass A and the panorama, no
      ball stage). The view never moves, so its sampling grids are worked
      out once: 106 -> 22-40 ms a frame on the Mac. On rec8, 60 s chunks
      from 10:00: beside the follow view the panorama added 21.8 ms a
      frame to pass B (follow's own render 52.4), so roughly 0.7x real
      time more; alone a chunk took 2.8-3.1 min (pass A 80 s of video, the
      render 30 ms and encoder 13.5 ms a frame), about 2.3x real time
      for 10-minute chunks by that. 40 Mbit/s asked gave 40.4 (303 MB a
      minute). Two chunks joined to 120.0 s with sound. Not run: a whole
      game, the engine's `run` with the option on real footage (its
      tests stand in for fullgame.py), an NVIDIA GPU, and the cloud job,
      which uploads only game.mp4.
      - Whether it replaces the "low-resolution full-field panorama"
        output in the READMEs and the main repo's `docs/PLAN.md`, or the
        follow cam's path is offered as the default view inside it.
