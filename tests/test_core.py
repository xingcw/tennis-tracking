import numpy as np

from tennistrack.calibration import solve_court_pose
from tennistrack.camera import Camera, intrinsics_from_hfov
from tennistrack.court import KEYPOINTS, line_call
from tennistrack.fitting import FitConfig, PositionPrior, fit_segment
from tennistrack.physics import magnus_c, propagate, time_to_height
from tennistrack.timestamps import regularize
from tennistrack.detection import Detection
from tennistrack.tracking import BallTracker, select_ball_track


def cam0():
    K = intrinsics_from_hfov(1920, 1080, 70)
    return Camera.look_at(K, [0.3, -14.9, 1.6], [0, 0, -0.75], (1920, 1080))


def test_regularize_quantised_vfr():
    T = 1 / 240
    slots = np.array([n for n in range(500) if n % 53 != 7])
    t = np.floor(slots * T * 600) / 600          # timescale-600 quantisation
    r, info = regularize(t)
    assert info["regularized"] and info["dropped_frames"] == 500 - len(slots) - (499 - slots[-1])
    assert np.abs(r - (slots - slots[0]) * T).max() < 5e-5   # 50 us over 2 s


def test_line_calls():
    assert line_call(0, -11.885).verdict == "IN"
    assert line_call(0, -11.95).verdict == "OUT"
    assert line_call(4.2, -5).verdict == "OUT"
    assert line_call(4.2, -5, doubles=True).verdict == "IN"
    # near server on the right (x>0) serves to the far deuce box, which is x<0
    assert line_call(-1.0, 5.0, serve_box="far_deuce").verdict == "IN"
    assert line_call(1.0, 5.0, serve_box="far_deuce").verdict == "OUT"
    assert line_call(1.0, -5.0, serve_box="near_deuce").verdict == "IN"


def test_pose_and_focal_from_clicks():
    cam = cam0()
    rng = np.random.default_rng(0)
    clicks = {}
    for n, X in KEYPOINTS.items():
        u, v = cam.project(np.array([X]))[0]
        if 0 < u < 1920 and 0 < v < 1080 and cam.depth(np.array([X]))[0] > 1:
            clicks[n] = (u + rng.normal(0, 0.7), v + rng.normal(0, 0.7))
    est, info = solve_court_pose(clicks, (1920, 1080))
    assert info["reproj_rms_px"] < 1.5
    assert abs(est.K[0, 0] - cam.K[0, 0]) / cam.K[0, 0] < 0.03
    assert np.linalg.norm(est.center - cam.center) < 0.25


def test_backprojection_roundtrip():
    cam = cam0()
    X = np.array([[1.0, -6.0, 0.0335], [-3.0, -11.0, 0.0335]])
    Y = cam.backproject_to_plane(cam.project(X), 0.0335)
    assert np.abs(X - Y).max() < 1e-9


def test_fit_incoming_with_bounce_prior():
    cam = cam0()
    rng = np.random.default_rng(1)
    p0, v0 = np.array([1.0, 12.5, 1.0]), np.array([-0.8, -30, 3.0])
    c = magnus_c(0.1, [1, 0, 0])
    tb = time_to_height(p0, v0, 0.0335, c=c)
    t = np.arange(0, tb, 1 / 240)
    P, _ = propagate(p0, v0, 0, t, c=c)
    Pb, _ = propagate(p0, v0, 0, [tb], c=c)
    uv = cam.project(P[0]) + rng.normal(0, 0.5, (len(t), 2))
    pr = PositionPrior(tb, Pb[0, 0], np.array([0.03, 0.05, 0.005]))
    f = fit_segment(cam, t, uv, FitConfig(fit_spin=True), priors=[pr])
    assert abs(f.speed_at(0) - np.linalg.norm(v0)) / np.linalg.norm(v0) < 0.03


def test_tracker_follows_ball_ignores_clutter():
    rng = np.random.default_rng(2)
    tr = BallTracker()
    for i in range(80):
        t = i / 240
        dets = [Detection(300 + 2000 * t, 400 + 800 * t - 1500 * t * t + rng.normal(0, 0.5), 10, 1.0)]
        dets += [Detection(rng.uniform(0, 1920), rng.uniform(0, 1080), 5, 0.3)]
        tr.step(i, t, dets)
    runs = select_ball_track(tr.finish())
    assert len(runs) >= 1
    main = max(runs, key=len)
    assert (main[:, 4] > 0).sum() > 70
