"""Camera calibration.

* intrinsics from checkerboard images (cv2.calibrateCamera)
* extrinsics (and optionally focal length) from clicked court keypoints (solvePnP)
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize_scalar

from .camera import Camera
from .court import KEYPOINTS


def calibrate_intrinsics_checkerboard(images, pattern=(9, 6), square_m=0.025):
    """images: list of paths or BGR arrays. pattern = inner corners (cols, rows).

    Returns (K, dist, rms_px, image_size). Use frames grabbed from the *same video mode*
    (240 fps, same zoom lens, stabilisation off) since slo-mo modes may crop the sensor.
    """
    objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square_m
    obj_pts, img_pts, size = [], [], None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    for im in images:
        img = cv2.imread(str(im)) if not isinstance(im, np.ndarray) else im
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        size = gray.shape[::-1]
        ok, corners = cv2.findChessboardCorners(gray, pattern, None)
        if not ok:
            continue
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit)
        obj_pts.append(objp)
        img_pts.append(corners)
    if len(obj_pts) < 5:
        raise RuntimeError(f"only {len(obj_pts)} checkerboard views found; need >= 5 (aim for 15-30)")
    rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
    return K, dist.ravel(), float(rms), size


def save_intrinsics(path, K, dist, image_size, rms=None):
    Path(path).write_text(json.dumps({"K": np.asarray(K).tolist(), "dist": np.asarray(dist).tolist(),
                                      "image_size": list(image_size), "rms_px": rms}, indent=2))


def load_intrinsics(path):
    d = json.loads(Path(path).read_text())
    return np.array(d["K"]), np.array(d.get("dist", [0] * 5)), tuple(d["image_size"])


def _pnp(obj, img, K, dist):
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        raise RuntimeError("solvePnP failed")
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, dist, rvec, tvec)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    err = np.linalg.norm(proj.reshape(-1, 2) - img.reshape(-1, 2), axis=1)
    return rvec.ravel(), tvec.ravel(), err


def solve_court_pose(clicked: dict[str, tuple[float, float]], image_size, K=None, dist=None,
                     f_range=(0.4, 3.0)) -> tuple[Camera, dict]:
    """Camera pose from clicked court keypoints (raw pixel coords).

    If K is None, the focal length is estimated too (square pixels, principal point at
    the image centre, no distortion) by a 1-D search on reprojection error. That works
    when the clicks include points at several depths plus at least one net point; a
    checkerboard K is still better.
    """
    names = [n for n in clicked if n in KEYPOINTS]
    if len(names) < 4:
        raise ValueError("need at least 4 known keypoints")
    obj = np.array([KEYPOINTS[n] for n in names], np.float64)
    img = np.array([clicked[n] for n in names], np.float64)
    w, h = image_size
    dist = np.zeros(5) if dist is None else np.asarray(dist, float)
    info = {"n_points": len(names), "points": names}
    if K is None:
        def cost(f):
            Kf = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
            try:
                return float(np.mean(_pnp(obj, img, Kf, dist)[2] ** 2))
            except cv2.error:
                return 1e12
        # coarse grid then refine (cost can be multi-modal for bad guesses)
        fs = np.linspace(f_range[0] * w, f_range[1] * w, 60)
        c = [cost(f) for f in fs]
        i = int(np.argmin(c))
        lo, hi = fs[max(i - 1, 0)], fs[min(i + 1, len(fs) - 1)]
        f = minimize_scalar(cost, bounds=(lo, hi), method="bounded", options={"xatol": 0.05}).x
        K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
        info["focal_estimated"] = True
        info["hfov_deg"] = float(np.degrees(2 * np.arctan(w / 2 / f)))
    K = np.asarray(K, float)
    rvec, tvec, err = _pnp(obj, img, K, dist)
    cam = Camera(K=K, rvec=rvec, tvec=tvec, image_size=(w, h), dist=dist)
    info["reproj_rms_px"] = float(np.sqrt(np.mean(err ** 2)))
    info["reproj_max_px"] = float(err.max())
    info["per_point_px"] = {n: float(e) for n, e in zip(names, err)}
    info["camera_center_world"] = cam.center.tolist()
    cam.meta["calibration"] = info
    return cam, info
