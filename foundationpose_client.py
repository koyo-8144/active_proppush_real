#!/usr/bin/env python
"""
foundationpose_client.py -- client for the FoundationPose server
(~/FoundationPose/run_foundationpose_server.sh). Needs only numpy and Pillow, no GPU.

As a module:
    from foundationpose_client import FoundationPoseClient
    c = FoundationPoseClient("http://127.0.0.1:8010")
    c.add_object("mustard", "textured_simple.obj")       # vertices in metres (or scale=0.001)
    r = c.register("mustard", rgb, depth, K, mask)       # first image
    r = c.track("mustard", rgb, depth, K)                # every later image, no mask
    r["pose"]                                            # (4,4) ob_in_cam, metres

    rgb   (H,W,3) uint8, RGB order
    depth (H,W) float in metres, or uint16 with depth_scale; 0 = no measurement; aligned to rgb
    K     (3,3) camera matrix in pixels
    mask  (H,W) bool, True on the object

As a check:
    python foundationpose_client.py --health
    python foundationpose_client.py --test
    python foundationpose_client.py --scene ../demo_data/mustard0 --out ../debug/client --vis
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import quote

import numpy as np
from PIL import Image, ImageDraw


class PoseError(RuntimeError):
    pass


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def _encode(img: Image.Image, fmt: str = "PNG", **kw) -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt, **kw)
    return _b64(buf.getvalue())


def mesh_files(path) -> tuple[dict[str, bytes], str]:
    """A mesh file, plus the material and texture files that an OBJ refers to."""
    path = Path(path)
    files = {path.name: path.read_bytes()}
    if path.suffix.lower() != ".obj":
        return files, path.name

    def refs(data: bytes, keys: tuple[str, ...]) -> list[str]:
        lines = (ln.strip().split(maxsplit=1) for ln in data.decode("utf-8", "replace").splitlines())
        return [ln[1].strip() for ln in lines if len(ln) == 2 and ln[0] in keys]

    for mtl in refs(files[path.name], ("mtllib",)):
        if not (path.parent / mtl).is_file():
            continue
        files[mtl] = (path.parent / mtl).read_bytes()
        for tex in refs(files[mtl], ("map_Kd", "map_Ka")):
            full = Path(mtl).parent / tex
            if (path.parent / full).is_file():
                files[str(full)] = (path.parent / full).read_bytes()
    return files, path.name


class FoundationPoseClient:
    def __init__(self, url: str = "http://127.0.0.1:8010", api_key: str | None = None,
                 timeout: float = 300.0, jpeg_quality: int | None = None):
        """jpeg_quality: send rgb as JPEG (e.g. 95) instead of lossless PNG, for a slow network."""
        self.url = url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.jpeg_quality = jpeg_quality

    # -- HTTP ---------------------------------------------------------------
    def _request(self, method: str, path: str, body: dict | None = None,
                 timeout: float | None = None) -> dict:
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.url + path, data=data, method=method)
        req.add_header("Content-Type", "application/json")
        if self.api_key:
            req.add_header("Authorization", f"Bearer {self.api_key}")
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            try:
                msg = json.loads(e.read()).get("error", {}).get("message", "")
            except Exception:
                msg = ""
            raise PoseError(f"{method} {self.url}{path}: HTTP {e.code} {msg}".strip()) from None
        except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
            raise PoseError(f"cannot reach the FoundationPose server at {self.url} ({e}); is "
                            f"run_foundationpose_server.sh running?") from None

    def _frame(self, name, rgb, depth, K, depth_scale, iterations) -> dict:
        rgb, depth = np.asarray(rgb), np.asarray(depth)
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"rgb must be (H,W,3) uint8, got {rgb.shape} {rgb.dtype}")
        if depth.ndim != 2:
            raise ValueError(f"depth must be (H,W), got {depth.shape}")
        if np.issubdtype(depth.dtype, np.floating):      # metres -> 0.1 mm steps, up to 6.5 m
            depth_scale = 1e-4
            d = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0) / depth_scale
            depth = np.where((d > 0) & (d < 65535), np.round(d), 0).astype(np.uint16)
        elif depth.dtype != np.uint16:
            raise ValueError(f"depth must be float (metres) or uint16, got {depth.dtype}")
        img = Image.fromarray(rgb)
        body = {"object": name, "K": np.asarray(K, dtype=float).reshape(3, 3).tolist(),
                "rgb": (_encode(img, "JPEG", quality=self.jpeg_quality) if self.jpeg_quality
                        else _encode(img, compress_level=1)),
                "depth": _encode(Image.fromarray(depth), compress_level=1),
                "depth_scale": depth_scale}
        if iterations is not None:
            body["iterations"] = iterations
        return body

    @staticmethod
    def _answer(r: dict) -> dict:
        r["pose"] = np.array(r["pose"], dtype=float)
        return r

    # -- API ----------------------------------------------------------------
    def health(self) -> dict:
        return self._request("GET", "/health", timeout=10)

    def objects(self) -> list[dict]:
        return self._request("GET", "/v1/objects", timeout=10)["objects"]

    def add_object(self, name: str, mesh, scale: float = 1.0, symmetry_tfs=None) -> dict:
        """mesh: path of an OBJ/PLY/STL/GLB, or (files, main) as from mesh_files().
        scale: factor to metres. symmetry_tfs: (S,4,4) transforms that leave the object unchanged.
        A name that is already loaded is replaced."""
        files, main = mesh if isinstance(mesh, tuple) else mesh_files(mesh)
        body = {"name": name, "main": main, "scale": scale,
                "files": {k: _b64(v) for k, v in files.items()}}
        if symmetry_tfs is not None:
            body["symmetry_tfs"] = np.asarray(symmetry_tfs, dtype=float).reshape(-1, 4, 4).tolist()
        return self._request("POST", "/v1/objects", body)

    def remove_object(self, name: str) -> dict:
        return self._request("DELETE", "/v1/objects/" + quote(name, safe=""))

    def register(self, name: str, rgb, depth, K, mask, depth_scale: float = 0.001,
                 iterations: int | None = None) -> dict:
        """First image: search the pose from scratch. depth_scale is for uint16 depth only."""
        body = self._frame(name, rgb, depth, K, depth_scale, iterations)
        mask = (np.asarray(mask) > 0).astype(np.uint8) * 255
        body["mask"] = _encode(Image.fromarray(mask), compress_level=1)
        return self._answer(self._request("POST", "/v1/register", body))

    def track(self, name: str, rgb, depth, K, depth_scale: float = 0.001,
              iterations: int | None = None) -> dict:
        """Next image: refine the last pose of this object (small motion only)."""
        return self._answer(self._request(
            "POST", "/v1/track", self._frame(name, rgb, depth, K, depth_scale, iterations)))


# ---------------------------------------------------------------------------
# drawing
# ---------------------------------------------------------------------------


def draw_pose(rgb: np.ndarray, pose: np.ndarray, K: np.ndarray, bounds) -> Image.Image:
    """Bounding box (green) and axes (x red, y green, z blue) of the object on the image."""
    img = Image.fromarray(rgb)
    d = ImageDraw.Draw(img)
    lo, hi = np.asarray(bounds, dtype=float)

    def line(a, b, color, width):
        p = (pose[:3, :3] @ np.stack([a, b]).T).T + pose[:3, 3]
        if (p[:, 2] <= 0.01).any():
            return
        uv = (np.asarray(K) @ p.T).T
        d.line([tuple(x[:2] / x[2]) for x in uv], fill=color, width=width)

    for ax in range(3):
        others = [i for i in range(3) if i != ax]
        for s in range(4):
            a = lo.copy()
            a[others[0]] = (lo, hi)[s & 1][others[0]]
            a[others[1]] = (lo, hi)[s >> 1][others[1]]
            b = a.copy()
            b[ax] = hi[ax]
            line(a, b, (0, 255, 0), 2)
    centre, length = (lo + hi) / 2, (hi - lo).max() * 0.7
    for ax, color in enumerate([(255, 0, 0), (0, 200, 0), (0, 0, 255)]):
        line(centre, centre + np.eye(3)[ax] * length, color, 3)
    return img


# ---------------------------------------------------------------------------
# synthetic test: a coloured box with a known pose
# ---------------------------------------------------------------------------

BOX = np.array([0.12, 0.08, 0.05])                       # metres
FACE_RGB = np.array([[210, 40, 40], [240, 150, 30], [40, 160, 60],
                     [240, 230, 60], [40, 70, 200], [170, 60, 190]])   # +x -x +y -y +z -z


def rotation(axis, deg: float) -> np.ndarray:
    x, y, z = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    S = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    a = np.radians(deg)
    return np.eye(3) + np.sin(a) * S + (1 - np.cos(a)) * S @ S


def test_box_mesh() -> tuple[dict[str, bytes], str]:
    """The box as OBJ + MTL + texture, one flat colour per face."""
    cell = 32
    tex = np.repeat(np.repeat(FACE_RGB.reshape(1, 6, 3), cell, 0), cell, 1).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(tex).save(buf, format="PNG")
    v, vt, f = [], [], []
    for face in range(6):
        ax, sign = face // 2, 1 - 2 * (face % 2)
        a, b = [(1, 2), (2, 0), (0, 1)][ax]
        corners = [(-1, -1), (1, -1), (1, 1), (-1, 1)][::sign]      # outward normal
        for ca, cb in corners:
            p = np.zeros(3)
            p[ax], p[a], p[b] = sign, ca, cb
            v.append(p * BOX / 2)
            vt.append(((face + 0.5 + 0.3 * ca) / 6, 0.5 + 0.3 * cb))
        n = 4 * face
        f += [(n + 1, n + 2, n + 3), (n + 1, n + 3, n + 4)]
    obj = ["mtllib box.mtl", "usemtl box"]
    obj += ["v %.6f %.6f %.6f" % tuple(p) for p in v]
    obj += ["vt %.6f %.6f" % t for t in vt]
    obj += ["f " + " ".join(f"{i}/{i}" for i in t) for t in f]
    return {"box.obj": "\n".join(obj).encode(),
            "box.mtl": b"newmtl box\nKd 1 1 1\nmap_Kd box.png\n", "box.png": buf.getvalue()}, "box.obj"


def test_frame(pose: np.ndarray, K: np.ndarray, H: int = 480, W: int = 640):
    """Ray-cast the box in front of a grey wall. Returns rgb, depth (m), mask."""
    v, u = np.mgrid[0:H, 0:W]
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones((H, W))], -1)
    d = rays @ pose[:3, :3] + 1e-12                      # rays in the box frame
    o = -pose[:3, :3].T @ pose[:3, 3]
    t1, t2 = (-BOX / 2 - o) / d, (BOX / 2 - o) / d       # ray z is 1, so t is the depth
    near, far = np.minimum(t1, t2), np.maximum(t1, t2)
    t = near.max(-1)
    mask = t < far.min(-1)
    ax = near.argmax(-1)
    back = np.take_along_axis(d, ax[..., None], -1)[..., 0] > 0     # hits the -axis face
    shade = np.abs(pose[2, :3])[ax] * 0.4 + 0.6
    rgb = np.where(mask[..., None], FACE_RGB[2 * ax + back] * shade[..., None],
                   150 + 20 * ((u // 40 + v // 40) % 2)[..., None])
    return rgb.astype(np.uint8), np.where(mask, t, 1.0), mask


def pose_error(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """(distance in mm, angle in degrees) between two poses."""
    cos = (np.trace(a[:3, :3].T @ b[:3, :3]) - 1) / 2
    return (float(np.linalg.norm(a[:3, 3] - b[:3, 3]) * 1000),
            float(np.degrees(np.arccos(np.clip(cos, -1, 1)))))


def run_test(c: FoundationPoseClient) -> int:
    fails = 0

    def step(name, fn):
        nonlocal fails
        t = time.time()
        try:
            res = fn()
            print(f"[client] OK   {name} ({time.time() - t:.2f} s): {res}")
            return res
        except Exception as e:
            fails += 1
            print(f"[client] FAIL {name} ({time.time() - t:.2f} s): {e}")
            return None

    h = step("health", c.health)
    if h is None:
        return 1
    fake = h["model"] == "fake"
    K = np.array([[600, 0, 319.5], [0, 600, 239.5], [0, 0, 1.0]])
    first = np.eye(4)
    first[:3, :3] = rotation([1, 0, 0], 215) @ rotation([0, 0, 1], 35)
    first[:3, 3] = [0.03, -0.02, 0.6]
    second = first.copy()                                # the box moves a little
    second[:3, :3] = rotation([0, 1, 0], 4) @ first[:3, :3]
    second[:3, 3] += [0.008, 0.004, -0.005]

    def check(r, truth):
        mm, deg = pose_error(r["pose"], truth)
        msg = f"error {mm:.1f} mm, {deg:.1f} deg; server time {r['time_s']:.3f} s"
        if fake:
            return msg + " (fake server: errors are expected)"
        if mm > 10 or deg > 10:
            raise PoseError(msg + " (limit 10 mm, 10 deg)")
        return msg

    name = "_client_test_box"
    if step("load a test box", lambda: c.add_object(name, test_box_mesh())) is None:
        return 1
    rgb, depth, mask = test_frame(first, K)
    step("register, known pose", lambda: check(c.register(name, rgb, depth, K, mask), first))
    rgb2, depth2, _ = test_frame(second, K)
    step("track, known pose", lambda: check(c.track(name, rgb2, depth2, K), second))
    step("remove the test box", lambda: c.remove_object(name))
    print(f"[client] {'all checks passed' if not fails else f'{fails} check(s) failed'}")
    return 1 if fails else 0


# ---------------------------------------------------------------------------
# recorded scene (the layout of demo_data/mustard0)
# ---------------------------------------------------------------------------


def run_scene(c: FoundationPoseClient, scene: Path, mesh: Path, scale: float, out: Path,
              max_frames: int | None, vis: bool) -> int:
    """Register on the first image, track the others, like run_demo.py."""
    frames = sorted((scene / "rgb").glob("*.png"))[:max_frames]
    if not frames:
        raise PoseError(f"no images in {scene / 'rgb'}")
    K = np.loadtxt(scene / "cam_K.txt").reshape(3, 3)
    name = scene.resolve().name
    info = c.add_object(name, mesh, scale=scale)
    print(f"[client] object {name!r}: size {info['size_m']} m; {len(frames)} images")
    (out / "ob_in_cam").mkdir(parents=True, exist_ok=True)
    if vis:
        (out / "track_vis").mkdir(exist_ok=True)

    took = []
    for i, f in enumerate(frames):
        rgb = np.array(Image.open(f).convert("RGB"))
        depth = np.array(Image.open(scene / "depth" / f.name)).astype(np.uint16)     # mm
        t = time.time()
        if i == 0:
            mask = np.array(Image.open(scene / "masks" / f.name))
            mask = mask.any(-1) if mask.ndim == 3 else mask > 0
            r = c.register(name, rgb, depth, K, mask)
            print(f"[client] register: {time.time() - t:.2f} s, "
                  f"position {np.round(r['pose'][:3, 3], 3).tolist()} m")
        else:
            r = c.track(name, rgb, depth, K)
            took.append(time.time() - t)
        np.savetxt(out / "ob_in_cam" / f"{f.stem}.txt", r["pose"])
        if vis:
            draw_pose(rgb, r["pose"], K, info["bounds_m"]).save(out / "track_vis" / f.name)
    if took:
        print(f"[client] track: {len(took)} images, median {np.median(took) * 1000:.0f} ms each")
    print(f"[client] poses in {out / 'ob_in_cam'}" + (f", images in {out / 'track_vis'}" if vis else ""))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Check or use a FoundationPose server.")
    ap.add_argument("--url", default="http://127.0.0.1:8010")
    ap.add_argument("--api-key", default=os.environ.get("FP_API_KEY"))
    ap.add_argument("--jpeg", type=int, default=None, metavar="QUALITY",
                    help="send rgb as JPEG, e.g. 95 (default: lossless PNG)")
    ap.add_argument("--health", action="store_true", help="only check that the server answers")
    ap.add_argument("--test", action="store_true",
                    help="register and track a synthetic box whose pose is known")
    ap.add_argument("--scene", type=Path, default=None,
                    help="folder with rgb/, depth/ (mm), masks/ (first image), cam_K.txt")
    ap.add_argument("--mesh", type=Path, default=None,
                    help="mesh file (default: SCENE/mesh/textured_simple.obj)")
    ap.add_argument("--mesh-scale", type=float, default=1.0, help="0.001 for a mesh in millimetres")
    ap.add_argument("--out", type=Path, default=Path("foundationpose_out"))
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--vis", action="store_true", help="also save images with the pose drawn")
    args = ap.parse_args()

    c = FoundationPoseClient(args.url, args.api_key, jpeg_quality=args.jpeg)
    if not (args.health or args.test or args.scene):
        ap.print_help()
        return 0
    try:
        if args.health:
            print(f"[client] {c.health()}")
        if args.test and run_test(c):
            return 1
        if args.scene:
            return run_scene(c, args.scene, args.mesh or args.scene / "mesh" / "textured_simple.obj",
                             args.mesh_scale, args.out, args.max_frames, args.vis)
    except (PoseError, OSError) as e:
        print(f"[client] FAIL {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
