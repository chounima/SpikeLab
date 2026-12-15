"""案例設定、影片讀取、檔案輸出（處理中文路徑）。"""
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
CASES = ROOT / "cases"
FONT = "C:/Windows/Fonts/msjh.ttc"
FONT_BOLD = "C:/Windows/Fonts/msjhbd.ttc"


def load_case(name):
    d = CASES / name
    f = d / "case.yaml"
    if not f.exists():
        raise SystemExit(f"找不到案例設定：{f}")
    cfg = yaml.safe_load(f.read_text(encoding="utf-8"))
    cfg["_dir"] = d
    (d / "out").mkdir(exist_ok=True)
    return cfg


def video_sha1(path):
    """影片指紋：檔案大小 + 開頭與結尾各 4MB 的 SHA1（改檔名、搬位置都認得出來）。"""
    import hashlib
    p = Path(path)
    size = p.stat().st_size
    h = hashlib.sha1(str(size).encode())
    with open(p, "rb") as fh:
        h.update(fh.read(4 << 20))
        if size > 8 << 20:
            fh.seek(-(4 << 20), 2)
            h.update(fh.read())
    return h.hexdigest()


def find_cases(video):
    """找出用同一支影片（指紋相同）的既有案例。"""
    sha = video_sha1(video)
    hits = []
    for f in sorted(CASES.glob("*/case.yaml")):
        if f.parent.name.startswith("_"):
            continue
        c = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
        if c.get("video_sha1") == sha:
            hits.append(f.parent.name)
    return sha, hits


def new_case(name, video, force=False):
    d = CASES / name
    if d.exists():
        raise SystemExit(f"案例已存在：{d}")
    sha, hits = find_cases(video)
    if hits and not force:
        raise SystemExit(f"這支影片已經有案例：{', '.join(hits)}\n"
                         f"直接沿用：sl.py analyze {hits[0]}（真的要另開新案例才加 --force）")
    d.mkdir(parents=True)
    text = (CASES / "_template" / "case.yaml").read_text(encoding="utf-8")
    text = text.replace("name: 未命名案例", f"name: {name}")
    text = text.replace("video: null ", f"video: {Path(video).as_posix()} ")
    text = text.replace("video_sha1: null", f"video_sha1: {sha}")
    (d / "case.yaml").write_text(text, encoding="utf-8")
    (d / "out").mkdir()
    return d


def ensure_sha1(cfg):
    """舊案例沒有指紋時補上（直接改文字，保留註解）。"""
    if cfg.get("video_sha1"):
        return cfg["video_sha1"]
    sha = video_sha1(cfg["video"])
    f = cfg["_dir"] / "case.yaml"
    lines = f.read_text(encoding="utf-8").splitlines(keepends=True)
    for i, ln in enumerate(lines):
        if ln.startswith("video:"):
            lines.insert(i + 1, f"video_sha1: {sha}           # 影片指紋（自動產生，用來認出同一支影片）\n")
            break
    f.write_text("".join(lines), encoding="utf-8")
    cfg["video_sha1"] = sha
    return sha


def out_path(cfg, fname):
    return cfg["_dir"] / "out" / fname


def imwrite(path, img, quality=92):
    """cv2.imwrite 不支援中文路徑，改用 imencode + tofile。"""
    path = Path(path)
    ext = path.suffix or ".jpg"
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext.lower() in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise RuntimeError(f"影像編碼失敗：{path}")
    buf.tofile(str(path))
    return path


class Video:
    def __init__(self, path, fps=None):
        path = str(path)
        self._tmp = None
        cap = cv2.VideoCapture(path)
        if not cap.isOpened() and not path.isascii():
            # 中文路徑時複製到暫存的英文路徑再開
            self._tmp = Path(tempfile.mkdtemp()) / ("video" + Path(path).suffix)
            shutil.copy(path, self._tmp)
            cap = cv2.VideoCapture(str(self._tmp))
        if not cap.isOpened():
            raise SystemExit(f"打不開影片：{path}")
        self.cap = cap
        self.fps = fps or cap.get(cv2.CAP_PROP_FPS)
        self.n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def frame(self, i):
        i = int(round(i))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(i, self.n - 1)))
        ok, f = self.cap.read()
        if not ok:
            raise RuntimeError(f"讀不到第 {i} 幀")
        return f


def open_video(cfg):
    return Video(cfg["video"], cfg.get("fps"))


class VideoOut:
    """先寫到英文暫存路徑（H.264 優先，失敗改 MPEG-4），完成後搬到目的地。"""

    def __init__(self, dest, fps, size):
        self.dest = Path(dest)
        self.tmp = Path(tempfile.mkdtemp()) / "out.mp4"
        self.codec = None
        for code in ("avc1", "mp4v"):
            vw = cv2.VideoWriter(str(self.tmp), cv2.VideoWriter_fourcc(*code), fps, size)
            if vw.isOpened():
                self.vw, self.codec = vw, code
                break
        if self.codec is None:
            raise RuntimeError("無法建立影片輸出")

    def write(self, img):
        self.vw.write(img)

    def close(self):
        self.vw.release()
        shutil.move(str(self.tmp), str(self.dest))
        return self.dest


def export_clip(video, crop, frames, dest):
    """沒有加工的原速特寫片段：跟分析影片同一個裁切範圍、同一段幀，不放大、不標註、不慢動作。"""
    x0, y0, x1, y1 = crop
    x1 -= (x1 - x0) % 2          # 編碼器要偶數寬高
    y1 -= (y1 - y0) % 2
    f0, f1 = frames
    out = VideoOut(dest, video.fps, (x1 - x0, y1 - y0))
    for f in range(int(f0), int(f1) + 1):
        out.write(video.frame(f)[y0:y1, x0:x1])
    out.close()
    return dest, out.codec, (int(f0), int(f1))


def crop_of(cfg, video):
    c = (cfg.get("render") or {}).get("crop")
    return tuple(c) if c else (0, 0, video.w, video.h)


def np_pts(d):
    return {int(k): tuple(v) for k, v in (d or {}).items()}
