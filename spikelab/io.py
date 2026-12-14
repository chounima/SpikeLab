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


def new_case(name, video):
    d = CASES / name
    if d.exists():
        raise SystemExit(f"案例已存在：{d}")
    d.mkdir(parents=True)
    text = (CASES / "_template" / "case.yaml").read_text(encoding="utf-8")
    text = text.replace("name: 未命名案例", f"name: {name}")
    text = text.replace("video: null ", f"video: {Path(video).as_posix()} ")
    (d / "case.yaml").write_text(text, encoding="utf-8")
    (d / "out").mkdir()
    return d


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


def crop_of(cfg, video):
    c = (cfg.get("render") or {}).get("crop")
    return tuple(c) if c else (0, 0, video.w, video.h)


def np_pts(d):
    return {int(k): tuple(v) for k, v in (d or {}).items()}
