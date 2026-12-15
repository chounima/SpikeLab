"""相機模型、鏡頭平移、3D 彈道擬合。

座標（以相機為準）：D = 離鏡頭的水平距離（沿鏡頭方向），X = 橫向（畫面右為正），Z = 高度。
「離網」= camera.dist_to_net_m − D（鏡頭那一側為正）。

相機模型在 case.yaml 的 camera.model：
  focal_px   焦距（像素）：用「網上下緣 1m 幾像素 × 鏡頭到網距離」求
  cx         畫面中心 x（null = 寬度一半）
  horizon_y  地平線 y（= 鏡頭高度在畫面上的位置）：用網帶、網下緣、站在地上的人的腳對出來
  ref_frame  世界座標的基準幀（鏡頭平移以這幀為 0）
  pan_band   估平移用的畫面橫帶 [y0, y1]（要有背景、不要有人跑來跑去）
"""
import math

import cv2
import numpy as np

G = 9.81


class Cam:
    def __init__(self, cfg, video):
        c = cfg.get("camera") or {}
        m = c.get("model") or {}
        if not m.get("focal_px") or m.get("horizon_y") is None or not c.get("height_m"):
            raise SystemExit("缺相機模型：camera.model.focal_px / horizon_y 和 camera.height_m（見範本註解）")
        self.f = float(m["focal_px"])
        self.cx = float(m["cx"]) if m.get("cx") is not None else video.w / 2
        self.yh = float(m["horizon_y"])
        self.hc = float(c["height_m"])
        self.net = float(c.get("dist_to_net_m") or 12.0)
        self.ref = m.get("ref_frame")
        self.band = m.get("pan_band") or [int(video.h * 0.15), int(video.h * 0.36)]
        self.pan = {}

    # ---------- 鏡頭平移 ----------
    def load_pan(self, video, lo, hi):
        """估計 lo..hi 每幀相對 ref_frame 的平移（相鄰幀相位相關後累加）。"""
        ref = self.ref = int(self.ref if self.ref is not None else lo)
        lo, hi = int(min(lo, ref)), int(max(hi, ref))
        y0, y1 = self.band
        gray = {i: cv2.cvtColor(video.frame(i), cv2.COLOR_BGR2GRAY)[y0:y1].astype(np.float32) for i in range(lo, hi + 1)}
        pan = {ref: (0.0, 0.0)}
        for i in range(ref + 1, hi + 1):
            (dx, dy), _ = cv2.phaseCorrelate(gray[i - 1], gray[i])
            pan[i] = (pan[i - 1][0] + dx, pan[i - 1][1] + dy)
        for i in range(ref - 1, lo - 1, -1):
            (dx, dy), _ = cv2.phaseCorrelate(gray[i + 1], gray[i])
            pan[i] = (pan[i + 1][0] + dx, pan[i + 1][1] + dy)
        self.pan = pan
        return pan

    def p(self, f):
        if not self.pan:
            return 0.0, 0.0
        f = int(round(f))
        if f in self.pan:
            return self.pan[f]
        k = min(self.pan, key=lambda x: abs(x - f))
        return self.pan[k]

    # ---------- 投影 ----------
    def project(self, D, X, Z, f=None):
        dx, dy = self.p(f) if f is not None else (0.0, 0.0)
        return self.cx + self.f * X / D + dx, self.yh - self.f * (Z - self.hc) / D + dy

    def locate(self, u, v, f=None, z=0.0):
        """像素 → (D, X)；點的高度 z 已知（腳 = 0）。"""
        dx, dy = self.p(f) if f is not None else (0.0, 0.0)
        dv = (v - dy) - self.yh
        if abs(dv) < 1e-6 or (self.hc - z) / dv <= 0:
            return None
        D = self.f * (self.hc - z) / dv
        return D, (u - dx - self.cx) * D / self.f

    def from_net(self, D):
        return self.net - D

    def D_of(self, dist_from_net):
        return self.net - dist_from_net


# ---------- 彈道（含阻力 dv/dt = −k|v|v） ----------
def step_state(state, t, k=0.03, dt=0.002):
    """往前積分 t 秒，回傳完整狀態 (D, X, Z, vD, vX, vZ)。"""
    D, X, Z, a, b, c = state
    if t <= 0:
        return state
    n = max(int(t / dt), 1)
    h = t / n
    for _ in range(n):
        v = math.sqrt(a * a + b * b + c * c)
        a += -k * v * a * h
        b += -k * v * b * h
        c += (-k * v * c - G) * h
        D += a * h
        X += b * h
        Z += c * h
    return D, X, Z, a, b, c


def simulate(state, t, k=0.03):
    return step_state(state, t, k)[:3]


def speed(state, t, k=0.03):
    s = step_state(state, t, k)
    return math.sqrt(s[3] ** 2 + s[4] ** 2 + s[5] ** 2)


def path(state, t_end, k=0.03, step=0.01):
    """回傳 [(t, D, X, Z)]。"""
    out, s, t = [(0.0, *state[:3])], state, 0.0
    while t < t_end - 1e-9:
        h = min(step, t_end - t)
        s = step_state(s, h, k)
        t += h
        out.append((t, *s[:3]))
    return out


def fit(cam, track, t0_frame, fps, start, k=0.03, anchors=(), v_guess=(0, 0, 5)):
    """用畫面軌跡擬合 3D 彈道。

    track   {幀: (u, v)}  原始像素
    start   (D, X, Z, 權重)：起點（觸球點）的位置與約束強度（單目影像沒有深度，一定要有起點）
    anchors [(幀, D|None, X|None, Z|None, 權重)]：其他已知位置（弱約束）
    回傳 dict：state、v0、rms_px
    """
    from scipy.optimize import least_squares
    D0, X0, Z0, w0 = start
    frames = sorted(track)

    def res(q):
        r = []
        for f in frames:
            D, X, Z = simulate(q, (f - t0_frame) / fps, k)
            if D <= 0.3:
                r += [1e3, 1e3]
                continue
            u, v = cam.project(D, X, Z, f)
            r += [u - track[f][0], v - track[f][1]]
        r += [w0 * (q[0] - D0), w0 * (q[1] - X0), w0 * (q[2] - Z0)]
        for f, D, X, Z, w in anchors:
            pD, pX, pZ = simulate(q, (f - t0_frame) / fps, k)
            for a_, b_ in ((pD, D), (pX, X), (pZ, Z)):
                if b_ is not None:
                    r.append(w * (a_ - b_))
        return r

    s = least_squares(res, [D0, X0, Z0, *v_guess])
    q = tuple(s.x)
    n = 2 * len(frames)
    rms = float(np.sqrt(np.mean(np.array(s.fun[:n]) ** 2))) if n else None
    return {"state": q, "v0": math.sqrt(q[3] ** 2 + q[4] ** 2 + q[5] ** 2), "rms_px": rms}


def apex(state, k=0.03, t_max=3.0):
    best = (state[2], 0.0, state[0], state[1])
    for t, D, X, Z in path(state, t_max, k, 0.005):
        if Z > best[0]:
            best = (Z, t, D, X)
        elif Z < best[0] - 0.5:
            break
    return {"z": best[0], "t": best[1], "D": best[2], "X": best[3]}
