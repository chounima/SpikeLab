"""接球分析影片與重點畫面。

上半：原始畫面＋來球（紅）＋一傳軌跡（藍），點位都已修正鏡頭平移
下半：側視圖（橫軸 = 接球方離網距離）：來球、接球者、一傳弧線、舉球員、一傳目標區
實線＝影片量到；虛線＝模型推算
"""
import cv2
import numpy as np
from PIL import Image, ImageDraw

from . import geometry, physics
from .io import VideoOut, crop_of, imwrite, np_pts
from .render import F, FB, OUT_W, PANEL_H, Renderer

_dash = Renderer._dash


class ReceiveRenderer:
    def __init__(self, cfg, video, r, spike_res=None):
        self.cfg, self.v, self.r = cfg, video, r
        self.rc = cfg["receive"]
        self.fps, self.cf, self.acf = r["fps"], r["contact_frame"], r.get("attack_contact_frame")
        self.cam, self.k = r["cam"], r["k"]
        self.br = ((spike_res or {}).get("ball") or {}) if spike_res else {}
        rend = self.rc.get("render") or {}
        c = rend.get("crop") or (cfg.get("render") or {}).get("crop")
        self.crop = tuple(c) if c else crop_of(cfg, video)
        x0, y0, x1, y1 = self.crop
        self.sc = OUT_W / (x1 - x0)
        self.top_h = int((y1 - y0) * self.sc)
        self.W, self.H = OUT_W, self.top_h + PANEL_H
        self.pass_px = np_pts(self.rc.get("pass_track_px"))
        b = cfg.get("ball") or {}
        self.in_px = np_pts(b.get("track_px"))
        if b.get("hit_px") and self.acf is not None:
            self.in_px[int(round(self.acf))] = tuple(b["hit_px"])
        self.set_f = (self.rc.get("setter") or {}).get("frame")
        self.last_meas = max(self.pass_px) if self.pass_px else None
        self.state = r.get("state")
        self.pass_path = geometry.path(self.state, ((self.set_f or self.cf + 45) - self.cf) / self.fps, self.k) \
            if self.state else []

    # ---------- 座標 ----------
    def to_top(self, p, f_pt, f_now):
        """f_pt 幀量到的像素，畫在 f_now 幀上（補鏡頭平移差）。"""
        a, b = self.cam.p(f_pt), self.cam.p(f_now)
        x0, y0, _, _ = self.crop
        return ((p[0] + b[0] - a[0] - x0) * self.sc, (p[1] + b[1] - a[1] - y0) * self.sc)

    def sv(self, d, z, D_MIN=-3.5, D_MAX=10.0, Z_MAX=4.4):
        PX_L, PX_R = 60, self.W - 40
        PZ_B, PZ_T = self.H - 70, self.top_h + 70
        return PX_L + (d - D_MIN) / (D_MAX - D_MIN) * (PX_R - PX_L), PZ_B - z / Z_MAX * (PZ_B - PZ_T)

    # ---------- 字幕 ----------
    def caption(self, f):
        cap = (self.rc.get("render") or {}).get("captions") or []
        if cap:
            txt = ""
            for start, t in sorted(cap):
                if f >= start:
                    txt = t
            return txt, (255, 255, 255)
        r, ready = self.r, self.rc.get("ready_frame")
        if ready is not None and f < ready:
            return "準備姿勢", (255, 255, 255)
        if self.acf is not None and f < self.acf:
            return "降重心、判斷球路", (120, 255, 120)
        if f < self.cf - 0.5:
            v = f"來球約 {r['v_in'] * 3.6:.0f} km/h" if r.get("v_in") else "來球"
            return v, (255, 120, 120)
        if f < self.cf + 1.5:
            re = f"｜反應 {r['reaction']:.2f} 秒" if r.get("reaction") is not None else ""
            return f"接球！{self.cf / self.fps:.2f} 秒{re}", (255, 80, 80)
        if r.get("apex_frame") and f < r["apex_frame"] - 1:
            return f"一傳上升（接起約 {r['v_out'] * 3.6:.0f} km/h）", (120, 200, 255)
        if self.set_f and f < self.set_f - 0.5:
            return f"最高約 {r['apex']['z']:.1f} m → 往舉球員", (120, 200, 255)
        if r.get("dest_from_net") is not None:
            return f"舉球員接到：離網約 {r['dest_from_net']:.1f} m（目標 {r['target_from_net']:g} m）", (255, 200, 60)
        return "", (255, 255, 255)

    # ---------- 一幀 ----------
    def frame(self, f, sub=0.0):
        x0, y0, x1, y1 = self.crop
        raw = self.v.frame(f)[y0:y1, x0:x1]
        top = cv2.resize(raw, (self.W, self.top_h), interpolation=cv2.INTER_CUBIC)
        img = Image.new("RGB", (self.W, self.H), (245, 245, 240))
        img.paste(Image.fromarray(cv2.cvtColor(top, cv2.COLOR_BGR2RGB)), (0, 0))
        d = ImageDraw.Draw(img, "RGBA")
        fc = f + sub

        # 來球（紅）：對方觸球 → 接球
        if self.acf is not None and self.acf <= fc <= self.cf + 10:
            pts = [self.to_top(self.in_px[k], k, f) for k in sorted(self.in_px) if k <= min(fc, self.cf + 3)]
            if len(pts) > 1:
                d.line(pts, fill=(255, 60, 60, 200), width=3)
        # 接球點
        D0, X0, Z0, _ = self.r["start"]
        if fc >= self.cf - 0.5:
            u, v = self.cam.project(D0, X0, Z0, f)
            p = self.to_top((u, v), f, f)
            d.ellipse([p[0] - 12, p[1] - 12, p[0] + 12, p[1] + 12], outline=(255, 60, 200), width=4)
            d.text((p[0] - 60, p[1] + 16), "接球點", font=FB[24], fill=(255, 120, 220), stroke_width=3, stroke_fill=(0, 0, 0))
        # 一傳（藍）
        if fc >= self.cf:
            pts = [self.to_top(self.pass_px[k], k, f) for k in sorted(self.pass_px) if k <= fc]
            if len(pts) > 1:
                d.line(pts, fill=(40, 170, 255), width=4)
            for p in pts[-1:]:
                d.ellipse([p[0] - 10, p[1] - 10, p[0] + 10, p[1] + 10], outline=(255, 230, 0), width=3)

        tau = (fc - self.cf) / self.fps
        head = f"第 {f} 幀　影片 {fc / self.fps:.2f} 秒" + (f"　接球後 {tau:.2f} 秒" if tau >= 0 else "")
        d.rectangle([0, 0, self.W, 50], fill=(0, 0, 0, 170))
        d.text((14, 8), head, font=FB[30], fill=(255, 255, 255))
        slow = (self.rc.get("render") or {}).get("slow", 4)
        d.text((self.W - 230, 12), f"慢動作 {1 / slow:.2g}×", font=F[24], fill=(200, 200, 200))
        txt, col = self.caption(f)
        if txt:
            d.rectangle([0, self.top_h - 60, self.W, self.top_h], fill=(0, 0, 0, 170))
            d.text((14, self.top_h - 52), txt, font=FB[30], fill=col)
        self._side(d, fc)
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    def _side(self, d, fc):
        sv, r, cam = self.sv, self.r, self.cam
        net_h = self.cfg["court"]["net_height_m"]
        d.text((14, self.top_h + 8), "側視圖（接球方；橫軸＝離網距離）", font=FB[24], fill=(30, 30, 30))
        gl = sv(0, 0)[1]
        d.line([sv(-3.5, 0), sv(10, 0)], fill=(90, 90, 90), width=3)
        for x_, lab in ((-3, "對方三米線"), (3, "三米線"), (9, "底線")):
            x, _ = sv(x_, 0)
            for k in range(int(self.top_h + 70), int(gl), 14):
                d.line([(x, k), (x, k + 7)], fill=(40, 110, 200, 180), width=2)
            d.text((x - 40, gl + 8), lab, font=F[20], fill=(40, 110, 200))
        d.line([sv(0, 0), sv(0, net_h)], fill=(0, 0, 0), width=5)
        d.text((sv(0, 0)[0] + 8, sv(0, net_h)[1] - 4), f"網 {net_h}m", font=F[20], fill=(0, 0, 0))

        # 一傳目標區
        t = r["target_from_net"]
        a_, b_ = sv(t - 0.5, 0)[0], sv(t + 0.5, 0)[0]
        d.rectangle([a_, sv(0, 3.2)[1], b_, gl], fill=(90, 190, 90, 45))
        d.text((a_ - 6, sv(0, 3.2)[1] - 26), "一傳目標", font=F[20], fill=(50, 140, 50))
        # 接球者、舉球員
        D0, X0, Z0, _ = r["start"]
        rx = sv(cam.from_net(D0), 0)[0]
        d.rectangle([rx - 9, sv(0, 1.6)[1], rx + 9, gl], fill=(170, 60, 160, 90), outline=(170, 60, 160))
        d.text((rx - 30, sv(0, 1.6)[1] - 28), "接球者", font=F[20], fill=(170, 60, 160))
        if r.get("setter_pos"):
            sx = sv(cam.from_net(r["setter_pos"][0]), 0)[0]
            d.rectangle([sx - 9, sv(0, 1.7)[1], sx + 9, gl], fill=(40, 150, 90, 90), outline=(40, 150, 90))
            d.text((sx - 30, sv(0, 1.7)[1] - 28), "舉球員", font=F[20], fill=(40, 150, 90))

        # 來球（扣球模型）
        if self.br.get("v0") and self.acf is not None and fc >= self.acf:
            t_end = min((fc - self.acf) / self.fps, (self.cf - self.acf) / self.fps)
            ts = np.linspace(0, t_end, max(2, int(t_end * 200)))
            pts = [sv(-physics.pos(self.br, x)[2], physics.pos(self.br, x)[3]) for x in ts]
            if len(pts) > 1:
                d.line(pts, fill=(220, 40, 40, 200), width=4)
        # 一傳弧線
        box_txt = None
        if self.state and fc >= self.cf:
            tau = (fc - self.cf) / self.fps
            t_meas = (self.last_meas - self.cf) / self.fps if self.last_meas else 0
            seg = [(t_, sv(cam.from_net(D), Z)) for t_, D, X, Z in self.pass_path if t_ <= tau]
            sol = [p for t_, p in seg if t_ <= t_meas]
            est = [p for t_, p in seg if t_ >= t_meas]
            if len(sol) > 1:
                d.line(sol, fill=(30, 120, 220), width=5)
            for a2, b2 in zip(est[::2], est[1::2]):
                d.line([a2, b2], fill=(230, 120, 30), width=4)
            if seg:
                tt = min(tau, self.pass_path[-1][0])
                D, X, Z = geometry.simulate(self.state, tt, self.k)
                v = geometry.speed(self.state, tt, self.k)
                bx, by = sv(cam.from_net(D), Z)
                meas = tt <= t_meas
                if meas:
                    d.ellipse([bx - 12, by - 12, bx + 12, by + 12], fill=(255, 210, 0), outline=(0, 0, 0), width=2)
                else:
                    d.ellipse([bx - 12, by - 12, bx + 12, by + 12], outline=(230, 120, 30), width=4)
                box_txt = ("影片可見（量測）" if meas else "模型推算",
                           [f"高　　{Z:.1f} m", f"離網　{cam.from_net(D):.1f} m", f"球速　{v * 3.6:.0f} km/h"])
        elif r.get("v_in"):
            box_txt = ("來球", [f"到手上　{r['v_in'] * 3.6:.0f} km/h",
                              f"反應　　{r['reaction']:.2f} 秒" if r.get("reaction") is not None else ""])
        if box_txt:
            box = [self.W - 360, self.top_h + 48, self.W - 20, self.top_h + 200]
            d.rectangle(box, fill=(255, 255, 225), outline=(150, 150, 150))
            d.text((box[0] + 12, box[1] + 8), box_txt[0], font=FB[24], fill=(200, 60, 30))
            for i, ln in enumerate(box_txt[1]):
                d.text((box[0] + 12, box[1] + 44 + i * 34), ln, font=F[24], fill=(20, 20, 20))
        d.text((14, self.H - 36), "紅＝來球　藍實線＝一傳（影片量到）　橘虛線＝模型推算", font=F[20], fill=(80, 80, 80))

    # ---------- 輸出 ----------
    def default_range(self):
        r = (self.rc.get("render") or {}).get("frames")
        if r:
            return r
        start = (self.acf if self.acf is not None else self.cf) - 12
        end = (self.set_f or self.cf + 40) + 8
        return [max(0, int(start)), min(self.v.n - 1, int(end))]

    def hold_frames(self):
        h = (self.rc.get("render") or {}).get("hold_frames")
        if h:
            return set(h)
        s = {int(round(self.cf + 0.49))}
        if self.r.get("apex_frame"):
            s.add(int(round(self.r["apex_frame"])))
        if self.set_f:
            s.add(int(self.set_f))
        return s

    def video(self, dest):
        f0, f1 = self.default_range()
        slow = (self.rc.get("render") or {}).get("slow", 4)
        holds = self.hold_frames()
        out = VideoOut(dest, round(self.fps), (self.W, self.H))
        for f in range(f0, f1 + 1):
            for k in range(slow):
                img = self.frame(f, k / slow)
                out.write(img)
            if f in holds:
                for _ in range(round(self.fps)):
                    out.write(img)
        out.close()
        return dest, out.codec, (f0, f1)

    def poster(self, dest):
        keys = sorted(self.hold_frames())
        tiles = [cv2.resize(self.frame(k), (self.W // 2, self.H // 2)) for k in keys]
        imwrite(dest, np.hstack(tiles))
        return dest, keys
