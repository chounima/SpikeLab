"""輸出分析影片與重點畫面海報。

上半：原始畫面（裁切放大）＋球的量測軌跡＋時間列＋事件字幕
下半：側視圖（網、三米線、底線、結果位置）＋依模型移動的球＋即時數據
實線/實心＝影片量到；虛線/空心＝模型推算
"""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import physics
from .io import FONT, FONT_BOLD, VideoOut, crop_of, np_pts, imwrite

F = {s: ImageFont.truetype(FONT, s) for s in (20, 24, 28)}
FB = {s: ImageFont.truetype(FONT_BOLD, s) for s in (24, 30)}
PANEL_H = 520
OUT_W = 1080


class Renderer:
    def __init__(self, cfg, video, res):
        self.cfg, self.v, self.res = cfg, video, res
        self.fps = res["fps"]
        self.cf = res["contact_frame"]
        self.jr, self.br = res["jump"], res["ball"]
        self.crop = crop_of(cfg, video)
        x0, y0, x1, y1 = self.crop
        self.sc = OUT_W / (x1 - x0)
        self.top_h = int((y1 - y0) * self.sc)
        self.W, self.H = OUT_W, self.top_h + PANEL_H
        b = cfg["ball"]
        self.meas = np_pts(b.get("track_px"))
        self.unc = np_pts(b.get("uncertain_px"))
        self.hit_px = tuple(b["hit_px"]) if b.get("hit_px") else None
        self.vis = b.get("visible_until_frame") or (max(self.meas) if self.meas else None)
        oc = b.get("outcome") or {}
        self.out_frame = oc["time_s"] * self.fps if oc.get("time_s") is not None else None
        self.has_model = bool(self.br and self.br.get("v0"))
        self.t_end = self.br["t_out"] if self.has_model and self.br["mode"] == "outcome" else (
            self.br["landing"]["tau"] if self.has_model and self.br.get("landing") else None)

    # ---------- 座標 ----------
    def to_top(self, p):
        x0, y0, _, _ = self.crop
        return ((p[0] - x0) * self.sc, (p[1] - y0) * self.sc)

    def sv(self, y, z, Y_MAX=4.0, Y_MIN=-9.5, Z_MAX=3.6):
        PX_L, PX_R = 60, self.W - 40
        PZ_B, PZ_T = self.H - 70, self.top_h + 70
        x = PX_L + (Y_MAX - y) / (Y_MAX - Y_MIN) * (PX_R - PX_L)
        return x, PZ_B - z / Z_MAX * (PZ_B - PZ_T)

    # ---------- 字幕 ----------
    def caption(self, f):
        cap = self.cfg.get("render", {}).get("captions") or []
        if cap:
            txt = ""
            for start, t in sorted(cap):
                if f >= start:
                    txt = t
            return txt, (255, 255, 255)
        a = self.cfg["attack"]
        tf, apex, cf = a.get("takeoff_frame"), self.jr["apex_frame"] if self.jr else None, self.cf
        if tf is not None and f < tf:
            return "助跑", (255, 255, 255)
        if apex is not None and f < apex - 1.5:
            return f"起跳（{tf / self.fps:.2f} 秒）→ 上升中", (120, 255, 120)
        if cf is not None and f < cf:
            return f"接近最高點（第 {apex:.0f} 幀）", (120, 255, 120)
        if cf is not None and f < cf + 1.5:
            h = self.jr.get("contact_h") if self.jr else None
            return f"觸球！{cf / self.fps:.2f} 秒" + (f"｜擊球高度約 {h:.2f}m" if h else ""), (255, 80, 80)
        if self.has_model and f < self.br["net_frame"] + 1.5:
            return f"球過網（約第 {self.br['net_frame']:.0f} 幀）", (255, 200, 60)
        if self.vis and f <= self.vis + 0.5 and self.has_model and self.br.get("vis_pos"):
            y = self.br["vis_pos"][2]
            where = f"過網約 {-y:.1f}m" if y < 0 else f"離網 {y:.1f}m"
            return f"第 {self.vis} 幀：{where}", (255, 200, 60)
        if self.out_frame and f < self.out_frame - 0.5:
            return "球看不清楚 → 下方用模型推算", (200, 200, 200)
        if self.out_frame and f < self.out_frame + 3:
            oc = self.cfg["ball"]["outcome"]
            what = {"hit_player": "打中對方球員", "landed": "落地", "blocked": "被攔網"}.get(oc.get("type"), "結果")
            z = f"（高約 {self.br['z_out']:.1f}m）" if self.has_model and self.br.get("z_out") is not None else ""
            return f"{oc['time_s']:.2f} 秒：{what}{z}", (255, 80, 80)
        return "", (255, 255, 255)

    # ---------- 畫一幀 ----------
    def frame(self, f, sub=0.0):
        x0, y0, x1, y1 = self.crop
        raw = self.v.frame(f)[y0:y1, x0:x1]
        top = cv2.resize(raw, (self.W, self.top_h), interpolation=cv2.INTER_CUBIC)
        img = Image.new("RGB", (self.W, self.H), (245, 245, 240))
        img.paste(Image.fromarray(cv2.cvtColor(top, cv2.COLOR_BGR2RGB)), (0, 0))
        d = ImageDraw.Draw(img, "RGBA")
        fc = f + sub
        tau = (fc - self.cf) / self.fps if self.cf is not None else -1

        # 上半：量到的軌跡
        if self.hit_px and tau >= 0:
            pts = [self.to_top(self.hit_px)] + [self.to_top(self.meas[k]) for k in sorted(self.meas) if k <= fc]
            if len(pts) > 1:
                d.line(pts, fill=(255, 60, 60), width=4)
            for p in pts:
                d.ellipse([p[0] - 9, p[1] - 9, p[0] + 9, p[1] + 9], outline=(255, 230, 0), width=3)
            up = [self.to_top(self.unc[k]) for k in sorted(self.unc) if k <= fc]
            if up:
                chain = [pts[-1]] + up
                for a_, b_ in zip(chain, chain[1:]):
                    self._dash(d, a_, b_, (255, 150, 40), 3)
                for p in up:
                    d.ellipse([p[0] - 8, p[1] - 8, p[0] + 8, p[1] + 8], outline=(255, 150, 40), width=2)
            hp = pts[0]
            d.text((hp[0] - 100, hp[1] - 40), "觸球點", font=FB[24], fill=(255, 230, 0),
                   stroke_width=3, stroke_fill=(0, 0, 0))
        head = f"第 {f} 幀　影片 {fc / self.fps:.2f} 秒" + (f"　觸球後 {tau:.2f} 秒" if tau >= 0 else "")
        d.rectangle([0, 0, self.W, 50], fill=(0, 0, 0, 170))
        d.text((14, 8), head, font=FB[30], fill=(255, 255, 255))
        slow = self.cfg.get("render", {}).get("slow", 4)
        d.text((self.W - 230, 12), f"慢動作 {1 / slow:.2g}×", font=F[24], fill=(200, 200, 200))
        txt, col = self.caption(f)
        if txt:
            d.rectangle([0, self.top_h - 60, self.W, self.top_h], fill=(0, 0, 0, 170))
            d.text((14, self.top_h - 52), txt, font=FB[30], fill=col)

        self._side_view(d, tau)
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    @staticmethod
    def _dash(d, a, b, col, w, seg=10):
        L = np.hypot(b[0] - a[0], b[1] - a[1])
        n = max(int(L / seg), 1)
        for i in range(0, n, 2):
            p = (a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n)
            q = (a[0] + (b[0] - a[0]) * min(i + 1, n) / n, a[1] + (b[1] - a[1]) * min(i + 1, n) / n)
            d.line([p, q], fill=col, width=w)

    def _side_view(self, d, tau):
        net_h = self.cfg["court"]["net_height_m"]
        sv = self.sv
        title = "側視圖"
        if self.has_model:
            title += f"（模型：剛擊出 {self.br['v0'] * 3.6:.0f} km/h、空氣阻力、重力）"
        d.text((14, self.top_h + 8), title, font=FB[24], fill=(30, 30, 30))
        gl = sv(0, 0)[1]
        d.line([sv(4.0, 0), sv(-9.5, 0)], fill=(90, 90, 90), width=3)
        for yy, lab in ((3, "我方三米線"), (-3, "對方三米線"), (-9, "對方底線")):
            x, _ = sv(yy, 0)
            for k in range(int(self.top_h + 70), int(gl), 14):
                d.line([(x, k), (x, k + 7)], fill=(40, 110, 200, 180), width=2)
            d.text((x - 50, gl + 8), lab, font=F[20], fill=(40, 110, 200))
        d.line([sv(0, 0), sv(0, net_h)], fill=(0, 0, 0), width=5)
        d.text((sv(0, 0)[0] - 100, sv(0, net_h)[1] + 40), f"網 {net_h}m", font=F[20], fill=(0, 0, 0))

        oc = self.cfg["ball"].get("outcome") or {}
        if oc.get("dist_past_net_m") is not None:
            rx, _ = sv(-oc["dist_past_net_m"], 0)
            if oc.get("type") == "hit_player":
                d.rectangle([rx - 10, sv(0, 1.7)[1], rx + 10, gl], fill=(140, 60, 160, 90), outline=(140, 60, 160))
                d.text((rx - 40, sv(0, 1.7)[1] - 30), "對方球員", font=F[20], fill=(140, 60, 160))
            d.text((rx - 46, gl + 8), f"過網約 {oc['dist_past_net_m']:g}m", font=F[20], fill=(140, 60, 160))

        if not self.has_model:
            if self.jr and self.jr.get("contact_h"):
                _, _, yh = physics.body_path(self.cfg, self.fps, self.jr)
                hx, hy = sv(yh, self.jr["contact_h"])
                d.ellipse([hx - 7, hy - 7, hx + 7, hy + 7], fill=(220, 30, 30))
            d.text((14, self.H - 36), "缺球的結果（時間＋位置），只畫擊球點", font=F[20], fill=(80, 80, 80))
            return
        br = self.br
        hx, hy = sv(br["y_hit"], br["z0"])
        d.ellipse([hx - 7, hy - 7, hx + 7, hy + 7], fill=(220, 30, 30))
        d.text((hx - 20, hy - 34), f"觸球 {br['z0']:.2f}m", font=F[20], fill=(220, 30, 30))
        if tau >= 0:
            t_end = min(tau, self.t_end) if self.t_end else tau
            ts = np.linspace(0, t_end, max(2, int(t_end * 200)))
            t_vis = (self.vis - self.cf) / self.fps if self.vis else 0
            path = [(t, sv(*physics.pos(br, t)[2:4])) for t in ts]
            vis = [p for t, p in path if t <= t_vis]
            est = [p for t, p in path if t >= t_vis]
            if len(vis) > 1:
                d.line(vis, fill=(220, 30, 30), width=5)
            for a_, b_ in zip(est[::2], est[1::2]):
                d.line([a_, b_], fill=(230, 120, 30), width=4)
            s, v, y, z, _ = physics.pos(br, t_end)
            bx, by = sv(y, z)
            measured = t_end <= t_vis
            if measured:
                d.ellipse([bx - 13, by - 13, bx + 13, by + 13], fill=(255, 210, 0), outline=(0, 0, 0), width=2)
            else:
                d.ellipse([bx - 13, by - 13, bx + 13, by + 13], outline=(230, 120, 30), width=4)
            box = [self.W - 420, self.top_h + 48, self.W - 20, self.top_h + 210]
            d.rectangle(box, fill=(255, 255, 225), outline=(150, 150, 150))
            done = self.t_end is not None and tau >= self.t_end
            tag = "影片可見（量測）" if measured else ("到達結果位置" if done else "看不清楚（模型推算）")
            d.text((box[0] + 12, box[1] + 8), tag, font=FB[24], fill=(200, 30, 30) if measured else (210, 100, 20))
            d.text((box[0] + 12, box[1] + 44), f"已飛行　{s:.1f} m", font=F[28], fill=(20, 20, 20))
            d.text((box[0] + 12, box[1] + 80), f"球速　　{v * 3.6:.0f} km/h", font=F[28], fill=(20, 20, 20))
            side = "我方 " if y > 0 else "過網 "
            d.text((box[0] + 12, box[1] + 116), f"離網　　{side}{abs(y):.1f} m　高 {z:.1f} m", font=F[24],
                   fill=(20, 20, 20))
        rng = ""
        if self.res.get("scenarios"):
            lo = min(r[2] for r in self.res["scenarios"])
            hi = max(r[2] for r in self.res["scenarios"])
            rng = f"（合理範圍 {lo:.0f}–{hi:.0f} km/h）"
        d.text((14, self.H - 36), f"實線＋實心點＝影片量到　虛線＋空心點＝模型推算{rng}", font=F[20], fill=(80, 80, 80))

    # ---------- 輸出 ----------
    def default_range(self):
        r = self.cfg.get("render", {}).get("frames")
        if r:
            return r
        a = self.cfg["attack"]
        start = (a.get("takeoff_frame") or self.cf or 0) - 10
        end = (self.out_frame or (self.vis or self.cf or 0)) + 15
        return [max(0, int(start)), min(self.v.n - 1, int(end))]

    def hold_frames(self):
        h = self.cfg.get("render", {}).get("hold_frames")
        if h:
            return set(h)
        s = set()
        for x in (self.cf, self.vis, self.out_frame):
            if x is not None:
                s.add(int(round(x + 0.49)))
        return s

    def video(self, dest):
        f0, f1 = self.default_range()
        slow = self.cfg.get("render", {}).get("slow", 4)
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
        """重點畫面拼圖：觸球、最後可見、結果。"""
        keys = sorted(self.hold_frames())
        if not keys:
            f0, f1 = self.default_range()
            keys = [(f0 + f1) // 2]
        tiles = [cv2.resize(self.frame(k), (self.W // 2, self.H // 2)) for k in keys]
        imwrite(dest, np.hstack(tiles))
        return dest, keys
