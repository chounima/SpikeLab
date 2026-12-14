"""球員能力分析表：把分析結果換成 1–5 級評等，輸出 Markdown 段落與圖卡。

評等區間是業餘參考值（不是官方標準），依 player.gender 切換男/女。
"""
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .io import FONT, FONT_BOLD, imwrite

LEVELS = {1: "待加強", 2: "偏弱", 3: "一般", 4: "良好", 5: "優秀"}
INF = math.inf

# (上限, 等級)：數值 < 上限 即為該等級
BANDS = {
    "male": {
        "jump_cm": [(30, 1), (40, 2), (50, 3), (65, 4), (INF, 5)],
        "v0_kmh": [(45, 1), (60, 2), (75, 3), (90, 4), (INF, 5)],
    },
    "female": {
        "jump_cm": [(22, 1), (30, 2), (40, 3), (52, 4), (INF, 5)],
        "v0_kmh": [(35, 1), (45, 2), (60, 3), (75, 4), (INF, 5)],
    },
}
ABOVE_NET = [(0.10, 1), (0.25, 2), (0.40, 3), (0.60, 4), (INF, 5)]
TIMING_MS = [(40, 5), (80, 4), (130, 3), (200, 2), (INF, 1)]   # 離最高點越近越好


def _band(x, bands):
    for up, lv in bands:
        if x < up:
            return lv
    return bands[-1][1]


def _depth_level(past_net):
    if past_net > 9:
        return 2, "出界"
    return _band(past_net, [(3, 1), (4.5, 2), (6, 3), (7.5, 4), (INF, 5)]), "界內"


def evaluate(cfg, res):
    """回傳評等列：(項目, 數值文字, 等級或 None, 說明)。"""
    g = cfg["player"].get("gender") or "male"
    B = BANDS.get(g, BANDS["male"])
    jr, br = res["jump"], res["ball"]
    rows = []
    if jr:
        cm = jr["jump_h"] * 100
        rows.append(("跳躍高度", f"{cm:.0f} cm", _band(cm, B["jump_cm"]), "滯空時間換算的重心上升"))
        if jr.get("contact_h"):
            rows.append(("擊球高度", f"{jr['contact_h']:.2f} m", _band(jr["above_net"], ABOVE_NET),
                         f"高出網 {jr['above_net'] * 100:.0f} cm"))
        if "contact_after_apex" in jr:
            ms = jr["contact_after_apex"] * 1000
            side = "晚" if ms > 0 else "早"
            rows.append(("擊球時機", f"{side} {abs(ms):.0f} ms", _band(abs(ms), TIMING_MS),
                         "相對最高點；越接近 0 越好"))
    if br and br.get("v0"):
        v = br["v0"] * 3.6
        lv = _band(v, B["v0_kmh"])
        note = "剛擊出時"
        if res.get("scenarios"):
            lo = min(r[2] for r in res["scenarios"])
            hi = max(r[2] for r in res["scenarios"])
            note += f"，範圍 {lo:.0f}–{hi:.0f}"
        rows.append(("球速", f"{v:.0f} km/h", lv, note))
        if br.get("landing"):
            pn = br["landing"]["past_net"]
            lv, io_ = _depth_level(pn)
            rows.append(("落點深度", f"過網 {pn:.1f} m", lv, f"沒人碰時的落點（{io_}）"))
    if jr and br and br.get("y_hit") and jr.get("contact_h"):
        from .physics import max_down_angle
        ang = max_down_angle(jr["contact_h"], br["y_hit"], cfg["court"]["net_height_m"])
        rows.append(("下壓空間", f"{ang:.0f}°", None, "能越網的最大下壓角（資訊，不評等）"))
    return rows


def summary(rows):
    rated = [r for r in rows if r[2] is not None]
    if not rated:
        return [], [], "待加強"
    best = sorted(rated, key=lambda r: -r[2])
    strengths = [r[0] for r in best if r[2] >= 4]
    weak = [r[0] for r in reversed(best) if r[2] <= 2]
    if not weak:
        lo = min(r[2] for r in rated)
        if lo < max(r[2] for r in rated):
            weak = [r[0] for r in rated if r[2] == lo]
            strengths = [n for n in strengths if n not in weak]
            return strengths, weak, "相對弱項"
    return strengths, weak, "待加強"


def markdown(cfg, rows):
    if not rows:
        return ""
    g = "女" if cfg["player"].get("gender") == "female" else "男"
    L = ["## 球員能力分析表", "", f"（業餘{g}子參考值，不是官方標準）", "",
         "| 項目 | 數值 | 等級 | 說明 |", "|---|---|---|---|"]
    for name, val, lv, note in rows:
        stars = "—" if lv is None else "★" * lv + "☆" * (5 - lv) + f" {LEVELS[lv]}"
        L.append(f"| {name} | {val} | {stars} | {note} |")
    s, w, wl = summary(rows)
    L.append("")
    if s:
        L.append(f"- **強項：**{'、'.join(s)}")
    if w:
        L.append(f"- **{wl}：**{'、'.join(w)}")
    return "\n".join(L) + "\n"


def card(cfg, rows, dest):
    """能力分析表圖卡（PNG）。"""
    f = {s: ImageFont.truetype(FONT, s) for s in (22, 26, 30)}
    fb = {s: ImageFont.truetype(FONT_BOLD, s) for s in (26, 30, 34, 40)}
    W, row_h, top = 1200, 84, 190
    H = top + row_h * len(rows) + 170
    img = Image.new("RGB", (W, H), (250, 250, 246))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 120], fill=(28, 40, 70))
    d.text((36, 22), "球員能力分析表", font=fb[40], fill=(255, 255, 255))
    p = cfg["player"]
    sub = cfg["name"]
    if p.get("height_m"):
        sub += f"　身高 {p['height_m'] * 100:.0f} cm"
    sub += f"　網高 {cfg['court']['net_height_m']} m　" + ("後排攻擊" if cfg["attack"].get("type") == "back_row" else "前排攻擊")
    d.text((36, 76), sub, font=f[26], fill=(200, 210, 230))
    cols = (36, 240, 470, 760)
    for x, h in zip(cols, ("項目", "數值", "等級", "說明")):
        d.text((x, 140), h, font=fb[26], fill=(90, 90, 90))
    d.line([(30, 180), (W - 30, 180)], fill=(180, 180, 180), width=2)
    colors = {1: (210, 70, 60), 2: (230, 140, 60), 3: (200, 180, 60), 4: (90, 170, 90), 5: (40, 130, 200)}
    for i, (name, val, lv, note) in enumerate(rows):
        y = top + i * row_h
        if i % 2:
            d.rectangle([30, y - 6, W - 30, y + row_h - 14], fill=(240, 240, 234))
        d.text((cols[0], y + 10), name, font=fb[34], fill=(30, 30, 30))
        d.text((cols[1], y + 12), val, font=f[30], fill=(30, 30, 30))
        if lv is None:
            d.text((cols[2], y + 12), "—", font=f[30], fill=(140, 140, 140))
        else:
            for k in range(5):
                x = cols[2] + k * 40
                d.rectangle([x, y + 16, x + 32, y + 44], fill=colors[lv] if k < lv else (220, 220, 215))
            d.text((cols[2] + 210, y + 14), LEVELS[lv], font=fb[26], fill=colors[lv])
        d.text((cols[3], y + 16), note, font=f[22], fill=(80, 80, 80))
    s, w, wl = summary(rows)
    y = top + len(rows) * row_h + 10
    if s:
        d.text((36, y), "強項：" + "、".join(s), font=fb[30], fill=(40, 130, 200))
        y += 46
    if w:
        d.text((36, y), f"{wl}：" + "、".join(w), font=fb[30], fill=(210, 70, 60))
    g = "女" if cfg["player"].get("gender") == "female" else "男"
    d.text((36, H - 40), f"評等為業餘{g}子參考值；數字來源與誤差見 report.md", font=f[22], fill=(130, 130, 130))
    imwrite(dest, cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR))
    return dest
