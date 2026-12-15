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



def advice(cfg, res, rows):
    """建言：從數字自動產生 ＋ case.yaml 的 coaching（看影片後的技術觀察）。
    每條一行：「重點：說明 → 怎麼改」。回傳 (優點, 缺點與建議, 拍攝建議)。
    """
    jr, br = res["jump"] or {}, res["ball"] or {}
    lv = {r[0]: r[2] for r in rows}
    pros, cons, tips = [], [], []

    if lv.get("擊球時機") is not None:
        ms = jr["contact_after_apex"] * 1000
        side = "晚" if ms > 0 else "早"
        if lv["擊球時機"] >= 4:
            pros.append(f"擊球時機好：最高點附近觸球（{side} {abs(ms):.0f} ms），跳的高度都用上")
        elif lv["擊球時機"] <= 2:
            fix = "早一點起跳" if ms > 0 else "晚一點起跳"
            cons.append(f"擊球時機偏{side} {abs(ms):.0f} ms：少了 {jr['height_loss'] * 100:.0f} cm 高度 → {fix}")
    if lv.get("擊球高度") is not None:
        an = jr["above_net"] * 100
        if lv["擊球高度"] >= 4:
            pros.append(f"擊球點高：約 {jr['contact_h']:.2f} m，高出網 {an:.0f} cm")
        elif lv["擊球高度"] <= 2:
            cons.append(f"擊球點偏低：只高出網 {an:.0f} cm → 在最高點、手臂伸直擊球")
    if lv.get("跳躍高度") is not None:
        cm = jr["jump_h"] * 100
        if lv["跳躍高度"] >= 4:
            pros.append(f"彈跳好：重心上升約 {cm:.0f} cm")
        elif lv["跳躍高度"] <= 3:
            cons.append(f"跳躍 {cm:.0f} cm（{LEVELS[lv['跳躍高度']]}）→ 練最後兩步煞車、擺臂，加強下肢爆發力")
    if lv.get("球速") is not None:
        v = br["v0"] * 3.6
        if lv["球速"] >= 4:
            pros.append(f"球速佳：剛擊出約 {v:.0f} km/h")
        elif lv["球速"] <= 2:
            cons.append(f"球速偏慢：約 {v:.0f} km/h → 完整揮臂、手腕下壓、在最高點擊球")
    if br.get("landing"):
        pn = br["landing"]["past_net"]
        if pn > 9:
            cons.append(f"球會出界：沒人碰會落在過網 {pn:.1f} m → 加大下壓或收一點力")
        elif lv.get("落點深度", 0) >= 4:
            pros.append(f"落點深：沒人碰會落在過網 {pn:.1f} m，在對方後場")
    if cfg["attack"].get("type") == "back_row" and jr.get("contact_h") and br.get("y_hit"):
        from .physics import max_down_angle
        ang = max_down_angle(jr["contact_h"], br["y_hit"], cfg["court"]["net_height_m"])
        if ang < 15:
            cons.append(f"後排下壓空間只有 {ang:.0f}°：球近乎平飛 → 靠球速和落點，打後場空檔或兩人中間")

    cam = cfg.get("camera") or {}
    if cam.get("view") != "side":
        tips.append("從側面、靠近、不隔網拍：能直接量觸球點離網、看手臂是否伸直、手腕是否下壓")
    if res["fps"] < 50:
        tips.append(f"開 120fps 慢動作（目前 {res['fps']:.0f}fps），起跳、觸球幀會更準")
    if not cfg["player"].get("standing_reach_m"):
        tips.append("量一下站立摸高：擊球高度不用再靠身高比例推估")

    co = cfg.get("coaching") or {}
    pros += co.get("pros") or []
    cons += co.get("cons") or []
    tips += co.get("filming") or []
    return pros, cons, tips


def _ref(cfg):
    g = "女" if cfg["player"].get("gender") == "female" else "男"
    return f"業餘{g}子參考值"


def markdown(cfg, rows, res):
    if not rows:
        return ""
    L = ["## 球員能力分析表", "", f"（{_ref(cfg)}，不是官方標準）", "",
         "| 項目 | 數值 | 等級 | 說明 |", "|---|---|---|---|"]
    for name, val, lv, note in rows:
        stars = "—" if lv is None else "★" * lv + "☆" * (5 - lv) + f" {LEVELS[lv]}"
        L.append(f"| {name} | {val} | {stars} | {note} |")
    pros, cons, tips = advice(cfg, res, rows)
    for title, items in (("優點", pros), ("缺點與建議", cons), ("拍攝建議", tips)):
        if items:
            L += ["", f"### {title}", ""] + [f"- {x}" for x in items]
    return "\n".join(L) + "\n"


def _wrap(text, font, width, d):
    lines, cur = [], ""
    for ch in text:
        if d.textlength(cur + ch, font=font) > width:
            lines.append(cur)
            cur = "　" + ch
        else:
            cur += ch
    return lines + [cur] if cur else lines


def card(cfg, rows, res, dest):
    """扣球能力分析表圖卡（PNG）：評等表 ＋ 優點／缺點與建議／拍攝建議。"""
    p = cfg["player"]
    sub = cfg["name"]
    if p.get("height_m"):
        sub += f"　身高 {p['height_m'] * 100:.0f} cm"
    sub += f"　網高 {cfg['court']['net_height_m']} m　" + ("後排攻擊" if cfg["attack"].get("type") == "back_row" else "前排攻擊")
    return draw_card("球員能力分析表", sub, rows, advice(cfg, res, rows),
                     f"評等為{_ref(cfg)}；數字來源與誤差見 report.md", dest)


def draw_card(title, sub, rows, adv, foot, dest):
    """通用能力表圖卡：rows = [(項目, 數值, 等級|None, 說明)]，adv = (優點, 缺點與建議, 拍攝建議)。"""
    f = {s: ImageFont.truetype(FONT, s) for s in (22, 24, 26, 30)}
    fb = {s: ImageFont.truetype(FONT_BOLD, s) for s in (26, 30, 34, 40)}
    W, row_h, top = 1200, 84, 190
    pros, cons, tips = adv
    sections = [("優點", pros, (40, 130, 200)), ("缺點與建議", cons, (210, 70, 60)),
                ("拍攝建議", tips, (110, 110, 110))]
    meas = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    laid = [(t, [_wrap("• " + x, f[24], W - 100, meas) for x in items], c) for t, items, c in sections if items]
    adv_h = sum(50 + sum(len(b) for b in bl) * 36 + 10 for _, bl, _ in laid)
    H = top + row_h * len(rows) + 20 + adv_h + 60

    img = Image.new("RGB", (W, H), (250, 250, 246))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 120], fill=(28, 40, 70))
    d.text((36, 22), title, font=fb[40], fill=(255, 255, 255))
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

    y = top + len(rows) * row_h + 20
    for title, blocks, col in laid:
        d.rectangle([30, y + 6, 38, y + 38], fill=col)
        d.text((50, y), title, font=fb[30], fill=col)
        y += 50
        for bl in blocks:
            for ln in bl:
                d.text((50, y), ln, font=f[24], fill=(40, 40, 40))
                y += 36
        y += 10
    d.text((36, H - 40), foot, font=f[22], fill=(130, 130, 130))
    imwrite(dest, cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR))
    return dest
