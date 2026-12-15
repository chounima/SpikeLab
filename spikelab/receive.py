"""接球（防守／一傳）分析：反應、判斷、卸力、一傳高度、到位。

設定在 case.yaml 的 receive 區塊；需要 camera.model（見 geometry.py）。
同一支影片的扣球分析（attack / ball）有做的話，來球速度、扣球觸球幀會直接拿來用。
"""
import math

from . import geometry, physics
from .ability import LEVELS, _band, draw_card
from .io import np_pts

INF = math.inf
# 評等區間（業餘參考值，男女共用）
READY_MS = [(0, 1), (100, 2), (200, 3), (350, 4), (INF, 5)]        # 對方觸球前多久降好重心（越早越好）
ABSORB = [(0.45, 5), (0.55, 4), (0.70, 3), (0.85, 2), (INF, 1)]    # 接起後球速 ÷ 來球速度（越小越會卸力）
PASS_H = [(2.0, 1), (2.5, 2), (3.0, 3), (3.5, 4), (INF, 5)]         # 一傳最高點（m）
ON_TARGET = [(0.5, 5), (1.0, 4), (1.5, 3), (2.5, 2), (INF, 1)]      # 到舉球位置與目標的距離（m）


def _frame(rc, key_t, key_f, fps):
    if rc.get(key_t) is not None:
        return rc[key_t] * fps
    return rc.get(key_f)


def _pos(cam, d, default_z=0.0):
    """位置設定 → (D, X, Z, 來源)。可給 dist_from_net_m/lateral_m，或 feet_px + frame（用腳的像素推）。"""
    if not d:
        return None
    z = d.get("height_m", default_z)
    if d.get("dist_from_net_m") is not None:
        return cam.D_of(d["dist_from_net_m"]), d.get("lateral_m") or 0.0, z, "設定"
    if d.get("feet_px"):
        loc = cam.locate(*d["feet_px"], f=d.get("feet_frame", d.get("frame")))
        if loc:
            D, X = loc
            fw = d.get("forward_m", 0.0)     # 手在身體前方（面向網）→ 往網的方向移
            D += fw if D < cam.net else -fw
            return D, X, z, "腳的位置推算"
    return None


def analyze(cfg, video, spike_res=None):
    rc = cfg.get("receive")
    if not rc:
        raise SystemExit("case.yaml 沒有 receive 區塊（見 cases/_template/case.yaml）")
    fps = physics.fps_of(cfg, video.fps)
    k = (cfg.get("ball") or {}).get("drag_k", 0.03)
    cf = _frame(rc, "contact_time_s", "contact_frame", fps)
    acf = rc.get("attack_contact_frame")
    if acf is None and spike_res:
        acf = spike_res.get("contact_frame")
    r = {"fps": fps, "contact_frame": cf, "attack_contact_frame": acf, "k": k}

    if acf is not None and cf is not None:
        r["reaction"] = (cf - acf) / fps
    if rc.get("ready_frame") is not None and acf is not None:
        r["ready_lead"] = (acf - rc["ready_frame"]) / fps

    # 來球速度
    br = (spike_res or {}).get("ball") or {}
    if rc.get("incoming_kmh"):
        r["v_in"], r["v_in_src"] = rc["incoming_kmh"] / 3.6, "設定"
    elif br.get("v_end"):
        r["v_in"], r["v_in_src"] = br["v_end"], "扣球模型到達時球速"

    cam = geometry.Cam(cfg, video)
    trk = np_pts(rc.get("pass_track_px"))
    setter = rc.get("setter") or {}
    rend = rc.get("render") or {}
    lo = min([f for f in (acf, cf, (rend.get("frames") or [None])[0]) if f is not None] or [0])
    hi = max(list(trk) + [setter.get("frame") or 0, (rend.get("frames") or [0, 0])[1], int(cf or 0) + 1])
    cam.load_pan(video, max(0, int(lo) - 14), min(video.n - 1, int(hi) + 10))   # 涵蓋輸出影片的範圍
    r["cam"] = cam

    start = _pos(cam, rc.get("contact"), 0.7)
    if start is None:
        raise SystemExit("receive.contact 要有 dist_from_net_m（或 feet_px + frame）")
    r["start"] = start
    sp = _pos(cam, setter, 2.0) if setter else None
    r["setter_pos"] = sp

    if trk and cf is not None:
        anchors = []
        if sp and setter.get("frame") and setter.get("anchor_weight", 5.0) > 0:
            # 舉球員接到球：球就在他手上（量到的人的位置，當作軌跡終點的約束）
            anchors.append((setter["frame"], sp[0], sp[1], sp[2], setter.get("anchor_weight", 5.0)))
        fr = geometry.fit(cam, trk, cf, fps, (start[0], start[1], start[2], rc.get("contact_weight", 10.0)), k,
                          anchors=anchors, v_guess=(2, 1, 8))
        if anchors:
            free = geometry.fit(cam, trk, cf, fps, (start[0], start[1], start[2], rc.get("contact_weight", 10.0)), k,
                                v_guess=(2, 1, 8))
            r["fit_free"] = free
        st = fr["state"]
        r.update(fit=fr, state=st, v_out=fr["v0"])
        r["apex"] = ap = geometry.apex(st, k)
        r["apex_frame"] = cf + ap["t"] * fps
        r["apex_from_net"] = cam.from_net(ap["D"])
        # 舉球那一幀的球（軌跡推算）
        if setter.get("frame"):
            D, X, Z = geometry.simulate(st, (setter["frame"] - cf) / fps, k)
            r["ball_at_set"] = (cam.from_net(D), X, Z)
            r["set_t"] = (setter["frame"] - cf) / fps
        if r.get("v_in"):
            r["absorb"] = r["v_out"] / r["v_in"]
        ang = math.degrees(math.atan2(st[5], math.hypot(st[3], st[4])))
        r["out_angle"] = ang

    # 一傳落點：舉球員位置優先（量到的人），沒有就用軌跡
    tgt = rc.get("target") or {}
    r["target_from_net"] = tgt.get("dist_from_net_m", 1.0)
    if sp:
        r["dest_from_net"], r["dest_lat"], r["dest_src"] = cam.from_net(sp[0]), sp[1], "舉球員位置"
    elif r.get("ball_at_set"):
        r["dest_from_net"], r["dest_lat"], r["dest_src"] = r["ball_at_set"][0], r["ball_at_set"][1], "軌跡推算"
    if r.get("dest_from_net") is not None:
        r["dest_err"] = abs(r["dest_from_net"] - r["target_from_net"])
        if tgt.get("lateral_m") is not None and r.get("dest_lat") is not None:
            r["dest_err"] = math.hypot(r["dest_err"], r["dest_lat"] - tgt["lateral_m"])
    return r


# ---------------- 評等與建言 ----------------
def evaluate(cfg, r):
    rows = []
    if r.get("reaction") is not None:
        rows.append(("反應時間", f"{r['reaction']:.2f} 秒", None, "對方觸球 → 接到球（球速決定，不評等）"))
    if r.get("v_in"):
        rows.append(("來球速度", f"{r['v_in'] * 3.6:.0f} km/h", None, f"到手上時（{r['v_in_src']}）"))
    if r.get("ready_lead") is not None:
        ms = r["ready_lead"] * 1000
        txt = f"早 {ms:.0f} ms" if ms >= 0 else f"晚 {-ms:.0f} ms"
        rows.append(("判斷時機", txt, _band(ms, READY_MS), "對方觸球前多久降好重心"))
    if r.get("absorb") is not None:
        rows.append(("卸力", f"剩 {r['absorb'] * 100:.0f}%", _band(r["absorb"], ABSORB),
                     f"來球 {r['v_in'] * 3.6:.0f} → 接起 {r['v_out'] * 3.6:.0f} km/h"))
    if r.get("apex"):
        rows.append(("一傳高度", f"{r['apex']['z']:.1f} m", _band(r["apex"]["z"], PASS_H),
                     f"最高點，接球後 {r['apex']['t']:.2f} 秒"))
    if r.get("dest_err") is not None:
        rows.append(("到位", f"離網 {r['dest_from_net']:.1f} m", _band(r["dest_err"], ON_TARGET),
                     f"目標離網 {r['target_from_net']:g} m（{r['dest_src']}）"))
    return rows


def advice(cfg, r, rows):
    lv = {x[0]: x[2] for x in rows}
    rc = cfg["receive"]
    pros, cons, tips = [], [], []
    if lv.get("判斷時機") is not None:
        ms = r["ready_lead"] * 1000
        if lv["判斷時機"] >= 4:
            pros.append(f"判斷早：對方觸球前 {ms:.0f} ms 就降好重心")
        elif lv["判斷時機"] <= 3:
            cons.append(f"降重心偏晚：對方觸球前只早 {max(ms, 0):.0f} ms → 對方舉球一出手就壓低重心、站上球路")
    if lv.get("卸力") is not None:
        if lv["卸力"] >= 4:
            pros.append(f"卸力好：{r['v_in'] * 3.6:.0f} km/h 的來球接成 {r['v_out'] * 3.6:.0f} km/h")
        elif lv["卸力"] <= 2:
            cons.append("球彈太快：手臂往前推 → 接觸時手臂放鬆、往後收一點，平台只負責角度")
    if lv.get("一傳高度") is not None:
        z = r["apex"]["z"]
        if lv["一傳高度"] >= 4:
            pros.append(f"一傳夠高：最高約 {z:.1f} m，舉球員有時間到位")
        elif lv["一傳高度"] <= 2:
            cons.append(f"一傳太低：最高只有 {z:.1f} m → 平台角度朝上、用腳往上送")
    if lv.get("到位") is not None:
        d, t = r["dest_from_net"], r["target_from_net"]
        if lv["到位"] >= 4:
            pros.append(f"到位：送到離網約 {d:.1f} m，接近目標 {t:g} m")
        else:
            why = "太近網，容易被對方直接處理" if d < t else "離網太遠，舉球員要離網接"
            cons.append(f"一傳離網 {d:.1f} m（目標 {t:g} m）：{why} → 平台面向舉球位置、肩膀轉向目標")

    if (cfg.get("camera") or {}).get("view") != "side":
        tips.append("從接球者正面或斜前方拍：看得到手臂平台角度、手肘是否伸直、用哪裡接到")
    if r["fps"] < 50:
        tips.append(f"開 120fps 慢動作（目前 {r['fps']:.0f}fps），接球瞬間會更準")
    co = rc.get("coaching") or {}
    return pros + (co.get("pros") or []), cons + (co.get("cons") or []), tips + (co.get("filming") or [])


def _sub(cfg, r):
    p = cfg["receive"].get("player") or {}
    s = p.get("name") or "接球分析"
    if p.get("height_m"):
        s += f"　身高 {p['height_m'] * 100:.0f} cm"
    if r.get("v_in"):
        s += f"　來球 {r['v_in'] * 3.6:.0f} km/h"
    if r.get("start"):
        s += f"　接球點離網 {r['cam'].from_net(r['start'][0]):.1f} m"
    return s


def card(cfg, r, rows, dest):
    return draw_card("接球能力分析表", _sub(cfg, r), rows, advice(cfg, r, rows),
                     "評等為業餘參考值；數字來源與誤差見 receive_report.md", dest)


def markdown(cfg, r):
    rc = cfg["receive"]
    p = rc.get("player") or {}
    fps = r["fps"]
    L = [f"# 接球分析：{p.get('name') or ''}", "", f"影片：`{cfg['video']}`　fps：{fps:.2f}", ""]
    if p.get("description"):
        L += [f"分析對象：{p['description']}", ""]
    L += ["## 來球與反應", "", "| 項目 | 數值 | 來源 |", "|---|---|---|"]
    if r.get("attack_contact_frame") is not None:
        L.append(f"| 對方觸球 | 第 {r['attack_contact_frame']:.1f} 幀（{r['attack_contact_frame'] / fps:.2f} 秒） | 扣球分析 |")
    if rc.get("ready_frame") is not None:
        L.append(f"| 降好重心 | 第 {rc['ready_frame']} 幀 | 量測 |")
    if r.get("contact_frame") is not None:
        L.append(f"| 接到球 | 第 {r['contact_frame']:.1f} 幀（{r['contact_frame'] / fps:.2f} 秒） | 提供／量測 |")
    if r.get("reaction") is not None:
        L.append(f"| 反應時間 | {r['reaction']:.2f} 秒 | 推算 |")
    if r.get("v_in"):
        L.append(f"| 來球速度 | {r['v_in'] * 3.6:.0f} km/h | {r['v_in_src']} |")
    D, X, Z, src = r["start"]
    L += [f"| 接球點 | 離網 {r['cam'].from_net(D):.1f} m、橫向 {X:+.1f} m、高 {Z:.1f} m | {src} |", ""]
    if r.get("fit"):
        st = r["state"]
        L += ["## 一傳", "", "| 項目 | 數值 | 來源 |", "|---|---|---|",
              f"| 接起後球速 | **{r['v_out'] * 3.6:.0f} km/h**（仰角 {r['out_angle']:.0f}°） | 3D 擬合畫面軌跡（誤差 {r['fit']['rms_px']:.1f} px） |"]
        if r.get("fit_free"):
            ff = r["fit_free"]
            fa = geometry.apex(ff["state"], r["k"])
            L.append(f"| 對照：只用畫面軌跡（不約束舉球員） | {ff['v0'] * 3.6:.0f} km/h、最高 {fa['z']:.1f} m（誤差 {ff['rms_px']:.1f} px） | 敏感度 |")
        if r.get("absorb") is not None:
            L.append(f"| 卸力 | 剩來球速度的 {r['absorb'] * 100:.0f}% | 推算 |")
        ap = r["apex"]
        L.append(f"| 最高點 | **{ap['z']:.1f} m**，接球後 {ap['t']:.2f} 秒（第 {r['apex_frame']:.1f} 幀），離網 {r['apex_from_net']:.1f} m | 推算 |")
        if r.get("ball_at_set"):
            d, x, z = r["ball_at_set"]
            L.append(f"| 第 {rc['setter']['frame']} 幀（舉球）球的位置 | 離網 {d:.1f} m、橫向 {x:+.1f} m、高 {z:.1f} m | 軌跡推算，請對照畫面 |")
        if r.get("setter_pos"):
            sD, sX, sZ, ssrc = r["setter_pos"]
            L.append(f"| 舉球員位置 | 離網 {r['cam'].from_net(sD):.1f} m、橫向 {sX:+.1f} m | {ssrc} |")
        if r.get("dest_from_net") is not None:
            L.append(f"| 一傳落點 | 離網 {r['dest_from_net']:.1f} m（目標 {r['target_from_net']:g} m） | {r['dest_src']} |")
        if r.get("ball_at_set") and r.get("setter_pos"):
            gap = abs(r["ball_at_set"][0] - r["cam"].from_net(r["setter_pos"][0]))
            if gap > 0.7:
                L += ["", f"> 軌跡推算和舉球員位置差 {gap:.1f} m（單鏡頭深度不準），落點以舉球員位置為準，給範圍看。"]
        L.append("")
    rows = evaluate(cfg, r)
    L += ["## 接球能力分析表", "", "（業餘參考值，不是官方標準）", "",
          "| 項目 | 數值 | 等級 | 說明 |", "|---|---|---|---|"]
    for name, val, lv, note in rows:
        stars = "—" if lv is None else "★" * lv + "☆" * (5 - lv) + f" {LEVELS[lv]}"
        L.append(f"| {name} | {val} | {stars} | {note} |")
    pros, cons, tips = advice(cfg, r, rows)
    for title, items in (("優點", pros), ("缺點與建議", cons), ("拍攝建議", tips)):
        if items:
            L += ["", f"### {title}", ""] + [f"- {x}" for x in items]
    cm = (cfg.get("camera") or {}).get("model") or {}
    L += ["", "## 假設清單", "",
          f"- 相機：焦距 {cm.get('focal_px')} px、地平線 y={cm.get('horizon_y')}、鏡頭高 {cfg['camera'].get('height_m')} m、到網 {cfg['camera'].get('dist_to_net_m')} m",
          f"- 鏡頭平移：以第 {r['cam'].ref} 幀為基準，用背景相位相關估計",
          f"- 一傳目標：離網 {r['target_from_net']:g} m",
          f"- 空氣阻力係數：{r['k']}"]
    return "\n".join(L) + "\n", rows


def export(cfg, r, rows, outputs, dest):
    import datetime
    import yaml
    pros, cons, tips = advice(cfg, r, rows)
    st = r.get("state")

    def rd(x, n=3):
        return None if x is None else round(float(x), n)
    res = {
        "contact_frame": rd(r.get("contact_frame"), 2), "attack_contact_frame": rd(r.get("attack_contact_frame"), 2),
        "reaction_s": rd(r.get("reaction")), "ready_lead_s": rd(r.get("ready_lead")),
        "v_in_kmh": rd(r["v_in"] * 3.6, 1) if r.get("v_in") else None,
        "v_out_kmh": rd(r["v_out"] * 3.6, 1) if r.get("v_out") else None,
        "absorb": rd(r.get("absorb")), "out_angle_deg": rd(r.get("out_angle"), 1),
        "fit_state": [rd(x) for x in st] if st else None, "fit_rms_px": rd((r.get("fit") or {}).get("rms_px"), 2),
        "apex_m": rd(r["apex"]["z"]) if r.get("apex") else None, "apex_frame": rd(r.get("apex_frame"), 1),
        "dest_from_net_m": rd(r.get("dest_from_net")), "dest_src": r.get("dest_src"),
        "ability": [{"item": n, "value": v, "level": lv, "note": note} for n, v, lv, note in rows],
        "advice": {"優點": pros, "缺點與建議": cons, "拍攝建議": tips},
    }
    doc = {"exported_at": datetime.datetime.now().isoformat(timespec="seconds"), "case": cfg["_dir"].name,
           "video": cfg["video"], "video_sha1": cfg.get("video_sha1"), "outputs": [p.name for p in outputs],
           "inputs": {"receive": cfg["receive"], "camera": cfg.get("camera")}, "results": res}
    dest.write_text("# SpikeLab 接球分析匯出參數（存檔紀錄；重跑用 case.yaml）\n" +
                    yaml.safe_dump(doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return dest
