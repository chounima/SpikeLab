"""把分析結果整理成一份 Markdown 報告（中文），以及匯出參數檔。"""
import datetime
import subprocess

import yaml

from . import physics, track
from .io import ROOT, np_pts


def _r(x, n=3):
    return None if x is None else round(float(x), n)


def export_params(cfg, res, ability_rows, outputs, dest):
    """匯出這次產生影片用的全部參數與結果（存檔紀錄；可重用的設定是 case.yaml）。"""
    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True).stdout.strip() or None
    except OSError:
        commit = None
    jr, br = res["jump"] or {}, res["ball"] or {}
    results = {
        "fps": _r(res["fps"]),
        "contact_frame": _r(res["contact_frame"], 2),
        "jump": {k: _r(jr.get(k)) for k in ("air_time", "jump_h", "apex_frame", "contact_after_apex",
                                            "reach", "contact_h", "above_net")} if jr else None,
        "ball": ({"mode": br.get("mode"),
                  **{k: _r(br.get(k)) for k in ("y_hit", "fwd", "lat", "drop", "d", "t_out", "t_net",
                                                "net_frame", "vz0", "z_out")},
                  "v0_kmh": _r(br["v0"] * 3.6, 1) if br.get("v0") else None,
                  "v_avg_kmh": _r(br["v_avg"] * 3.6, 1) if br.get("v_avg") else None,
                  "v_end_kmh": _r(br["v_end"] * 3.6, 1) if br.get("v_end") else None,
                  "landing_past_net": _r(br["landing"]["past_net"]) if br.get("landing") else None}
                 if br else None),
        "v0_range_kmh": ([_r(min(r[2] for r in res["scenarios"]), 1), _r(max(r[2] for r in res["scenarios"]), 1)]
                         if res["scenarios"] else None),
        "ability": [{"item": n, "value": v, "level": lv, "note": note} for n, v, lv, note in ability_rows],
    }
    from . import ability
    pros, cons, tips = ability.advice(cfg, res, ability_rows)
    results["advice"] = {"優點": pros, "缺點與建議": cons, "拍攝建議": tips}
    inputs = {k: v for k, v in cfg.items() if not k.startswith("_")}
    doc = {
        "exported_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "tool_commit": commit,
        "case": cfg["_dir"].name,
        "video": cfg["video"],
        "video_sha1": cfg.get("video_sha1"),
        "outputs": [p.name for p in outputs],
        "inputs": inputs,
        "results": results,
    }
    header = ("# SpikeLab 匯出參數（存檔紀錄）\n"
              "# 同一支影片要重跑時，用的是 cases/<案例>/case.yaml，不是這個檔\n"
              "# inputs = 產生影片當下的 case.yaml 內容；results = 計算結果\n")
    dest.write_text(header + yaml.safe_dump(doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return dest


def analyze(cfg, video):
    fps = physics.fps_of(cfg, video.fps)
    jr = physics.jump(cfg, fps)
    b = cfg["ball"]
    cf = physics.contact_frame(cfg, fps)
    lat_ppf = track.lateral_px_speed(b.get("hit_px"), np_pts(b.get("track_px")), cf) if cf else None
    br = physics.ball(cfg, fps, jr, lat_ppf) if jr else None
    sc = physics.scenarios(cfg, fps, jr, lat_ppf) if br and br.get("mode") == "outcome" else []
    return {"fps": fps, "jump": jr, "ball": br, "lat_ppf": lat_ppf, "scenarios": sc, "contact_frame": cf}


def missing_inputs(cfg):
    """還沒提供、會影響結果的參數（拿來問使用者）。"""
    q = []
    p, a, b = cfg["player"], cfg["attack"], cfg["ball"]
    if not p.get("height_m") and not p.get("standing_reach_m"):
        q.append("身高（或站立摸高）")
    if a.get("takeoff_frame") is None or a.get("landing_frame") is None:
        q.append("起跳／落地幀（我用 sheet 找）")
    if a.get("contact_frame") is None and a.get("contact_time_s") is None:
        q.append("觸球時間（使用者提供秒數最好）")
    if a.get("takeoff_dist_from_net_m") is None:
        q.append("起跳點離網多遠（前排／後排、三米線前後）")
    if not (cfg.get("scale") or {}).get("cm_per_px"):
        q.append("比例尺（用網面、標誌桿或場地線校正）")
    oc = b.get("outcome") or {}
    if oc.get("time_s") is None:
        q.append("球的結果：什麼時間、在哪裡落地或打到人（球速主要靠這個）")
    return q


def markdown(cfg, res):
    jr, br, fps = res["jump"], res["ball"], res["fps"]
    L = [f"# {cfg['name']}", "", f"影片：`{cfg['video']}`　fps：{fps:.2f}", ""]
    if cfg["player"].get("description"):
        L += [f"分析對象：{cfg['player']['description']}", ""]

    miss = missing_inputs(cfg)
    if miss:
        L += ["## 還缺的資訊", ""] + [f"- {m}" for m in miss] + [""]

    if jr:
        L += ["## 跳躍與擊球", "",
              "| 項目 | 數值 | 來源 |", "|---|---|---|",
              f"| 滯空時間 | {jr['air_time']:.2f} 秒（第 {cfg['attack']['takeoff_frame']}→{cfg['attack']['landing_frame']} 幀） | 量測 |",
              f"| 跳躍高度（重心上升） | **{jr['jump_h'] * 100:.0f} cm**（{jr['jump_h_range'][0] * 100:.0f}–{jr['jump_h_range'][1] * 100:.0f}） | 量測換算 |",
              f"| 最高點 | 第 {jr['apex_frame']:.1f} 幀（起跳與落地的正中間） | 推算 |"]
        if "contact_after_apex" in jr:
            ms = jr["contact_after_apex"] * 1000
            when = "之後" if ms >= 0 else "之前"
            L.append(f"| 觸球時機 | 最高點{when} {abs(ms):.0f} 毫秒，損失高度 {jr['height_loss'] * 100:.1f} cm | 推算 |")
        if jr.get("reach"):
            L.append(f"| 站立摸高 | {jr['reach']:.2f} m | {jr['reach_src']} |")
        if jr.get("contact_h"):
            L += [f"| **擊球高度** | **{jr['contact_h']:.2f} m** | 推算 |",
                  f"| 高出網 | {jr['above_net']:.2f} m（網高 {cfg['court']['net_height_m']} m） | 推算 |"]
        L.append("")

    if br:
        L += ["## 球", ""]
        if br["mode"] == "image_only":
            L += [f"> ⚠ {br['warning']}", ""]
            if br.get("v_image"):
                L.append(f"畫面平面上的速度：約 {br['v_image'] * 3.6:.0f} km/h（只是下限）")
        else:
            y_hit = br["y_hit"]
            L += ["| 項目 | 數值 | 來源 |", "|---|---|---|",
                  f"| 觸球點離網 | {y_hit:.1f} m | 起跳點{physics.default_takeoff_dist(cfg)[1]} |"]
            if br["mode"] == "outcome":
                oc = cfg["ball"]["outcome"]
                L += [f"| 飛行時間 | {br['t_out']:.2f} 秒（觸球 → {oc['time_s']} 秒） | 提供 |",
                      f"| 往前 / 橫向 / 往下 | {br['fwd']:.1f} / {br['lat']:.1f} / {br['drop']:.1f} m | 橫向：{br['lat_src']} |",
                      f"| **飛行距離** | **{br['d']:.1f} m** | 推算 |",
                      f"| **剛擊出時球速** | **{br['v0'] * 3.6:.0f} km/h** | 推算（含空氣阻力） |",
                      f"| 平均球速 | {br['v_avg'] * 3.6:.0f} km/h | 距離 ÷ 時間 |",
                      f"| 到達時球速 | {br['v_end'] * 3.6:.0f} km/h | 推算 |",
                      f"| 到達時高度 | {br['z_out']:.1f} m | 推算 |"]
            else:
                L.append(f"| **剛擊出時球速** | **{br['v0'] * 3.6:.0f} km/h** | 用過網幀推算 |")
            L += [f"| 過網 | 約第 {br['net_frame']:.1f} 幀（觸球後 {br['t_net']:.2f} 秒） | 推算，請對照畫面 |"]
            if br.get("vis_pos"):
                s, v, y, z, _ = br["vis_pos"]
                where = f"過網 {-y:.1f} m" if y < 0 else f"離網 {y:.1f} m（還沒過網）"
                L.append(f"| 第 {cfg['ball']['visible_until_frame']} 幀位置 | {where}，高 {z:.1f} m | 推算，請對照畫面 |")
            if br.get("landing"):
                ld = br["landing"]
                inout = "界內" if ld["past_net"] <= 9 else "**出界**"
                L.append(f"| 沒人碰時落點 | 過網 {ld['past_net']:.1f} m（{inout}） | 推算 |")
            if jr and jr.get("contact_h"):
                ang = physics.max_down_angle(jr["contact_h"], y_hit, cfg["court"]["net_height_m"])
                L.append(f"| 能越網的最大下壓角 | {ang:.0f}° | 推算 |")
            L.append("")
            if res["scenarios"]:
                L += ["### 敏感度（其他條件不變）", "",
                      "| 狀況 | 飛行距離 | 剛擊出 | 平均 | 到達時 |", "|---|---|---|---|---|"]
                for lab, d, v0, va, ve in res["scenarios"]:
                    L.append(f"| {lab} | {d:.1f} m | {v0:.0f} km/h | {va:.0f} km/h | {ve:.0f} km/h |")
                lo = min(r[2] for r in res["scenarios"])
                hi = max(r[2] for r in res["scenarios"])
                L += ["", f"剛擊出球速合理範圍：**{lo:.0f}–{hi:.0f} km/h**", ""]

    from . import ability
    L.append(ability.markdown(cfg, ability.evaluate(cfg, res), res))

    L += ["## 假設清單", ""]
    for sec, key, lab in (("attack", "takeoff_dist_from_net_m", "起跳點離網"),
                          ("camera", "dist_to_net_m", "鏡頭到網距離"),
                          ("camera", "height_m", "鏡頭高度"),
                          ("ball", "net_cross_height_m", "球過網高度"),
                          ("ball", "drag_k", "空氣阻力係數")):
        v = (cfg.get(sec) or {}).get(key)
        L.append(f"- {lab}：{v if v is not None else '未設定（用預設）'}")
    sc = cfg.get("scale") or {}
    if sc.get("cm_per_px"):
        L.append(f"- 比例尺：{sc['cm_per_px']} cm/px（{sc.get('source') or '來源未記錄'}）")
    return "\n".join(L) + "\n"
