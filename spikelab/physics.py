"""物理計算：跳躍、擊球高度、球速（含空氣阻力的自洽解）、落點。

座標慣例：
  y = 離網距離（我方為正，對方為負），z = 高度，lateral = 沿網方向的偏移
時間 tau = 觸球後經過的秒數
"""
import math

G = 9.8


# ---------------- 基本 ----------------
def fps_of(cfg, video_fps):
    return cfg.get("fps") or video_fps


def contact_frame(cfg, fps):
    a = cfg["attack"]
    if a.get("contact_time_s") is not None:
        return a["contact_time_s"] * fps
    return a.get("contact_frame")


# ---------------- 跳躍 ----------------
def jump(cfg, fps):
    a, p = cfg["attack"], cfg["player"]
    tf, lf = a.get("takeoff_frame"), a.get("landing_frame")
    if tf is None or lf is None:
        return None
    T = (lf - tf) / fps
    h = G * T * T / 8
    apex = (tf + lf) / 2
    cf = contact_frame(cfg, fps)
    r = {"air_time": T, "jump_h": h, "apex_frame": apex,
         "jump_h_range": (G * ((lf - tf - 1) / fps) ** 2 / 8, G * ((lf - tf + 1) / fps) ** 2 / 8)}
    reach = p.get("standing_reach_m")
    reach_src = "提供"
    if reach is None and p.get("height_m"):
        reach = p["height_m"] * p.get("reach_ratio", 1.32)
        reach_src = "假設比例"
    r["reach"], r["reach_src"] = reach, reach_src
    if cf is not None:
        dt = (cf - apex) / fps
        r["contact_after_apex"] = dt
        r["height_loss"] = 0.5 * G * dt * dt
        if reach:
            r["contact_h"] = reach + h - r["height_loss"]
            r["above_net"] = r["contact_h"] - cfg["court"]["net_height_m"]
    return r


def default_takeoff_dist(cfg):
    a = cfg["attack"]
    if a.get("takeoff_dist_from_net_m") is not None:
        return a["takeoff_dist_from_net_m"], "設定"
    return (3.3, "假設") if a.get("type") == "back_row" else (1.0, "假設")


def body_path(cfg, fps, jr):
    """身體重心水平位置：起跳點→落地點線性移動。回傳 (起跳離網, 落地離網, 觸球時離網)。"""
    a = cfg["attack"]
    y0, _ = default_takeoff_dist(cfg)
    y1 = a.get("landing_dist_from_net_m")
    if y1 is None:
        y1 = y0 - (1.9 if a.get("type") == "back_row" else 0.5)
    cf = contact_frame(cfg, fps)
    frac = (cf - a["takeoff_frame"]) / (a["landing_frame"] - a["takeoff_frame"])
    return y0, y1, y0 + (y1 - y0) * frac


# ---------------- 球（含空氣阻力） ----------------
# 沿路徑的阻力模型：dv/dt = -k v²  →  s(t) = ln(1 + k v0 t) / k
def s_of_t(v0, k, t):
    return math.log(1 + k * v0 * t) / k


def v_of_t(v0, k, t):
    return v0 / (1 + k * v0 * t)


def t_of_s(v0, k, s):
    return (math.exp(k * s) - 1) / (k * v0)


def v0_from(d, t, k):
    return (math.exp(k * d) - 1) / (k * t)


def ball(cfg, fps, jr, lateral_px_per_frame=None):
    """自洽求解球速。需要 outcome（時間 + 位置）或 net_cross_frame 其中之一。"""
    b, a = cfg["ball"], cfg["attack"]
    k = b.get("drag_k", 0.03)
    net_h = cfg["court"]["net_height_m"]
    cf = contact_frame(cfg, fps)
    if cf is None or jr is None or jr.get("contact_h") is None:
        return None
    z0 = jr["contact_h"]
    _, _, y_hit = body_path(cfg, fps, jr)
    y_hit = max(y_hit - 0.1, 0.3)   # 手在身體前方一點
    h_net = b.get("net_cross_height_m") or (net_h + 0.2)
    oc = b.get("outcome") or {}
    scale = (cfg.get("scale") or {}).get("cm_per_px")

    # 橫向速度（影片量到的那個分量）
    lat_v = None
    if lateral_px_per_frame and scale:
        lat_v = lateral_px_per_frame * scale / 100 * fps
    lat_fixed = b.get("lateral_offset_m")

    r = {"k": k, "z0": z0, "y_hit": y_hit, "h_net": h_net, "lat_v": lat_v}

    if oc.get("time_s") is not None and oc.get("dist_past_net_m") is not None:
        t_out = oc["time_s"] - cf / fps
        fwd = y_hit + oc["dist_past_net_m"]
        lat = lat_fixed if lat_fixed is not None else fwd * 0.4
        drop = 1.5
        for _ in range(50):
            d = math.sqrt(fwd ** 2 + lat ** 2 + drop ** 2) * 1.005   # 弧線比直線長約 0.5%
            v0 = v0_from(d, t_out, k)
            t_net = t_of_s(v0, k, y_hit * d / fwd)
            vz0 = (h_net - z0 + 0.5 * G * t_net ** 2) / t_net
            z_out = z0 + vz0 * t_out - 0.5 * G * t_out ** 2
            drop = max(z0 - z_out, 0.0)
            if lat_fixed is None and lat_v is not None:
                fwd_v = math.sqrt(max(v0 ** 2 - lat_v ** 2 - vz0 ** 2, 1.0))
                lat = fwd * lat_v / fwd_v
        r.update(mode="outcome", t_out=t_out, fwd=fwd, lat=lat, drop=drop, d=d, v0=v0,
                 v_avg=d / t_out, v_end=v_of_t(v0, k, t_out), t_net=t_net, vz0=vz0, z_out=z_out,
                 lat_src="固定設定" if lat_fixed is not None else ("橫向速度自洽" if lat_v else "假設 0.4×往前"))
    elif b.get("net_cross_frame") is not None:
        t_net = (b["net_cross_frame"] - cf) / fps
        fwd_v = y_hit / t_net
        lat_v2 = lat_v or 0.0
        vz0 = (h_net - z0 + 0.5 * G * t_net ** 2) / t_net
        v0 = math.sqrt(fwd_v ** 2 + lat_v2 ** 2 + vz0 ** 2)
        r.update(mode="net_cross", t_net=t_net, v0=v0, vz0=vz0, fwd=y_hit, lat=lat_v2 * t_net, d=None)
    else:
        r["mode"] = "image_only"
        r["warning"] = "沒有 outcome 也沒有過網幀：只能給畫面平面上的速度（下限），不能當球速"
        if lat_v:
            r["v0"] = None
            r["v_image"] = lat_v
        return r

    # 路徑上任一時刻的位置（給畫圖和輸出影片用）
    d_ref = r.get("d") or math.sqrt(r["fwd"] ** 2 + r["lat"] ** 2)
    r["fwd_frac"] = r["fwd"] / d_ref
    r["lat_frac"] = r["lat"] / d_ref
    r["net_frame"] = cf + r["t_net"] * fps
    vis = b.get("visible_until_frame")
    if vis:
        r["vis_pos"] = pos(r, (vis - cf) / fps)
    r["landing"] = landing(r)
    return r


def pos(r, tau):
    """觸球後 tau 秒的 (已飛行距離, 速度, 離網 y, 高度 z, 橫向)。"""
    s = s_of_t(r["v0"], r["k"], tau)
    v = v_of_t(r["v0"], r["k"], tau)
    y = r["y_hit"] - s * r["fwd_frac"]
    z = r["z0"] + r["vz0"] * tau - 0.5 * G * tau * tau
    return s, v, y, z, s * r["lat_frac"]


def landing(r):
    """如果沒有人碰到，球落地時過網多遠。"""
    tau = 0.0
    while tau < 3:
        tau += 0.002
        s, v, y, z, lat = pos(r, tau)
        if z <= 0.11:   # 球心離地一個半徑
            return {"tau": tau, "past_net": -y, "lateral": lat, "v": v}
    return None


def max_down_angle(z0, y_hit, net_h):
    """從擊球點能越網的最大下壓角（度）。"""
    return math.degrees(math.atan((z0 - net_h) / y_hit)) if y_hit > 0 else 90.0


def scenarios(cfg, fps, jr, lat_ppf):
    """敏感度：接球者位置 ±1m、觸球點 ±0.3m、時間 ±0.05s。"""
    import copy
    rows = []
    oc = cfg["ball"].get("outcome") or {}
    if oc.get("time_s") is None:
        return rows
    base_d = oc["dist_past_net_m"]
    base_t = oc["time_s"]
    for label, dd, dt, dy in (("基準", 0, 0, 0), ("落點／接球者近 1m", -1, 0, 0), ("落點／接球者遠 1m", 1, 0, 0),
                              ("觸球點離網 +0.3m", 0, 0, 0.3), ("時間 −0.05 秒", 0, -0.05, 0),
                              ("時間 +0.05 秒", 0, 0.05, 0)):
        c = copy.deepcopy(cfg)
        c["ball"]["outcome"]["dist_past_net_m"] = base_d + dd
        c["ball"]["outcome"]["time_s"] = base_t + dt
        if dy:
            y0, _ = default_takeoff_dist(c)
            c["attack"]["takeoff_dist_from_net_m"] = y0 + dy
            if c["attack"].get("landing_dist_from_net_m") is not None:
                c["attack"]["landing_dist_from_net_m"] += dy
        br = ball(c, fps, jr, lat_ppf)
        rows.append((label, br["d"], br["v0"] * 3.6, br["v_avg"] * 3.6, br["v_end"] * 3.6))
    return rows
