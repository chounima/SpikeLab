"""用顏色自動追蹤排球（黃色部分）。

經驗：球在動態模糊下顏色很淡（飽和度只有 35–65），門檻要放寬；
為了避免抓到膚色、地上的備用球，只接受「離上一個位置不遠」的色塊（gate）。
追丟時不要硬猜，回報 None，交給人工用 grid 圖補點。
"""
import cv2
import numpy as np

HSV_LO = (14, 38, 95)
HSV_HI = (28, 200, 255)


def track(video, frames, start_xy, roi=None, gate=60, area=(8, 400), lo=HSV_LO, hi=HSV_HI):
    x0, y0, x1, y1 = roi or (0, 0, video.w, video.h)
    prev = tuple(start_xy)
    result, cands = {}, {}
    for f in frames:
        im = video.frame(f)[y0:y1, x0:x1]
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        m = cv2.inRange(hsv, lo, hi)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        n, _, st, cen = cv2.connectedComponentsWithStats(m)
        bl = [(int(cen[k][0]) + x0, int(cen[k][1]) + y0, int(st[k][4]))
              for k in range(1, n) if area[0] <= st[k][4] <= area[1]]
        bl.sort(key=lambda b: (b[0] - prev[0]) ** 2 + (b[1] - prev[1]) ** 2)
        cands[f] = bl[:4]
        if bl and np.hypot(bl[0][0] - prev[0], bl[0][1] - prev[1]) < gate:
            result[f] = bl[0][:2]
            prev = bl[0][:2]
        else:
            result[f] = None
    return result, cands


def lateral_px_speed(hit_px, track_px, contact_frame):
    """觸球點到最後一個可靠點的平均水平像素速度（px/幀）。"""
    if not hit_px or not track_px:
        return None
    last = max(track_px)
    dx = abs(track_px[last][0] - hit_px[0])
    return dx / (last - contact_frame)
