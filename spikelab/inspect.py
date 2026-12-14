"""給 Claude 看影片用的工具：接觸表（多幀拼圖）、座標格線圖、比例尺計算。

這些輸出是讓「人眼判斷」的步驟有可靠座標：起跳幀、落地幀、觸球幀、球的位置、比例尺。
"""
import cv2
import numpy as np


def _label(img, text, org=(5, 26), color=(0, 0, 255)):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)


def sheet(video, frames, crop=None, scale=1.0, cols=4, grid=0):
    """把多幀拼成一張圖，每格左上角標幀號。
    crop: (x0, y0, x1, y1) 原始像素；grid: >0 時畫格線（原始像素間距），並在 100 的倍數標座標。
    """
    x0, y0, x1, y1 = crop or (0, 0, video.w, video.h)
    tiles = []
    for f in frames:
        im = video.frame(f)[y0:y1, x0:x1]
        im = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        if grid:
            _draw_grid(im, x0, y0, scale, grid)
        _label(im, str(f))
        tiles.append(im)
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    return np.vstack(rows)


def _draw_grid(im, x0, y0, scale, step):
    h, w = im.shape[:2]
    gx = (-x0) % step
    while gx * scale < w:
        X = int(gx * scale)
        major = (x0 + gx) % 100 == 0
        cv2.line(im, (X, 0), (X, h), (0, 0, 255) if major else (0, 200, 0), 1)
        if major:
            cv2.putText(im, str(x0 + gx), (X + 2, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
        gx += step
    gy = (-y0) % step
    while gy * scale < h:
        Y = int(gy * scale)
        major = (y0 + gy) % 100 == 0
        cv2.line(im, (0, Y), (w, Y), (0, 0, 255) if major else (0, 200, 0), 1)
        if major:
            cv2.putText(im, str(y0 + gy), (2, Y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
        gy += step


def grid(video, frame, crop=None, scale=2.0, step=20):
    """單一幀加座標格線（紅線 = 100 的倍數並標原始座標），用來讀精確像素位置。"""
    return sheet(video, [frame], crop, scale, cols=1, grid=step)


def scale_from_points(p1, p2, length_m):
    """兩個像素點之間的實際長度 → 每像素幾公分。"""
    px = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
    return px, length_m * 100 / px


# 常用的校正參考物（實際尺寸）
REFERENCES = {
    "網面高度（網帶上緣到下緣）": 1.00,
    "排球直徑": 0.21,
    "男網高": 2.43,
    "女網高": 2.24,
    "標誌桿露出網上方": 0.80,
    "場地寬（邊線到邊線）": 9.00,
    "網到三米線": 3.00,
    "三米線到底線": 6.00,
    "場地線寬": 0.05,
}
