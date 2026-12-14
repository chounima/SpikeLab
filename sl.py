"""SpikeLab 指令工具。

用法（在任何資料夾都可以）：
  D:/Python/SpikeLab/.venv/Scripts/python.exe D:/Python/SpikeLab/sl.py <指令> <案例> [選項]

指令：
  new     <案例> --video PATH          建立新案例（複製範本）
  info    <案例>                        影片資訊（fps、幀數、解析度、長度）
  sheet   <案例> --frames 40:90:2 [--crop x0,y0,x1,y1] [--scale 1.5] [--cols 6] [--grid 20] [--name xxx]
                                        多幀拼圖（找起跳/落地/觸球/球的位置）
  grid    <案例> --frame 64 [--crop ...] [--scale 2] [--step 20]
                                        單幀座標格線（讀精確像素）
  scale   --p1 x,y --p2 x,y --length 1.0
                                        兩點實際長度 → cm/px（校正比例尺）
  track   <案例> --frames 59:76 --start x,y [--roi x0,y0,x1,y1] [--gate 60]
                                        自動追球，印出可貼進 case.yaml 的座標
  analyze <案例>                        計算並輸出 out/report.md
  video   <案例>                        輸出 out/analysis.mp4 ＋ out/poster.jpg
  all     <案例>                        analyze ＋ video
"""
import argparse
import sys

from spikelab import inspect, report, track
from spikelab.io import imwrite, load_case, new_case, open_video, out_path, np_pts


def rng(s):
    p = [int(x) for x in s.split(":")]
    return list(range(p[0], p[1] + 1, p[2] if len(p) > 2 else 1))


def tup(s):
    return tuple(int(float(x)) for x in s.split(",")) if s else None


def cmd_info(a):
    cfg = load_case(a.case)
    v = open_video(cfg)
    print(f"fps={v.fps:.3f} 幀數={v.n} 解析度={v.w}x{v.h} 長度={v.n / v.fps:.2f} 秒")


def cmd_sheet(a):
    cfg = load_case(a.case)
    v = open_video(cfg)
    img = inspect.sheet(v, rng(a.frames), tup(a.crop), a.scale, a.cols, a.grid)
    p = out_path(cfg, f"sheet_{a.name or a.frames.replace(':', '-')}.jpg")
    imwrite(p, img)
    print(p)


def cmd_grid(a):
    cfg = load_case(a.case)
    v = open_video(cfg)
    img = inspect.grid(v, a.frame, tup(a.crop), a.scale, a.step)
    p = out_path(cfg, f"grid_{a.frame}.jpg")
    imwrite(p, img)
    print(p)


def cmd_scale(a):
    px, cm = inspect.scale_from_points(tup(a.p1), tup(a.p2), a.length)
    print(f"{px:.1f} px = {a.length} m → {cm:.3f} cm/px")


def cmd_track(a):
    cfg = load_case(a.case)
    v = open_video(cfg)
    res, cands = track.track(v, rng(a.frames), tup(a.start), tup(a.roi), a.gate)
    print("# 自動追蹤結果（None = 追丟，請用 grid 人工補）")
    for f, p in res.items():
        print(f"    {f}: {list(p) if p else 'null'}    # 候選 {cands[f]}")


def cmd_analyze(a, quiet=False):
    cfg = load_case(a.case)
    v = open_video(cfg)
    res = report.analyze(cfg, v)
    md = report.markdown(cfg, res)
    p = out_path(cfg, "report.md")
    p.write_text(md, encoding="utf-8")
    if not quiet:
        print(md)
    print(p)
    return cfg, v, res


def cmd_video(a):
    from spikelab.render import Renderer
    cfg, v, res = cmd_analyze(a, quiet=True)
    r = Renderer(cfg, v, res)
    dest, codec, fr = r.video(out_path(cfg, "analysis.mp4"))
    print(f"{dest}（{codec}，第 {fr[0]}–{fr[1]} 幀）")
    pp, keys = r.poster(out_path(cfg, "poster.jpg"))
    print(f"{pp}（重點幀 {keys}）")


def cmd_all(a):
    cmd_analyze(a)
    cmd_video(a)


def cmd_new(a):
    print(new_case(a.case, a.video))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("new"); s.add_argument("case"); s.add_argument("--video", required=True); s.set_defaults(fn=cmd_new)
    for name, fn in (("info", cmd_info), ("analyze", cmd_analyze), ("video", cmd_video), ("all", cmd_all)):
        s = sub.add_parser(name); s.add_argument("case"); s.set_defaults(fn=fn)
    s = sub.add_parser("sheet"); s.add_argument("case"); s.add_argument("--frames", required=True)
    s.add_argument("--crop"); s.add_argument("--scale", type=float, default=1.0); s.add_argument("--cols", type=int, default=4)
    s.add_argument("--grid", type=int, default=0); s.add_argument("--name"); s.set_defaults(fn=cmd_sheet)
    s = sub.add_parser("grid"); s.add_argument("case"); s.add_argument("--frame", type=int, required=True)
    s.add_argument("--crop"); s.add_argument("--scale", type=float, default=2.0); s.add_argument("--step", type=int, default=20)
    s.set_defaults(fn=cmd_grid)
    s = sub.add_parser("scale"); s.add_argument("--p1", required=True); s.add_argument("--p2", required=True)
    s.add_argument("--length", type=float, required=True); s.set_defaults(fn=cmd_scale)
    s = sub.add_parser("track"); s.add_argument("case"); s.add_argument("--frames", required=True)
    s.add_argument("--start", required=True); s.add_argument("--roi"); s.add_argument("--gate", type=float, default=60)
    s.set_defaults(fn=cmd_track)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
