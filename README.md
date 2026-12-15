# SpikeLab 排球扣球／接球影片分析

把扣球影片丟給 Claude，它會算出跳躍高度、擊球高度、球速，並輸出一支標註過的慢動作分析影片。
同一支影片也可以改分析接球的人：反應、卸力、一傳高度、到位。

## 環境部署

需要 Python 3.10 以上（Windows；中文字型用系統內建的微軟正黑體）。

```
git clone https://github.com/chounima/SpikeLab.git
cd SpikeLab
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

注意：
- 原始影片不在 repo 裡（分析結果 `cases/*/out/` 有；過程用的 `sheet_*`、`grid_*` 工作圖沒有）。案例 `case.yaml` 的 `video` 欄位是原本那台機器上的路徑，要重跑時改成影片實際的位置。
- 指令一律用專案裡的 `.venv\Scripts\python sl.py ...` 執行。

## 怎麼用

在這個資料夾開 Claude Code，跟它說：

> 幫我分析 D:/xxx.mp4，我是穿 ○○ 的那位

Claude 會：
1. 建立一個案例（`cases/<日期_描述>/`）
2. 問你一些問題（身高、網高、前排或後排、觸球和球的結果時間點……）
3. 從影片量出起跳、落地、觸球、球的軌跡
4. 產生報告，請你對照畫面確認
5. 你補充或修正資訊 → 它改設定重算（可以來回很多次）
6. 輸出分析影片

## 分析結果放在哪

`cases/<案例>/out/`：
- `report.md`：數字報告（每個數字標了來源：量測／提供／假設／推算）
- `analysis.mp4`：慢動作分析影片（上：原始畫面＋球的軌跡；下：側視圖＋即時球速）
- `clip.mp4`：沒有加工的原速特寫片段（跟分析影片同一個裁切範圍、同一段時間）
- `poster.jpg`：重點畫面（觸球、最後看得到、結果）
- `ability.png`：球員能力分析表（跳躍、擊球高度、擊球時機、球速、落點深度，1–5 級）
- `params.yaml`：產生這次影片用的全部參數與結果

接球分析（跟 Claude 說「改分析接球的那位」）另外輸出：
- `receive_report.md`、`receive_analysis.mp4`（上：一傳軌跡；下：來球、接球者、一傳弧線、舉球員、一傳目標區）
- `receive_clip.mp4`：沒有加工的原速特寫片段
- `receive_poster.jpg`：重點畫面（接球、一傳最高點、舉球）
- `receive_ability.png`：接球能力分析表（判斷時機、卸力、一傳高度、到位，1–5 級）
- `receive_params.yaml`

同一支影片再拿來分析時（就算改了檔名），Claude 會認出來，直接沿用上次的設定，不會重問。

## 想讓結果更準

- **拍攝：**側拍最好（看得到往前的距離），盡量不隔防護網，可以的話開 60 或 120fps
- **提供：**身高、站立摸高、網高、起跳點位置
- **最重要：**球最後在第幾秒、哪裡落地或打到人。球速主要靠這個算

## 設定檔

每個案例的所有參數都在 `cases/<案例>/case.yaml`，欄位說明在 `cases/_template/case.yaml`。
一般不用自己改，跟 Claude 說就好。
