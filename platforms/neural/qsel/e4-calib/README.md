# E4B11 的校準輸入

`qsel_e4_calib.py` 的輸入：`calib-inputs.npz`（4.7 MB）。有了它，`qsel_e4_calib.py` → `qsel_e4_quant.py` 就能在這個 repo 裡重跑出 E4 權重包。

## 內容與格式
- `calib-inputs.npz`（`numpy.savez_compressed`）：2,189 次 model.onnx 的輸入，鍵 `<序>|<輸入名>`，序從 0 起。每一序有 9 個張量（＝選字模型的輸入）：

  | 輸入名 | dtype | 維度 |
  |---|---|---|
  | `ids`、`bases`、`tones`、`types`、`positions` | int64 | 2 |
  | `mask` | bool | 4 |
  | `proj_pos`（需要輸出的位置） | int64 | 1 |
  | `target_node`、`target_ids` | int64 | 2 |

  只有詞表的 id、聲母／聲調代號與遮罩，沒有可讀的文字。
- `items-calib.txt`：這批請求所用的 220 個句子（注音讀音，一行一句）。

## 句子的來源與授權
- 全部由本 repo 的 `testdata/cases` 的公開讀音組成：`context_cases.tsv` 與 `first_choice_cases.tsv` 的 `reading` 欄、`passive_sequences.json` 每一步的 `reading`（共 22 條讀音）。**不用 `field_cases.tsv`**（使用者回報的案例）。
- 句子＝1～3 條讀音接起來（≤ 24 音節），固定種子；`qsel_e4_sentences.py --cases testdata/cases --out items-calib.txt` 可重產 `items-calib.txt`（逐位元相同，LF 換行）。
- 沒有任何句子取自維基或其他第三方文字；授權＝本 repo 自己的授權。

## 請求怎麼來的（與缺口）
這 220 句各在引擎裡逐鍵打出來（每句提交後前文累積到 64 字），把引擎送給選字模型的請求錄下來（共 2,190 筆，其中 1 筆被執行環境拒絕），前文由引擎自己的 session 產生，不是人打的。再由請求準備成上表的模型輸入。
**缺口**：錄請求用的是本 repo 之外的錄製與準備程式與較早的引擎版本，不是 0.9.1 的 C 引擎；這個 repo 目前沒有「句子 → 模型輸入」的公開腳本。要完全由公開資料重產，需要用 0.9.1 引擎（`core/native`）逐鍵送句子，並在 `qsel_score_packed` 前把封包記下來（封包就是上表的張量）。校準只需要有代表性的啟動值，重產的檔與這個檔不會逐位元相同，`qsel_e4_quant.py` 的結果也會跟著有小差異。
