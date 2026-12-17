# 0c-wikicorpus：維基百科導言題集

由公開的中文維基百科條目導言與本 repo 的 `testdata/cases` 讀音，產生「逐鍵打字時，引擎送去重排的請求」題集（每行一個 JSON：前文、已輸入的讀音、候選與統計分數）。
題集內容是維基百科文字，授權 CC BY-SA 4.0，**不進這個 repo**；repo 只放條目清單與產生程式，由使用者自己抓取、自己產生。

## 條目清單
`pages.tsv`：280 篇條目，每行 `pageid`、`revid`、導言文字（zh-tw）的 SHA-256。
抓取日期 2026-12-17（UTC，台灣時間 12-18 01:38）。清單的 revid 是當天條目的最新版本。條目日後被編輯，`fetch` 會列出變動的條目並停止；加 `-allow-drift` 可繼續，但題集就不會與公布的雜湊相同。
文字來自 MediaWiki API（`prop=extracts`、`exintro`、`explaintext`、`variant=zh-tw`），標示：中文維基百科（zh.wikipedia.org），各條目作者見其「檢視歷史」；本程式不改寫文字。

## 做法
1. **fetch**：依清單抓導言（每批 20 篇、間隔 1 秒、失敗重試），一行一段。
2. **cases**：把文字在非漢字處切開，只留 ≥ 6 字的純漢字片段，去重、排序後以固定種子（20261213）洗牌，依 short:mid:long = 1:2:2 取 600 個案例（待選字段 2–4、5–10、11–32 音節）；80% 的案例前面有 2–20 字前文。讀音由字典自動標：詞庫最大機率斷詞，每個詞取 P(讀音｜詞) 最高的讀音，多音字依詞決定；前文或待選字段有詞庫標不出的字，整個片段略過，不補標、不手改。
3. **base**：基底題集。`base_items.py` 用 `testdata/cases` 的 22 條公開讀音（不含使用者回報的 `field_cases.tsv`）以固定種子組成 671 句；在同一個 session 依序打，每句提交後前文累積。
4. **record**：每個維基案例開一個乾淨 session，先打前文並提交（照外殼握手確認為前文），再逐音節打待選字段；每一鍵記下引擎實際送去重排的請求。
5. **dedupe**：維基案例只要有任何一筆請求（前文、讀音、候選文字都相同）出現在基底題集裡，整個案例剔除。

請求由 `0c-server` 的評測模式錄下，**不載入神經模型**：句子與前文由統計首選決定，所以輸出只由字典與引擎決定，同一份輸入重跑得到同樣的位元組。這與用神經模型逐句打字錄的請求不同（前文可能不同）。

## 指令（從乾淨的 clone）
需要：Go、C 編譯器（Linux／macOS 用 `make build`；Windows 用 `scripts/build_native_windows.cmd`）、Python 3（只有 `base_items.py`）、與本版相符的字典（`make assets MODELS=0` 或 release 的 `assets/data`）。

```
go build -o 0c-wikicorpus ./cmd/0c-wikicorpus
# 建置 0c-server（見根目錄 README）；下面用 $SERVER 與 $DATA=assets/data
./0c-wikicorpus fetch -pages cmd/0c-wikicorpus/pages.tsv -out text.txt
./0c-wikicorpus cases -data $DATA -text text.txt -out cases.jsonl
python3 -I cmd/0c-wikicorpus/base_items.py --cases testdata/cases --out items-test.txt
./0c-wikicorpus base   -server $SERVER -data $DATA -items items-test.txt -out base.jsonl
./0c-wikicorpus record -server $SERVER -data $DATA -cases cases.jsonl -out wiki-raw.jsonl
./0c-wikicorpus dedupe -base base.jsonl -in wiki-raw.jsonl -out wiki.jsonl
```
`fetch` 末行印出文字的 SHA-256；公布的雜湊見 PR 說明。

## 限制
- 維基文字會被編輯；清單只固定「當天的版本」，不保證日後抓得到同一份文字。
- 標音是詞庫自動標，不看語境，詞庫的讀音錯誤會進參考答案；題集量的是「讀音已知時選字」，不是讀音覆蓋率。
- 句子取自百科導言，語體偏書面，不代表日常打字。
