// 0c-wikicorpus 由公開的維基百科條目導言與專案自己的 testdata/cases 讀音，產生「逐鍵打字時引擎送去重排的請求」題集。
// 題集內容（維基文字）不進 repo：這裡只有清單、抓取與產生程式，使用者在自己的機器上抓取、產生。
// 子命令：fetch（抓導言文字）、cases（切句標音）、base（錄基底句）、record（錄維基案例）、dedupe（與基底剔重）。
package main

import (
	"bufio"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/0c-biggo/0c-ime/core/proto"
	"github.com/0c-biggo/0c-ime/core/zhuyin"
	"github.com/0c-biggo/0c-ime/internal/datapack"
	"github.com/0c-biggo/0c-ime/internal/eval"
	"github.com/0c-biggo/0c-ime/internal/nativeinput"
)

const api = "https://zh.wikipedia.org/w/api.php"

func main() {
	if len(os.Args) < 2 {
		usage()
	}
	var err error
	switch os.Args[1] {
	case "fetch":
		err = fetch(os.Args[2:])
	case "cases":
		err = cases(os.Args[2:])
	case "base":
		err = base(os.Args[2:])
	case "record":
		err = record(os.Args[2:])
	case "dedupe":
		err = dedupe(os.Args[2:])
	default:
		usage()
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func usage() {
	fmt.Fprintln(os.Stderr, "用法：0c-wikicorpus fetch|cases|base|record|dedupe …（見 README.md）")
	os.Exit(2)
}

// ---- fetch ----

type page struct {
	id     int
	revid  int
	sha256 string
}

// 清單格式：每行 pageid、revid、導言文字的 SHA-256，以 Tab 分隔；# 開頭為註解。
func readPages(path string) ([]page, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var out []page
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		f := strings.Split(line, "\t")
		id, err := strconv.Atoi(f[0])
		if err != nil {
			return nil, fmt.Errorf("清單格式錯誤：%q", line)
		}
		p := page{id: id}
		if len(f) > 1 {
			p.revid, _ = strconv.Atoi(f[1])
		}
		if len(f) > 2 {
			p.sha256 = f[2]
		}
		out = append(out, p)
	}
	return out, sc.Err()
}

func httpJSON(u string, v any) error {
	var last error
	for try := 0; try < 4; try++ {
		if try > 0 {
			time.Sleep(time.Duration(2<<try) * time.Second)
		}
		req, _ := http.NewRequest("GET", u, nil)
		// 通用工具名，不帶個人資訊。
		req.Header.Set("User-Agent", "0c-wikicorpus/1 (corpus builder; github.com/0c-biggo/0c-ime)")
		resp, err := (&http.Client{Timeout: 60 * time.Second}).Do(req)
		if err != nil {
			last = err
			continue
		}
		b, err := io.ReadAll(resp.Body)
		resp.Body.Close()
		if err != nil || resp.StatusCode != 200 {
			last = fmt.Errorf("HTTP %d %v", resp.StatusCode, err)
			continue
		}
		return json.Unmarshal(b, v)
	}
	return last
}

func sha(s string) string {
	h := sha256.Sum256([]byte(s))
	return hex.EncodeToString(h[:])
}

func fetch(args []string) error {
	fs := flag.NewFlagSet("fetch", flag.ExitOnError)
	list := fs.String("pages", "", "條目清單（pageid[TAB]revid[TAB]sha256）")
	out := fs.String("out", "", "輸出文字檔（一行一段）")
	lock := fs.String("write-lock", "", "把目前的 revid 與雜湊寫成新清單（建立或更新清單時用）")
	drift := fs.Bool("allow-drift", false, "條目已被編輯、與清單的 revid 或雜湊不同時，仍繼續（題集就不會與公布的相同）")
	fs.Parse(args)
	pages, err := readPages(*list)
	if err != nil || *out == "" {
		return errors.Join(err, errors.New("需要 -pages 與 -out"))
	}
	got := map[int]page{}
	text := map[int]string{}
	for i := 0; i < len(pages); i += 20 {
		batch := pages[i:min(i+20, len(pages))]
		ids := make([]string, len(batch))
		for j, p := range batch {
			ids[j] = strconv.Itoa(p.id)
		}
		q := url.Values{"action": {"query"}, "format": {"json"}, "pageids": {strings.Join(ids, "|")},
			"prop": {"extracts|revisions"}, "rvprop": {"ids"}, "explaintext": {"1"}, "exintro": {"1"},
			"exlimit": {"max"}, "variant": {"zh-tw"}}
		var r struct {
			Query struct {
				Pages map[string]struct {
					PageID    int    `json:"pageid"`
					Extract   string `json:"extract"`
					Revisions []struct {
						RevID int `json:"revid"`
					} `json:"revisions"`
				} `json:"pages"`
			} `json:"query"`
		}
		if err := httpJSON(api+"?"+q.Encode(), &r); err != nil {
			return err
		}
		for _, p := range r.Query.Pages {
			var lines []string
			for _, l := range strings.Split(p.Extract, "\n") {
				if l = strings.TrimSpace(l); l != "" {
					lines = append(lines, l)
				}
			}
			rev := 0
			if len(p.Revisions) > 0 {
				rev = p.Revisions[0].RevID
			}
			t := strings.Join(lines, "\n")
			got[p.PageID] = page{id: p.PageID, revid: rev, sha256: sha(t)}
			text[p.PageID] = t
		}
		time.Sleep(time.Second) // 溫和限速
	}
	var w strings.Builder
	var fresh []page
	changed := 0
	for _, p := range pages {
		g, ok := got[p.id]
		if !ok || text[p.id] == "" {
			return fmt.Errorf("條目 %d 沒有導言", p.id)
		}
		if (p.revid != 0 && p.revid != g.revid) || (p.sha256 != "" && p.sha256 != g.sha256) {
			changed++
			fmt.Fprintf(os.Stderr, "條目 %d 與清單不同（revid %d→%d）\n", p.id, p.revid, g.revid)
		}
		fresh = append(fresh, g)
		w.WriteString(text[p.id])
		w.WriteString("\n")
	}
	if changed > 0 && !*drift && *lock == "" {
		return fmt.Errorf("%d 篇條目已被編輯，與清單不同；加 -allow-drift 仍要繼續", changed)
	}
	if err := os.WriteFile(*out, []byte(w.String()), 0o644); err != nil {
		return err
	}
	if *lock != "" {
		var b strings.Builder
		b.WriteString("# pageid\trevid\tsha256(導言文字，zh-tw)\n")
		for _, p := range fresh {
			fmt.Fprintf(&b, "%d\t%d\t%s\n", p.id, p.revid, p.sha256)
		}
		if err := os.WriteFile(*lock, []byte(b.String()), 0o644); err != nil {
			return err
		}
	}
	fmt.Printf("fetched %d pages, changed %d, text sha256 %s\n", len(pages), changed, sha(w.String()))
	return nil
}

// ---- cases ----

func cases(args []string) error {
	fs := flag.NewFlagSet("cases", flag.ExitOnError)
	data := fs.String("data", "", "字典資料夾（assets/data）")
	in := fs.String("text", "", "fetch 產生的文字檔")
	out := fs.String("out", "", "輸出 JSONL")
	n := fs.Int("n", 600, "案例數")
	seed := fs.Int64("seed", 20261213, "亂數種子")
	fs.Parse(args)
	lex, lm, err := datapack.OpenCompact(*data)
	if err != nil {
		return err
	}
	f, err := os.Open(*in)
	if err != nil {
		return err
	}
	defer f.Close()
	chunks, err := eval.CorpusChunks(f, 6)
	if err != nil {
		return err
	}
	cs := eval.CorpusCases(eval.NewReader(lex, lm), chunks, *n, *seed)
	var b strings.Builder
	for _, c := range cs {
		j, _ := json.Marshal(c)
		b.Write(j)
		b.WriteByte('\n')
	}
	fmt.Printf("%d chunks, %d cases\n", len(chunks), len(cs))
	return os.WriteFile(*out, []byte(b.String()), 0o644)
}

// ---- record ----

// 每一筆請求：引擎在這一鍵實際送去重排的請求（前文、讀音、候選與統計分數）。
// 不載入神經模型：句子與前文由統計首選決定，所以輸出完全由字典與引擎決定，重跑得到同樣的位元組。
type line struct {
	Case string `json:"case"`
	nativeinput.RankingRequest
}

func syllables(s string) []zhuyin.Syllable {
	var out []zhuyin.Syllable
	for _, f := range strings.Fields(s) {
		out = append(out, zhuyin.Syllable(f))
	}
	return out
}

func typeInto(e *nativeinput.Evaluator, id string, ys []zhuyin.Syllable, w func(line) error) error {
	for _, y := range ys {
		_, req, err := e.CaptureSyllable(y)
		if err != nil {
			return fmt.Errorf("%s：%w", id, err)
		}
		if req != nil {
			if err := w(line{Case: id, RankingRequest: *req}); err != nil {
				return err
			}
		}
	}
	return nil
}

// 開一個乾淨的 session，並宣告外殼能確認前文（引擎在這之前不保留提交過的文字）。
func fresh(e *nativeinput.Evaluator) error {
	if err := e.FreshCaptureContext(true); err != nil {
		return err
	}
	e.Do(proto.Request{Type: proto.Context, ContextEnabled: true})
	return e.Err()
}

// 提交目前組字，並照外殼握手把這段提交確認為下一段的前文。
func commit(e *nativeinput.Evaluator) error {
	snap := e.Do(proto.Request{Type: proto.Commit, ContextEnabled: true})
	if e.Err() != nil {
		return e.Err()
	}
	if snap.ContextID != 0 {
		e.Do(proto.Request{Type: proto.Context, On: true, ContextID: snap.ContextID, ContextEnabled: true})
	}
	return e.Err()
}

func openOut(path string) (*bufio.Writer, func() error, error) {
	f, err := os.Create(path)
	if err != nil {
		return nil, nil, err
	}
	bw := bufio.NewWriter(f)
	return bw, func() error { return errors.Join(bw.Flush(), f.Close()) }, nil
}

func write(bw *bufio.Writer) func(line) error {
	return func(l line) error {
		b, err := json.Marshal(l)
		if err != nil {
			return err
		}
		bw.Write(b)
		return bw.WriteByte('\n')
	}
}

// base：一個 session 依序打每句（一行一句注音），每句提交後前文累積；與評測用的基底題集相同的打法。
func base(args []string) error {
	fs := flag.NewFlagSet("base", flag.ExitOnError)
	server := fs.String("server", "", "0c-server 路徑")
	data := fs.String("data", "", "字典資料夾")
	items := fs.String("items", "", "句子清單（base_items.py 的輸出）")
	out := fs.String("out", "", "輸出 JSONL")
	fs.Parse(args)
	b, err := os.ReadFile(*items)
	if err != nil {
		return err
	}
	e, err := nativeinput.OpenEvaluator(*server, *data)
	if err != nil {
		return err
	}
	defer e.Close()
	bw, closeOut, err := openOut(*out)
	if err != nil {
		return err
	}
	if err := fresh(e); err != nil {
		return err
	}
	w, n := write(bw), 0
	for i, s := range strings.Split(strings.TrimSpace(string(b)), "\n") {
		if strings.TrimSpace(s) == "" {
			continue
		}
		if err := typeInto(e, fmt.Sprintf("b%04d", i+1), syllables(s), w); err != nil {
			return err
		}
		if err := commit(e); err != nil {
			return err
		}
		n++
	}
	fmt.Printf("%d sentences\n", n)
	return closeOut()
}

// record：每個案例各開一個乾淨 session：先打前文並提交，再逐音節打待選字段。
func record(args []string) error {
	fs := flag.NewFlagSet("record", flag.ExitOnError)
	server := fs.String("server", "", "0c-server 路徑")
	data := fs.String("data", "", "字典資料夾")
	in := fs.String("cases", "", "cases 的輸出")
	out := fs.String("out", "", "輸出 JSONL")
	fs.Parse(args)
	f, err := os.Open(*in)
	if err != nil {
		return err
	}
	defer f.Close()
	e, err := nativeinput.OpenEvaluator(*server, *data)
	if err != nil {
		return err
	}
	defer e.Close()
	bw, closeOut, err := openOut(*out)
	if err != nil {
		return err
	}
	w, n := write(bw), 0
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	for sc.Scan() {
		var c eval.CorpusCase
		if err := json.Unmarshal(sc.Bytes(), &c); err != nil {
			return err
		}
		if err := fresh(e); err != nil {
			return err
		}
		if c.LeftReading != "" {
			if err := typeInto(e, c.ID, syllables(c.LeftReading), w); err != nil {
				return err
			}
			if err := commit(e); err != nil {
				return err
			}
		}
		if err := typeInto(e, c.ID, syllables(c.Reading), w); err != nil {
			return err
		}
		n++
	}
	fmt.Printf("%d cases\n", n)
	return errors.Join(sc.Err(), closeOut())
}

// ---- dedupe ----

func key(raw []byte) (string, string, error) {
	var r struct {
		Case       string            `json:"case"`
		Context    string            `json:"context"`
		Reading    []zhuyin.Syllable `json:"reading"`
		Candidates []struct {
			Text string `json:"text"`
		} `json:"candidates"`
	}
	if err := json.Unmarshal(raw, &r); err != nil {
		return "", "", err
	}
	var b strings.Builder
	b.WriteString(r.Context)
	b.WriteByte(0)
	for _, y := range r.Reading {
		b.WriteString(string(y))
		b.WriteByte(' ')
	}
	for _, c := range r.Candidates {
		b.WriteByte(0)
		b.WriteString(c.Text)
	}
	return r.Case, b.String(), nil
}

// dedupe：維基案例只要有任何一筆請求（前文、讀音、候選文字都相同）出現在基底題集裡，整個案例剔除。
func dedupe(args []string) error {
	fs := flag.NewFlagSet("dedupe", flag.ExitOnError)
	baseFile := fs.String("base", "", "base 的輸出")
	in := fs.String("in", "", "record 的輸出")
	out := fs.String("out", "", "剔重後的題集")
	fs.Parse(args)
	read := func(path string) ([][]byte, error) {
		f, err := os.Open(path)
		if err != nil {
			return nil, err
		}
		defer f.Close()
		var rows [][]byte
		sc := bufio.NewScanner(f)
		sc.Buffer(make([]byte, 1<<20), 1<<24)
		for sc.Scan() {
			rows = append(rows, append([]byte(nil), sc.Bytes()...))
		}
		return rows, sc.Err()
	}
	bs, err := read(*baseFile)
	if err != nil {
		return err
	}
	ws, err := read(*in)
	if err != nil {
		return err
	}
	seen := map[string]bool{}
	for _, r := range bs {
		_, k, err := key(r)
		if err != nil {
			return err
		}
		seen[k] = true
	}
	drop, cases := map[string]bool{}, map[string]bool{}
	keys := make([]string, len(ws))
	ids := make([]string, len(ws))
	for i, r := range ws {
		ids[i], keys[i], err = key(r)
		if err != nil {
			return err
		}
		cases[ids[i]] = true
		if seen[keys[i]] {
			drop[ids[i]] = true
		}
	}
	var b strings.Builder
	kept := 0
	for i, r := range ws {
		if !drop[ids[i]] {
			b.Write(r)
			b.WriteByte('\n')
			kept++
		}
	}
	names := make([]string, 0, len(drop))
	for id := range drop {
		names = append(names, id)
	}
	sort.Strings(names)
	fmt.Printf("cases %d, dropped %d %v, requests kept %d\n", len(cases), len(drop), names, kept)
	return os.WriteFile(*out, []byte(b.String()), 0o644)
}
