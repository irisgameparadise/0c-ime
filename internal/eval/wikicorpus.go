package eval

import (
	"bufio"
	"fmt"
	"io"
	"math/rand"
	"sort"
	"strings"

	"github.com/0c-biggo/0c-ime/core/zhuyin"
)

// CorpusCase 是一個由純文字句子切出的打字案例：先以 LeftReading 打出前文並提交，
// 再逐音節打 Reading。Left、Want 是原文（答案），只供對照，不進引擎。
type CorpusCase struct {
	ID          string `json:"id"`
	Bucket      string `json:"bucket"` // short 2-4／mid 5-10／long 11-32，依待選字段的音節數
	Source      string `json:"source"`
	Left        string `json:"left"`
	Want        string `json:"want"`
	LeftReading string `json:"left_reading"`
	Reading     string `json:"reading"`
}

// CorpusBucket 回傳待選字段音節數所屬的長度分組。
func CorpusBucket(n int) string {
	switch {
	case n <= 4:
		return "short"
	case n <= 10:
		return "mid"
	}
	return "long"
}

// CorpusChunks 讀入文字（一行一段），以 Chunks 切出長度 ≥ min 的純漢字片段，去重後排序。
func CorpusChunks(r io.Reader, min int) ([]string, error) {
	var chunks []string
	seen := map[string]bool{}
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	for sc.Scan() {
		for _, c := range Chunks(sc.Text(), min) {
			if !seen[c] {
				seen[c] = true
				chunks = append(chunks, c)
			}
		}
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	sort.Strings(chunks)
	return chunks, nil
}

// CorpusCases 從已排序去重的片段挑出最多 n 個案例。固定種子，同一份片段與同一個資料包得到同一份清單。
//
// 目標長度依 short、mid、mid、long、long 輪流；前文 80% 為 2～20 字，其餘無前文。
// 前文或待選字段只要有詞庫標不出音的字，就跳過這個片段，不補標也不手改。
// 讀音由 Reader 標：詞庫最大機率斷詞，多音字依詞決定，同分時依 Reader 的決勝順序。
func CorpusCases(rd Reader, chunks []string, n int, seed int64) []CorpusCase {
	chunks = append([]string(nil), chunks...)
	rng := rand.New(rand.NewSource(seed))
	rng.Shuffle(len(chunks), func(i, j int) { chunks[i], chunks[j] = chunks[j], chunks[i] })
	plan := []string{"short", "mid", "mid", "long", "long"}
	span := map[string][2]int{"short": {2, 4}, "mid": {5, 10}, "long": {11, 32}}
	join := func(s []zhuyin.Syllable) string {
		p := make([]string, len(s))
		for i, y := range s {
			p[i] = string(y)
		}
		return strings.Join(p, " ")
	}
	var cases []CorpusCase
	for _, ch := range chunks {
		if len(cases) >= n {
			break
		}
		rs := []rune(ch)
		lo, hi := span[plan[len(cases)%len(plan)]][0], span[plan[len(cases)%len(plan)]][1]
		if len(rs) < lo {
			continue
		}
		sufLen := lo + rng.Intn(min(hi, len(rs))-lo+1)
		maxLeft := len(rs) - sufLen
		leftLen := 0
		if rng.Intn(5) > 0 && maxLeft >= 2 {
			leftLen = 2 + rng.Intn(min(maxLeft, 20)-1)
		}
		start := rng.Intn(len(rs) - sufLen - leftLen + 1)
		left := string(rs[start : start+leftLen])
		want := string(rs[start+leftLen : start+leftLen+sufLen])
		var lr, wr []zhuyin.Syllable
		var ok bool
		if left != "" {
			if lr, ok = rd.Annotate(left); !ok {
				continue
			}
		}
		if wr, ok = rd.Annotate(want); !ok {
			continue
		}
		cases = append(cases, CorpusCase{ID: fmt.Sprintf("c%04d", len(cases)+1), Bucket: CorpusBucket(len(wr)),
			Source: "chunk:" + ch, Left: left, Want: want, LeftReading: join(lr), Reading: join(wr)})
	}
	return cases
}
