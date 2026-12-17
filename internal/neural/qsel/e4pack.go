package qsel

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"os"
)

// E4 權重包（-weights e4 的輸入）：已經量化好的隱藏層線性權重，位元組就是 qsel 檔裡 dtype 5 的內容。
// 量化本身（位寬分配、逐欄誤差補償）要用校準資料跑模型，是離線步驟（qsel_e4_recipe.py）；轉檔器只負責核對與打包，
// 所以同一個 model.onnx、同一個包永遠轉出相同的位元組。
//
//	"QSELE4P1" | model.onnx 的 sha256 (32) | u32 張量數 | 每個張量：
//	u32 名稱長度 | 名稱（model.onnx 裡 MatMul 權重的初始值名稱） | u32 rows（輸出列數 N） | u32 cols（輸入維 K）
//	| u64 資料長度 | 資料（E4B11） | u32 × (rows+1) 列偏移
//
// 塊版面見 qsel.c 的 e4_row：每塊 64 個值；1 位元組位寬 w（2..12 或 16）；w<16 時 2 位元組 f16 尺度＋8w 位元組的碼；w＝16 時 128 位元組 f16。
const (
	e4Magic     = "QSELE4P1"
	dtE4B11     = 5
	dtU32       = 6
	e4BlockVals = 64
)

type e4Tensor struct {
	rows, cols int
	data       []byte
	off        []uint32
}

// e4BlockLen 回傳位寬 w 的塊長度（位元組）；w 不合法回 0。
func e4BlockLen(w byte) int {
	switch {
	case w == 16:
		return 1 + 128
	case w >= 2 && w <= 12:
		return 3 + 8*int(w)
	}
	return 0
}

// check 核對一個張量：列偏移從 0 遞增、末項＝資料長度，每一列剛好由 cols/64 個合法的塊組成，碼不超過 2L，尺度是有限的 f16。
func (t *e4Tensor) check(name string) error {
	if t.rows <= 0 || t.cols <= 0 || t.cols%e4BlockVals != 0 {
		return fmt.Errorf("%s：形狀 %d x %d 不合法（cols 要是 64 的倍數）", name, t.rows, t.cols)
	}
	if len(t.off) != t.rows+1 || t.off[0] != 0 || int(t.off[t.rows]) != len(t.data) {
		return fmt.Errorf("%s：列偏移表與資料長度不符", name)
	}
	for r := 0; r < t.rows; r++ {
		a, b := int(t.off[r]), int(t.off[r+1])
		if b < a || b > len(t.data) {
			return fmt.Errorf("%s：第 %d 列的偏移不遞增", name, r)
		}
		p := a
		for g := 0; g < t.cols/e4BlockVals; g++ {
			if p >= b {
				return fmt.Errorf("%s：第 %d 列的塊不足", name, r)
			}
			w := t.data[p]
			n := e4BlockLen(w)
			if n == 0 || p+n > b {
				return fmt.Errorf("%s：第 %d 列第 %d 塊位寬 %d 不合法或超出列", name, r, g, w)
			}
			if w != 16 {
				sc := binary.LittleEndian.Uint16(t.data[p+1:])
				if sc&0x7c00 == 0x7c00 {
					return fmt.Errorf("%s：第 %d 列第 %d 塊的尺度不是有限值", name, r, g)
				}
				L, acc, nb, q := (1<<(int(w)-1))-1, uint64(0), 0, p+3
				for i := 0; i < e4BlockVals; i++ {
					for nb < int(w) {
						acc |= uint64(t.data[q]) << nb
						q++
						nb += 8
					}
					if int(acc&(1<<w-1)) > 2*L {
						return fmt.Errorf("%s：第 %d 列第 %d 塊的碼超出範圍", name, r, g)
					}
					acc >>= w
					nb -= int(w)
				}
			}
			p += n
		}
		if p != b {
			return fmt.Errorf("%s：第 %d 列長度與塊數不符", name, r)
		}
	}
	return nil
}

func (t *e4Tensor) offBytes() []byte {
	b := make([]byte, 4*len(t.off))
	for i, v := range t.off {
		binary.LittleEndian.PutUint32(b[4*i:], v)
	}
	return b
}

// readE4Pack 讀並核對權重包；model 是 model.onnx 的內容（包記下它的 sha256，不符就拒絕）。
func readE4Pack(path string, model []byte) (map[string]*e4Tensor, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if len(b) < 8+32+4 || !bytes.Equal(b[:8], []byte(e4Magic)) {
		return nil, fmt.Errorf("qsel: %s 不是 E4 權重包", path)
	}
	if sum := sha256.Sum256(model); !bytes.Equal(b[8:40], sum[:]) {
		return nil, fmt.Errorf("qsel: E4 權重包不是這個 model.onnx 的（sha256 不符）")
	}
	le := binary.LittleEndian
	n := int(le.Uint32(b[40:]))
	p := 44
	short := func(k int) bool { return k < 0 || p+k > len(b) || p+k < p }
	out := map[string]*e4Tensor{}
	for i := 0; i < n; i++ {
		if short(4) {
			return nil, fmt.Errorf("qsel: E4 權重包被截斷")
		}
		nl := int(le.Uint32(b[p:]))
		p += 4
		if short(nl + 4 + 4 + 8) {
			return nil, fmt.Errorf("qsel: E4 權重包被截斷")
		}
		name := string(b[p : p+nl])
		p += nl
		t := &e4Tensor{rows: int(le.Uint32(b[p:])), cols: int(le.Uint32(b[p+4:]))}
		dl := le.Uint64(b[p+8:])
		p += 16
		if dl > uint64(len(b)) || t.rows < 0 || t.rows > 1<<24 || short(int(dl)+4*(t.rows+1)) {
			return nil, fmt.Errorf("qsel: E4 權重包被截斷")
		}
		t.data = b[p : p+int(dl)]
		p += int(dl)
		t.off = make([]uint32, t.rows+1)
		for j := range t.off {
			t.off[j] = le.Uint32(b[p+4*j:])
		}
		p += 4 * (t.rows + 1)
		if out[name] != nil {
			return nil, fmt.Errorf("qsel: E4 權重包有重複的張量 %s", name)
		}
		if err := t.check(name); err != nil {
			return nil, fmt.Errorf("qsel: E4 權重包：%w", err)
		}
		out[name] = t
	}
	if p != len(b) {
		return nil, fmt.Errorf("qsel: E4 權重包尾端多出 %d bytes", len(b)-p)
	}
	return out, nil
}
