package qsel

import (
	"crypto/sha256"
	"encoding/hex"
	"math"
	"testing"
)

// 對照 NumPy 的 float32→float16（就近捨入、平手取偶數）：200,000 個由 xorshift32（種子 0x12345678）產生的位元型樣，
// 其中四分之三的指數限在 [95,142]（涵蓋 binary16 的次正規數到溢位），其餘為任意有限值（指數 255 改成 254）。
// 預期的雜湊：np.array(bits, np.uint32).view(np.float32).astype(np.float16).view('<u2').tobytes() 的 SHA-256。
func TestF32ToF16MatchesNumPy(t *testing.T) {
	const want = "adc2b866f8d8ac0056ee0732dc95e8428c51ef8bdf1391df2c58087590bc7d58"
	x := uint32(0x12345678)
	out := make([]byte, 0, 400000)
	for i := 0; i < 200000; i++ {
		x ^= x << 13
		x ^= x >> 17
		x ^= x << 5
		b := x
		if i%4 != 3 {
			b = b&0x807fffff | (95+(b>>23)%48)<<23
		} else if b>>23&0xff == 255 {
			b = b&0x807fffff | 254<<23
		}
		h, _ := f32ToF16(b) // 溢位時回傳 ±Inf 的位元型樣，與 NumPy 相同
		out = append(out, byte(h), byte(h>>8))
	}
	sum := sha256.Sum256(out)
	if got := hex.EncodeToString(sum[:]); got != want {
		t.Fatalf("binary16 轉換與 NumPy 不同：%s", got)
	}
}

// 65,536 個 binary16 型樣：有限值轉成 fp32 再轉回來必須得到原來的位元（含 ±0 與全部次正規數）。
func TestF16RoundTrip(t *testing.T) {
	for h := 0; h < 1<<16; h++ {
		if h>>10&31 == 31 {
			continue
		}
		f := f16ToF32(uint16(h))
		got, ok := f32ToF16(math.Float32bits(f))
		if !ok || got != uint16(h) {
			t.Fatalf("0x%04x → %g → 0x%04x（ok=%v）", h, f, got, ok)
		}
	}
}

// 溢位要報出來：65519.99 以下捨入成 65504，65520 起不能表示。
func TestF16Overflow(t *testing.T) {
	for _, c := range []struct {
		v  float32
		ok bool
	}{{65504, true}, {65519, true}, {65520, false}, {1e9, false}, {-65520, false}, {-65504, true}} {
		if _, ok := f32ToF16(math.Float32bits(c.v)); ok != c.ok {
			t.Errorf("%g：ok=%v，應為 %v", c.v, ok, c.ok)
		}
	}
	if _, ok := f32ToF16(math.Float32bits(float32(math.Inf(1)))); ok {
		t.Error("Inf 被接受")
	}
	defer func() {
		r := recover()
		if e, ok := r.(refused); !ok || e.what == "" {
			t.Fatalf("溢位沒有以拒絕轉檔回報：%v", r)
		}
	}()
	half("測試張量", math.Float32bits(70000))
}

func TestConvertOptions(t *testing.T) {
	if _, err := ConvertWith(nil, nil, Options{Weights: "q4"}); err == nil {
		t.Fatal("不認得的權重格式被接受")
	}
}
