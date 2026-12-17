package qsel

import (
	"encoding/binary"
	"math"
)

// half 把 fp32 的位元型樣（bits）轉成 IEEE binary16（就近捨入、平手取偶數；次正規數照 IEEE 轉換）。
// 絕對值大到捨入後超過 65504 時溢位：轉檔直接拒絕，不靜默飽和成 Inf 或 65504。name 只用在錯誤訊息。
func half(name string, bits uint32) uint16 {
	h, ok := f32ToF16(bits)
	need(ok, "%s 有超出 binary16 範圍的值（|x| ≥ 65520）", name)
	return h
}

// f32ToF16 轉一個有限的 fp32；ok 為 false 表示溢位（或輸入不是有限值）。
func f32ToF16(b uint32) (h uint16, ok bool) {
	sign := uint16(b>>16) & 0x8000
	exp := int(b>>23) & 0xff
	man := b & 0x7fffff
	switch {
	case exp == 0xff:
		return sign | 0x7c00, false
	case exp == 0: // fp32 的次正規數太小，捨入後是 ±0
		return sign, true
	}
	e := exp - 127 + 15
	if e >= 31 {
		return sign | 0x7c00, false
	}
	if e <= 0 { // binary16 的次正規數或 0：尾數補上隱含的 1 再右移
		shift := uint(14 - e)
		if shift > 24 {
			return sign, true
		}
		man |= 0x800000
		r, rem, half := man>>shift, man&(1<<shift-1), uint32(1)<<(shift-1)
		if rem > half || rem == half && r&1 == 1 {
			r++ // 進位到 0x400 剛好是最小的正規數
		}
		return sign | uint16(r), true
	}
	r, rem := man>>13, man&0x1fff
	if rem > 0x1000 || rem == 0x1000 && r&1 == 1 {
		r++
	}
	v := uint32(e)<<10 + r // 尾數進位時自然進到指數
	if v >= 0x7c00 {
		return sign | 0x7c00, false
	}
	return sign | uint16(v), true
}

// f16ToF32 是 f32ToF16 的反向（測試用）。
func f16ToF32(h uint16) float32 {
	sign := float32(1)
	if h&0x8000 != 0 {
		sign = -1
	}
	e, m := int(h>>10)&31, float32(h&1023)
	switch e {
	case 0:
		return sign * float32(math.Ldexp(float64(m), -24))
	case 31:
		if m == 0 {
			return float32(math.Inf(int(sign)))
		}
		return float32(math.NaN())
	}
	return sign * float32(math.Ldexp(float64(1024+m), e-25))
}

func halfBytes(v []uint16) []byte {
	b := make([]byte, 2*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint16(b[2*i:], x)
	}
	return b
}

// halves 把小端 fp32 位元組逐個轉成 binary16 的小端位元組。
func halves(name string, f32 []byte) []byte {
	b := make([]byte, len(f32)/2)
	for i := 0; i < len(f32); i += 4 {
		binary.LittleEndian.PutUint16(b[i/2:], half(name, binary.LittleEndian.Uint32(f32[i:])))
	}
	return b
}
