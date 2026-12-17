package qsel

import (
	"crypto/sha256"
	"encoding/binary"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// 一個合法的小張量：2 列、128 欄（每列 2 塊）；第一列用 11 位與 16 位，第二列用 2 位與 12 位。
func testTensor() *e4Tensor {
	var data []byte
	off := []uint32{0}
	block := func(w byte, scale uint16, code func(i int) int) {
		data = append(data, w)
		if w == 16 {
			for i := 0; i < 64; i++ {
				data = append(data, byte(i), 0x3c) // 1.0 附近的 f16
			}
			return
		}
		data = append(data, byte(scale), byte(scale>>8))
		var acc uint64
		nb := 0
		for i := 0; i < 64; i++ {
			acc |= uint64(code(i)) << nb
			nb += int(w)
			for nb >= 8 {
				data = append(data, byte(acc))
				acc >>= 8
				nb -= 8
			}
		}
	}
	block(11, 0x2c00, func(i int) int { return i * 31 % 2047 })
	block(16, 0, nil)
	off = append(off, uint32(len(data)))
	block(2, 0x3c00, func(i int) int { return i % 3 })
	block(12, 0x3800, func(i int) int { return i * 977 % 4095 })
	off = append(off, uint32(len(data)))
	return &e4Tensor{rows: 2, cols: 128, data: data, off: off}
}

func TestE4TensorCheck(t *testing.T) {
	if err := testTensor().check("t"); err != nil {
		t.Fatal(err)
	}
	for name, mut := range map[string]func(*e4Tensor){
		"位寬 0":   func(x *e4Tensor) { x.data[0] = 0 },
		"位寬 13":  func(x *e4Tensor) { x.data[0] = 13 },
		"尺度 Inf": func(x *e4Tensor) { x.data[1], x.data[2] = 0, 0x7c },
		"碼超界": func(x *e4Tensor) {
			x.data[3+int(x.off[1])+0] = 0
			x.data[int(x.off[1])] = 2
			x.data[int(x.off[1])+3] = 0xff
		},
		"偏移不是 0 起算":    func(x *e4Tensor) { x.off[0] = 1 },
		"末項不是長度":       func(x *e4Tensor) { x.off[2]-- },
		"偏移遞減":         func(x *e4Tensor) { x.off[1], x.off[2] = x.off[2], x.off[1] },
		"cols 不是 64 倍": func(x *e4Tensor) { x.cols = 100 },
		"列比塊數長":        func(x *e4Tensor) { x.off[1]++; x.data = append(x.data, 0); x.off[2]++ },
	} {
		x := testTensor()
		mut(x)
		if x.check("t") == nil {
			t.Errorf("%s：應該被拒絕", name)
		}
	}
}

func writePack(t *testing.T, model []byte, tensors map[string]*e4Tensor) string {
	var b []byte
	le := binary.LittleEndian
	b = append(b, e4Magic...)
	sum := sha256.Sum256(model)
	b = append(b, sum[:]...)
	b = le.AppendUint32(b, uint32(len(tensors)))
	for name, x := range tensors {
		b = le.AppendUint32(b, uint32(len(name)))
		b = append(b, name...)
		b = le.AppendUint32(b, uint32(x.rows))
		b = le.AppendUint32(b, uint32(x.cols))
		b = le.AppendUint64(b, uint64(len(x.data)))
		b = append(b, x.data...)
		b = append(b, x.offBytes()...)
	}
	p := filepath.Join(t.TempDir(), "w.e4pack")
	if err := os.WriteFile(p, b, 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestReadE4Pack(t *testing.T) {
	model := []byte("model")
	p := writePack(t, model, map[string]*e4Tensor{"val_1": testTensor()})
	got, err := readE4Pack(p, model)
	if err != nil || got["val_1"] == nil || got["val_1"].rows != 2 {
		t.Fatalf("%v %v", got, err)
	}
	if _, err := readE4Pack(p, []byte("other")); err == nil || !strings.Contains(err.Error(), "sha256") {
		t.Errorf("別的 model.onnx 應該被拒絕：%v", err)
	}
	raw, _ := os.ReadFile(p)
	for _, cut := range []int{1, 5, 40, len(raw) - 50} {
		q := filepath.Join(t.TempDir(), "cut")
		os.WriteFile(q, raw[:len(raw)-cut], 0o644)
		if _, err := readE4Pack(q, model); err == nil {
			t.Errorf("截掉 %d bytes 應該被拒絕", cut)
		}
	}
	q := filepath.Join(t.TempDir(), "extra")
	os.WriteFile(q, append(raw, 0), 0o644)
	if _, err := readE4Pack(q, model); err == nil {
		t.Error("尾端多餘的資料應該被拒絕")
	}
}
