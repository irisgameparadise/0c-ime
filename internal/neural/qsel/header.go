package qsel

import (
	"bufio"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
)

// Header 是 qsel 檔頭裡宿主要核對的部分（完整的檔頭與張量表由 worker 的 qsel_open 核對，含 CRC）。
type Header struct {
	Kind                     int
	Version                  int
	ColdTail                 bool   // v3 旗標 bit0：資料段（與 SHA）之後還有冷資料尾段，讀回時另行分塊驗證
	DataSHA256, SourceSHA256 string // 資料段、轉檔來源 model.onnx 的 SHA-256
	DataOffset, DataSize     int64
}

// ReadHeader 讀 qsel v2 或 v3 檔頭的前 104 bytes（v3 是含新 dtype 的檔，例如 --weights f16）。
func ReadHeader(r io.Reader) (Header, error) {
	var h Header
	b := make([]byte, 104)
	if _, err := io.ReadFull(r, b); err != nil {
		return h, err
	}
	le := binary.LittleEndian
	if string(b[:8]) != magic || (le.Uint32(b[8:]) != version && le.Uint32(b[8:]) != versionNewDtype) {
		return h, errors.New("not a qsel v2 or v3 file")
	}
	h.Version = int(le.Uint32(b[8:]))
	h.Kind = int(le.Uint32(b[20:]))
	h.DataOffset, h.DataSize = int64(le.Uint64(b[24:])), int64(le.Uint64(b[32:]))
	h.DataSHA256, h.SourceSHA256 = hex.EncodeToString(b[40:72]), hex.EncodeToString(b[72:104])
	return h, nil
}

// Check 核對 path 是從 sourceSHA 那個 model.onnx 轉出的 qsel 檔（kind 為負時不看種類）、大小與檔頭相符；
// full 時另外把整個資料段算一次 SHA-256，確認沒有損毀。
func Check(path string, kind int, sourceSHA string, full bool) (Header, error) {
	f, err := os.Open(path)
	if err != nil {
		return Header{}, err
	}
	defer f.Close()
	h, err := ReadHeader(f)
	if err != nil {
		return h, fmt.Errorf("%s: %w", path, err)
	}
	st, err := f.Stat()
	if err != nil {
		return h, err
	}
	if h.Version == versionNewDtype && h.DataOffset >= hdrFixed {
		var fl [4]byte
		if _, err := f.ReadAt(fl[:], 420); err != nil {
			return h, fmt.Errorf("%s: %w", path, err)
		}
		flags := binary.LittleEndian.Uint32(fl[:])
		if flags&^(flagColdTail|flagLowRank) != 0 {
			return h, fmt.Errorf("%s has unknown flags", path)
		}
		h.ColdTail = flags&flagColdTail != 0
	}
	sizeOK := st.Size() == h.DataOffset+h.DataSize
	if h.ColdTail {
		sizeOK = st.Size() >= h.DataOffset+h.DataSize
	}
	switch {
	case kind >= 0 && h.Kind != kind:
		return h, fmt.Errorf("%s is the wrong kind of model", path)
	case h.SourceSHA256 != sourceSHA:
		return h, fmt.Errorf("%s was not converted from this model.onnx", path)
	case h.DataOffset < 104 || h.DataSize <= 0 || !st.Mode().IsRegular() || !sizeOK:
		return h, fmt.Errorf("%s has the wrong size", path)
	}
	if !full {
		return h, nil
	}
	if _, err := f.Seek(h.DataOffset, io.SeekStart); err != nil {
		return h, err
	}
	sum := sha256.New()
	if _, err := io.CopyN(sum, bufio.NewReaderSize(f, 1<<20), h.DataSize); err != nil {
		return h, err
	}
	if hex.EncodeToString(sum.Sum(nil)) != h.DataSHA256 {
		return h, fmt.Errorf("%s is damaged", path)
	}
	return h, nil
}

// Stub 是檔頭雜湊正確、資料是 data 的 qsel 檔，只給測試用（worker 開不了：沒有張量表）。
func Stub(kind int, sourceSHA string, data []byte) []byte {
	b := make([]byte, 128)
	copy(b, magic)
	le := binary.LittleEndian
	le.PutUint32(b[8:], version)
	le.PutUint32(b[20:], uint32(kind))
	le.PutUint64(b[24:], 128)
	le.PutUint64(b[32:], uint64(len(data)))
	sum := sha256.Sum256(data)
	copy(b[40:], sum[:])
	src, _ := hex.DecodeString(sourceSHA)
	copy(b[72:], src)
	return append(b, data...)
}
