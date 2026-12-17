package qsel

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"hash/crc32"
	"math"
	"sort"
)

// 低秩輸出表（LRTAB／COLD）的轉檔端：把一張 f16 輸出表 ŵ（V×D，值已是 f16 可表示）拆成
//
//	ŵ_v ≈ μ̂ + Q̂ ĉ_v      （μ̂：D 維平均；Q̂：K×D 基底，不假設正交；ĉ_v：K 個 f16 係數）
//
// 並對每列算殘差 r_v = ŵ_v − μ̂ − Q̂ĉ_v 的兩個範數上界 ρ_v = ‖r_v‖、τ_v = ‖Q̂ᵀr_v‖，供執行期寫出誤差界
// |h·r_v| ≤ ‖h⊥‖ρ_v + ‖q‖τ_v。所有上界都以「實際儲存值」在 float64 求值，再加上求值本身的捨入界，
// 最後向上取整到 f16（不是經驗值）。ρ 取整後仍 ≥ 0.5 的列（或取整溢位的列）是熱列，照常讀 f16；其餘是冷列。

const (
	lrMargin = 1.0 / (1 << 40) // 比 γ_{600}（≈2^-43.8）大：吸收「算範數」自己的捨入
	u64      = 1.0 / (1 << 53) // float64 的單位捨入 u
	f16Max   = 65504.0
)

// LowRankOptions 是拆解參數；零值＝預設（K=64、熱列門檻 ρ≥0.5）。
type LowRankOptions struct {
	K      int     // 基底維數
	HotRho float64 // ρ_v（取整後）≥ HotRho 的列為熱列
	Sweeps int     // Jacobi 掃描上限（預設 30）
}

// LowRank 是拆解結果（一張表）。
type LowRank struct {
	V, D, K  int
	Mu       []float32 // D
	Q        []float32 // K×D
	Coef     []uint16  // nCold×K，f16
	Rho, Tau []uint16  // nCold，f16，向上取整
	RowMap   []uint32  // V：bit31 設＝冷列（低 31 位是冷列序號）；否則是熱列序號
	Hot      []uint16  // nHot×D，f16（原值）
	Cold     []uint16  // nCold×D，f16（原值）
	M, F     float32   // ‖μ̂‖、‖Q̂‖_F（向上取整）
	Cmax     float32   // max 冷列 ‖ĉ_v‖
	Wmax     float32   // max 全表 ‖ŵ_v‖（熱＋冷）
	BaseSHA  [32]byte  // 完整 f16 表（vocab 順序、小端）的 SHA-256：綁定基底表
	BaseCRC  uint32
}

// gamma 是標準的 γ_n = nu/(1−nu)（u＝2^-53）。
func gamma(n int) float64 { return float64(n) * u64 / (1 - float64(n)*u64) }

// f32Up 回傳 ≥ x 的最小 float32。
func f32Up(x float64) float32 {
	f := float32(x)
	if float64(f) < x {
		f = math.Nextafter32(f, float32(math.Inf(1)))
	}
	return f
}

// f16ToF64 解 binary16（有限值）。
func f16ToF64(h uint16) float64 {
	s := 1.0
	if h&0x8000 != 0 {
		s = -1
	}
	e, m := int(h>>10)&31, float64(h&1023)
	if e == 0 {
		return s * math.Ldexp(m, -24)
	}
	return s * math.Ldexp(1024+m, e-25)
}

// f16Up 回傳 ≥ x（x ≥ 0）的最小 f16；超過 65504 時 ok 為 false。
func f16Up(x float64) (h uint16, ok bool) {
	if x <= 0 {
		return 0, true
	}
	if x > f16Max {
		return 0, false
	}
	// 二分搜尋 0..0x7bff（非負 f16 的位元型樣隨值遞增）
	lo, hi := 0, 0x7bff
	for lo < hi {
		mid := (lo + hi) / 2
		if f16ToF64(uint16(mid)) >= x {
			hi = mid
		} else {
			lo = mid + 1
		}
	}
	return uint16(lo), true
}

// f16Near 就近取整到 f16（平手取偶），溢位回 ok=false。
func f16Near(x float64) (h uint16, ok bool) {
	neg := x < 0 || (x == 0 && math.Signbit(x))
	a := math.Abs(x)
	if math.IsNaN(a) || a >= 65520 {
		return 0, false
	}
	lo, hi := 0, 0x7bff // 最小的 h 使 f16(h) ≥ a
	for lo < hi {
		mid := (lo + hi) / 2
		if f16ToF64(uint16(mid)) >= a {
			hi = mid
		} else {
			lo = mid + 1
		}
	}
	best := uint16(lo)
	if lo > 0 {
		dHi, dLo := f16ToF64(uint16(lo))-a, a-f16ToF64(uint16(lo-1))
		if dLo < dHi || dLo == dHi && lo&1 == 1 {
			best = uint16(lo - 1)
		}
	}
	if neg {
		best |= 0x8000
	}
	return best, true
}

// jacobiTop 對稱矩陣 a（n×n，會被改寫）的特徵分解，回傳依特徵值遞減的前 k 個特徵向量（k×n）。
// 循環 Jacobi：固定掃描順序，同輸入同輸出（可重現）。
func jacobiTop(a []float64, n, k, sweeps int) [][]float64 {
	v := make([]float64, n*n)
	for i := 0; i < n; i++ {
		v[i*n+i] = 1
	}
	for s := 0; s < sweeps; s++ {
		off := 0.0
		for i := 0; i < n; i++ {
			for j := i + 1; j < n; j++ {
				off += a[i*n+j] * a[i*n+j]
			}
		}
		if off < 1e-24 {
			break
		}
		for p := 0; p < n-1; p++ {
			for q := p + 1; q < n; q++ {
				apq := a[p*n+q]
				if math.Abs(apq) < 1e-300 {
					continue
				}
				theta := (a[q*n+q] - a[p*n+p]) / (2 * apq)
				t := 1 / (math.Abs(theta) + math.Sqrt(theta*theta+1))
				if theta < 0 {
					t = -t
				}
				c := 1 / math.Sqrt(t*t+1)
				sn := t * c
				for r := 0; r < n; r++ {
					arp, arq := a[r*n+p], a[r*n+q]
					a[r*n+p], a[r*n+q] = c*arp-sn*arq, sn*arp+c*arq
				}
				for r := 0; r < n; r++ {
					apr, aqr := a[p*n+r], a[q*n+r]
					a[p*n+r], a[q*n+r] = c*apr-sn*aqr, sn*apr+c*aqr
				}
				for r := 0; r < n; r++ {
					vrp, vrq := v[r*n+p], v[r*n+q]
					v[r*n+p], v[r*n+q] = c*vrp-sn*vrq, sn*vrp+c*vrq
				}
			}
		}
	}
	idx := make([]int, n)
	for i := range idx {
		idx[i] = i
	}
	sort.SliceStable(idx, func(x, y int) bool { return a[idx[x]*n+idx[x]] > a[idx[y]*n+idx[y]] })
	out := make([][]float64, k)
	for j := 0; j < k; j++ {
		col := make([]float64, n)
		for r := 0; r < n; r++ {
			col[r] = v[r*n+idx[j]]
		}
		// 固定符號：絕對值最大的分量為正（可重現）
		big := 0
		for r := range col {
			if math.Abs(col[r]) > math.Abs(col[big]) {
				big = r
			}
		}
		if col[big] < 0 {
			for r := range col {
				col[r] = -col[r]
			}
		}
		out[j] = col
	}
	return out
}

// BuildLowRank 拆解 w（V×D，每個值都必須是 f16 可表示的有限值）。
func BuildLowRank(w []float32, V, D int, opt LowRankOptions) (*LowRank, error) {
	if opt.K == 0 {
		opt.K = 64
	}
	if opt.HotRho == 0 {
		opt.HotRho = 0.5
	}
	if opt.Sweeps == 0 {
		opt.Sweeps = 30
	}
	K := opt.K
	if V <= 0 || D <= 0 || K <= 0 || K > D || len(w) != V*D {
		return nil, fmt.Errorf("lowrank: bad shape V=%d D=%d K=%d len=%d", V, D, K, len(w))
	}
	lr := &LowRank{V: V, D: D, K: K}
	full := make([]uint16, V*D)
	for i, x := range w {
		h, ok := f16Near(float64(x))
		if !ok || f16ToF64(h) != float64(x) {
			return nil, fmt.Errorf("lowrank: value %d (row %d col %d) is not a finite f16", i, i/D, i%D)
		}
		full[i] = h
	}
	// 基底綁定：完整 f16 表的 SHA-256／CRC32（小端）
	raw := make([]byte, 2*len(full))
	for i, h := range full {
		binary.LittleEndian.PutUint16(raw[2*i:], h)
	}
	lr.BaseSHA, lr.BaseCRC = sha256.Sum256(raw), crc32.ChecksumIEEE(raw)

	// μ̂：逐欄平均，存 f32（之後一律用儲存值）
	mu := make([]float64, D)
	for v := 0; v < V; v++ {
		for j := 0; j < D; j++ {
			mu[j] += float64(w[v*D+j])
		}
	}
	lr.Mu = make([]float32, D)
	for j := range mu {
		lr.Mu[j] = float32(mu[j] / float64(V))
		mu[j] = float64(lr.Mu[j])
	}
	// 共變異矩陣 C = Σ (ŵ−μ̂)(ŵ−μ̂)ᵀ → 前 K 個主方向
	cov := make([]float64, D*D)
	x := make([]float64, D)
	for v := 0; v < V; v++ {
		for j := 0; j < D; j++ {
			x[j] = float64(w[v*D+j]) - mu[j]
		}
		for i := 0; i < D; i++ {
			xi, row := x[i], cov[i*D:]
			for j := i; j < D; j++ {
				row[j] += xi * x[j]
			}
		}
	}
	for i := 0; i < D; i++ {
		for j := 0; j < i; j++ {
			cov[i*D+j] = cov[j*D+i]
		}
	}
	top := jacobiTop(cov, D, K, opt.Sweeps)
	lr.Q = make([]float32, K*D)
	q := make([]float64, K*D)
	for k := 0; k < K; k++ {
		for j := 0; j < D; j++ {
			lr.Q[k*D+j] = float32(top[k][j])
			q[k*D+j] = float64(lr.Q[k*D+j])
		}
	}
	var fsq, msq float64
	for _, e := range q {
		fsq += e * e
	}
	for _, e := range mu {
		msq += e * e
	}
	up := 1 + lrMargin
	lr.F, lr.M = f32Up(math.Sqrt(fsq)*up), f32Up(math.Sqrt(msq)*up)
	F := float64(lr.F)

	gammaR := gamma(K + 2)  // 殘差每個分量：K 個乘加＋2 個加減
	gammaT := gamma(D + 2)  // Q̂ᵀr 每個分量
	c := make([]float64, K) // 係數（f16 取整後的值）
	r := make([]float64, D)
	var wmax, cmax float64
	lr.RowMap = make([]uint32, V)
	for v := 0; v < V; v++ {
		var wn float64
		for j := 0; j < D; j++ {
			e := float64(w[v*D+j])
			x[j] = e - mu[j]
			wn += e * e
		}
		wn = math.Sqrt(wn) * up
		if wn > wmax {
			wmax = wn
		}
		cn := 0.0
		coef := make([]uint16, K)
		okc := true
		for k := 0; k < K; k++ {
			s := 0.0
			for j := 0; j < D; j++ {
				s += q[k*D+j] * x[j]
			}
			h, ok := f16Near(s)
			if !ok {
				okc = false
				break
			}
			coef[k], c[k] = h, f16ToF64(h)
			cn += c[k] * c[k]
		}
		// 殘差（實際儲存值）與其求值誤差的範數界
		var rn, evSq float64
		hot := !okc
		if okc {
			for j := 0; j < D; j++ {
				s := float64(w[v*D+j]) - mu[j]
				ab := math.Abs(float64(w[v*D+j])) + math.Abs(mu[j])
				for k := 0; k < K; k++ {
					s -= q[k*D+j] * c[k]
					ab += math.Abs(q[k*D+j] * c[k])
				}
				r[j] = s
				rn += s * s
				evSq += ab * ab
			}
			er := gammaR * math.Sqrt(evSq)   // ‖r − r^d‖ 的上界
			rho := (math.Sqrt(rn) + er) * up // ρ_v
			var tsq, tev float64             // Q̂ᵀr^d 的範數與求值誤差
			for k := 0; k < K; k++ {
				s, ab := 0.0, 0.0
				for j := 0; j < D; j++ {
					s += q[k*D+j] * r[j]
					ab += math.Abs(q[k*D+j] * r[j])
				}
				tsq += s * s
				tev += ab * ab
			}
			tau := (math.Sqrt(tsq) + gammaT*math.Sqrt(tev) + F*er) * up
			rh, ok1 := f16Up(rho)
			th, ok2 := f16Up(tau)
			if !ok1 || !ok2 || f16ToF64(rh) >= opt.HotRho {
				hot = true
			} else {
				lr.Coef = append(lr.Coef, coef...)
				lr.Rho = append(lr.Rho, rh)
				lr.Tau = append(lr.Tau, th)
				if cn = math.Sqrt(cn) * up; cn > cmax {
					cmax = cn
				}
			}
		}
		if hot {
			lr.RowMap[v] = uint32(len(lr.Hot) / D)
			lr.Hot = append(lr.Hot, full[v*D:(v+1)*D]...)
		} else {
			lr.RowMap[v] = 1<<31 | uint32(len(lr.Cold)/D)
			lr.Cold = append(lr.Cold, full[v*D:(v+1)*D]...)
		}
	}
	lr.Cmax, lr.Wmax = f32Up(cmax), f32Up(wmax)
	return lr, nil
}

// NCold、NHot 回傳冷列與熱列數。
func (lr *LowRank) NCold() int { return len(lr.Cold) / lr.D }
func (lr *LowRank) NHot() int  { return len(lr.Hot) / lr.D }

// Row 還原第 v 列的 f16 位元（熱或冷）。
func (lr *LowRank) Row(v int) []uint16 {
	m := lr.RowMap[v]
	if m>>31 != 0 {
		i := int(m & 0x7fffffff)
		return lr.Cold[i*lr.D : (i+1)*lr.D]
	}
	return lr.Hot[int(m)*lr.D : (int(m)+1)*lr.D]
}

// LRTAB 版面（lowrank-format.md）：槽 528＝LRTAB（dtype 7，shape [1][位元組數]，不含冷列），槽 529＝COLD（dtype 8，[nCold][D]，冷尾段）。
const (
	lrtabHdr       = 256
	lrChunkRows    = 8 // 冷列每 8 列（D=512 時 8 KiB）一個 SHA-256：讀一列只讀並驗一塊
	lrtabSections  = 8
	lrtabVersion   = 1
	lrSecMu        = 0
	lrSecQ         = 1
	lrSecCoef      = 2
	lrSecRho       = 3
	lrSecTau       = 4
	lrSecRowMap    = 5
	lrSecChunkHash = 6
	lrSecHot       = 7
)

func lrAlign(n int) int { return (n + 63) &^ 63 }

// ColdBytes 是 COLD 張量的資料（冷列 f16、小端）。
func (lr *LowRank) ColdBytes() []byte { return halfLE(lr.Cold) }

func halfLE(v []uint16) []byte {
	b := make([]byte, 2*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint16(b[2*i:], x)
	}
	return b
}

// MarshalLRTAB 寫出 LRTAB 張量（熱段，進整份 SHA）。冷列的分塊雜湊表在裡面。
func (lr *LowRank) MarshalLRTAB() []byte {
	D, K := lr.D, lr.K
	nCold := lr.NCold()
	nChunks := (nCold + lrChunkRows - 1) / lrChunkRows
	cold := lr.ColdBytes()
	sizes := [lrtabSections]int{4 * D, 4 * K * D, 2 * nCold * K, 2 * nCold, 2 * nCold, 4 * lr.V, 32 * nChunks, 2 * lr.NHot() * D}
	offs := [lrtabSections]int{}
	pos := lrtabHdr
	for i, s := range sizes {
		offs[i] = pos
		pos = lrAlign(pos + s)
	}
	b := make([]byte, pos)
	le := binary.LittleEndian
	copy(b, "QLR1")
	le.PutUint32(b[8:], lrtabVersion)
	le.PutUint32(b[12:], uint32(lr.V))
	le.PutUint32(b[16:], uint32(D))
	le.PutUint32(b[20:], uint32(K))
	le.PutUint32(b[24:], uint32(lr.NHot()))
	le.PutUint32(b[28:], uint32(nCold))
	le.PutUint32(b[32:], lrChunkRows)
	for i, f := range []float32{lr.M, lr.F, lr.Cmax, lr.Wmax} {
		le.PutUint32(b[40+4*i:], math.Float32bits(f))
	}
	copy(b[56:], lr.BaseSHA[:])
	le.PutUint32(b[88:], lr.BaseCRC)
	for i := range sizes {
		le.PutUint64(b[96+16*i:], uint64(offs[i]))
		le.PutUint64(b[96+16*i+8:], uint64(sizes[i]))
	}
	for j, x := range lr.Mu {
		le.PutUint32(b[offs[lrSecMu]+4*j:], math.Float32bits(x))
	}
	for j, x := range lr.Q {
		le.PutUint32(b[offs[lrSecQ]+4*j:], math.Float32bits(x))
	}
	copy(b[offs[lrSecCoef]:], halfLE(lr.Coef))
	copy(b[offs[lrSecRho]:], halfLE(lr.Rho))
	copy(b[offs[lrSecTau]:], halfLE(lr.Tau))
	for v, m := range lr.RowMap {
		le.PutUint32(b[offs[lrSecRowMap]+4*v:], m)
	}
	rowBytes := 2 * D
	for c := 0; c < nChunks; c++ {
		end := (c + 1) * lrChunkRows * rowBytes
		if end > len(cold) {
			end = len(cold)
		}
		s := sha256.Sum256(cold[c*lrChunkRows*rowBytes : end])
		copy(b[offs[lrSecChunkHash]+32*c:], s[:])
	}
	copy(b[offs[lrSecHot]:], halfLE(lr.Hot))
	return b
}
