package qsel

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"testing"
)

func lrTestTable(V, D, rank int, noise float64, seed int64) []float32 {
	rng := rand.New(rand.NewSource(seed))
	basis := make([]float64, rank*D)
	for i := range basis {
		basis[i] = rng.NormFloat64()
	}
	mu := make([]float64, D)
	for j := range mu {
		mu[j] = rng.NormFloat64()
	}
	w := make([]float32, V*D)
	for v := 0; v < V; v++ {
		// 一部分列幾乎沒有低秩結構（噪音大）：會變熱列
		nz := noise
		if v%3 == 0 {
			nz = 3
		}
		co := make([]float64, rank)
		for k := range co {
			co[k] = rng.NormFloat64()
		}
		for j := 0; j < D; j++ {
			s := mu[j] + nz*rng.NormFloat64()
			for k := 0; k < rank; k++ {
				s += co[k] * basis[k*D+j]
			}
			h, _ := f16Near(s)
			w[v*D+j] = float32(f16ToF64(h))
		}
	}
	return w
}

func TestF16UpIsLeastUpperBound(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	for i := 0; i < 20000; i++ {
		x := math.Exp(rng.Float64()*30 - 20)
		h, ok := f16Up(x)
		if !ok {
			t.Fatalf("%g overflowed", x)
		}
		if f16ToF64(h) < x {
			t.Fatalf("f16Up(%g)=%g is below", x, f16ToF64(h))
		}
		if h > 0 && f16ToF64(h-1) >= x {
			t.Fatalf("f16Up(%g)=%g is not the least", x, f16ToF64(h))
		}
	}
	if _, ok := f16Up(65504.5); ok {
		t.Fatal("overflow must be reported")
	}
}

func TestLowRankBounds(t *testing.T) {
	const V, D, K = 300, 32, 4
	w := lrTestTable(V, D, K, 0.02, 7)
	lr, err := BuildLowRank(w, V, D, LowRankOptions{K: K, HotRho: 3})
	if err != nil {
		t.Fatal(err)
	}
	if lr.NCold() == 0 || lr.NHot() == 0 || lr.NCold()+lr.NHot() != V {
		t.Fatalf("expected both hot and cold rows, got %d hot %d cold", lr.NHot(), lr.NCold())
	}
	// 還原：每列的 f16 位元與輸入逐位元相同
	for v := 0; v < V; v++ {
		for j, h := range lr.Row(v) {
			if f16ToF64(h) != float64(w[v*D+j]) {
				t.Fatalf("row %d col %d changed", v, j)
			}
		}
	}
	// 全域常數是上界
	var wmax float64
	for v := 0; v < V; v++ {
		s := 0.0
		for j := 0; j < D; j++ {
			s += float64(w[v*D+j]) * float64(w[v*D+j])
		}
		wmax = math.Max(wmax, math.Sqrt(s))
	}
	if float64(lr.Wmax) < wmax {
		t.Fatalf("Wmax %g < true max %g", lr.Wmax, wmax)
	}
	// 殘差界：|h·r_v| ≤ ‖h⊥‖ρ_v + ‖q‖τ_v，對隨機 h 與每個冷列（用儲存值、float64 算）
	rng := rand.New(rand.NewSource(3))
	worst := 0.0
	for trial := 0; trial < 200; trial++ {
		h := make([]float64, D)
		for j := range h {
			h[j] = rng.NormFloat64() * math.Exp(rng.NormFloat64())
		}
		q := make([]float64, K)
		for k := 0; k < K; k++ {
			for j := 0; j < D; j++ {
				q[k] += float64(lr.Q[k*D+j]) * h[j]
			}
		}
		hp := append([]float64(nil), h...)
		var qn, hpn float64
		for k := 0; k < K; k++ {
			qn += q[k] * q[k]
			for j := 0; j < D; j++ {
				hp[j] -= float64(lr.Q[k*D+j]) * q[k]
			}
		}
		for _, e := range hp {
			hpn += e * e
		}
		qn, hpn = math.Sqrt(qn), math.Sqrt(hpn)
		for c := 0; c < lr.NCold(); c++ {
			var rv []float64 = make([]float64, D)
			for j := 0; j < D; j++ {
				s := f16ToF64(lr.Cold[c*D+j]) - float64(lr.Mu[j])
				for k := 0; k < K; k++ {
					s -= float64(lr.Q[k*D+j]) * f16ToF64(lr.Coef[c*K+k])
				}
				rv[j] = s
			}
			var dot float64
			for j := 0; j < D; j++ {
				dot += h[j] * rv[j]
			}
			bound := hpn*f16ToF64(lr.Rho[c]) + qn*f16ToF64(lr.Tau[c])
			if math.Abs(dot) > bound {
				t.Fatalf("cold %d trial %d: |h·r|=%g > bound %g", c, trial, math.Abs(dot), bound)
			}
			if bound > 0 {
				worst = math.Max(worst, math.Abs(dot)/bound)
			}
		}
	}
	if worst < 0.05 {
		t.Fatalf("bound is vacuous: tightest ratio %g", worst)
	}
	// ρ、τ 本身是實際殘差範數的上界（不是低估）
	for c := 0; c < lr.NCold(); c++ {
		var rn float64
		for j := 0; j < D; j++ {
			s := f16ToF64(lr.Cold[c*D+j]) - float64(lr.Mu[j])
			for k := 0; k < K; k++ {
				s -= float64(lr.Q[k*D+j]) * f16ToF64(lr.Coef[c*K+k])
			}
			rn += s * s
		}
		if f16ToF64(lr.Rho[c]) < math.Sqrt(rn) {
			t.Fatalf("cold %d: rho below true residual norm", c)
		}
		var tn float64
		for k := 0; k < K; k++ {
			s := 0.0
			for j := 0; j < D; j++ {
				r := f16ToF64(lr.Cold[c*D+j]) - float64(lr.Mu[j])
				for kk := 0; kk < K; kk++ {
					r -= float64(lr.Q[kk*D+j]) * f16ToF64(lr.Coef[c*K+kk])
				}
				s += float64(lr.Q[k*D+j]) * r
			}
			tn += s * s
		}
		if f16ToF64(lr.Tau[c]) < math.Sqrt(tn) {
			t.Fatalf("cold %d: tau %g below true ‖Qᵀr‖ %g", c, f16ToF64(lr.Tau[c]), math.Sqrt(tn))
		}
	}
}

func TestLowRankDeterministic(t *testing.T) {
	const V, D, K = 90, 16, 3
	w := lrTestTable(V, D, K, 0.01, 11)
	a, err := BuildLowRank(w, V, D, LowRankOptions{K: K})
	if err != nil {
		t.Fatal(err)
	}
	b, _ := BuildLowRank(w, V, D, LowRankOptions{K: K})
	if a.BaseSHA != b.BaseSHA || len(a.Cold) != len(b.Cold) || a.Wmax != b.Wmax || a.F != b.F {
		t.Fatal("not deterministic")
	}
	for i := range a.Q {
		if a.Q[i] != b.Q[i] {
			t.Fatal("Q differs between runs")
		}
	}
}

func TestLowRankRejectsNonF16(t *testing.T) {
	w := make([]float32, 4*8)
	w[5] = 0.1 // 不是 f16 可精確表示
	if _, err := BuildLowRank(w, 4, 8, LowRankOptions{K: 2}); err == nil {
		t.Fatal("non-f16 input accepted")
	}
	w[5] = float32(math.Inf(1))
	if _, err := BuildLowRank(w, 4, 8, LowRankOptions{K: 2}); err == nil {
		t.Fatal("Inf accepted")
	}
}

// TestLowRankFixture 把一份小表的 LRTAB／COLD 與對照資料寫到 $QSEL_LR_FIXTURE，給 C 測試（qsel_lowrank_test.c）讀。
func TestLowRankFixture(t *testing.T) {
	dir := os.Getenv("QSEL_LR_FIXTURE")
	if dir == "" {
		t.Skip("QSEL_LR_FIXTURE not set")
	}
	const V, D, K, N = 700, 64, 8, 40
	w := lrTestTable(V, D, K, 0.02, 21)
	lr, err := BuildLowRank(w, V, D, LowRankOptions{K: K, HotRho: 3})
	if err != nil {
		t.Fatal(err)
	}
	if lr.NCold() < 100 || lr.NHot() < 100 {
		t.Fatalf("fixture needs both kinds: %d hot %d cold", lr.NHot(), lr.NCold())
	}
	rng := rand.New(rand.NewSource(5))
	h := make([]byte, 4*N*D)
	for i := 0; i < N*D; i++ {
		v := float32(rng.NormFloat64() * math.Exp(rng.NormFloat64()))
		binary.LittleEndian.PutUint32(h[4*i:], math.Float32bits(v))
	}
	bias := make([]byte, 4*V)
	for i := 0; i < V; i++ {
		binary.LittleEndian.PutUint32(bias[4*i:], math.Float32bits(float32(rng.NormFloat64()*3)))
	}
	full := make([]uint16, V*D)
	for i, x := range w {
		full[i], _ = f16Near(float64(x))
	}
	files := map[string][]byte{
		"lrtab.bin": lr.MarshalLRTAB(), "cold.bin": lr.ColdBytes(), "h.f32": h, "bias.f32": bias, "wfull.f16": halfLE(full),
		"meta.txt": []byte(fmt.Sprintf("%d %d %d %d %d %d\n", V, D, K, lr.NHot(), lr.NCold(), N)),
	}
	for name, b := range files {
		if err := os.WriteFile(filepath.Join(dir, name), b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
}
