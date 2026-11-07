package experiments

// R1-3 follow-up v2, Section 6: limited scale/flooding feasibility on the REAL
// LR pipeline (gRPC CSP, owners, client). TEST-ONLY candidate parameter sets;
// production parameters (setupCryptoParams) are not modified.
//
// Run with: FLOOD_SCALE=1 go test -run TestLRFloodingScale -v -timeout 0
//
// Coefficient phase error: the client-key phase c0' + c_C*s_C of two runs
// with identical inputs/weights and fresh keys/randomness differs only by
// e^(1) - e^(2) (the encoded message is deterministic); we report that
// difference. Empirical, not a worst-case bound.

import (
	"encoding/json"
	"fmt"
	"math"
	"math/big"
	"math/bits"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"strings"
	"testing"
	"time"
	"unsafe"

	"github.com/seunghu-kim/snu-mghe/mkckks"
	"github.com/seunghu-kim/snu-mghe/mkrlwe"
	"github.com/ldsec/lattigo/v2/ckks"
	"github.com/ldsec/lattigo/v2/ring"
	"github.com/ldsec/lattigo/v2/rlwe"
)

func lrCandidateParams(t *testing.T, name string, config ExperimentConfig) mkckks.Parameters {
	if name == "LR-runner" {
		return setupCryptoParams(config)
	}
	logSlots := bits.Len(uint(config.BatchConfig.FeaturePad*config.BatchConfig.SamplePad)) - 1
	n2 := 1 << 16
	p61 := ring.GenerateNTTPrimesP(61, n2, 4)
	var lit ckks.ParametersLiteral
	switch name {
	case "LR-D50": // same depth (1 base + 8 rescale primes), Delta = 2^50
		base := ring.GenerateNTTPrimesP(60, n2, 1)
		lit = ckks.ParametersLiteral{LogN: 15, LogSlots: logSlots,
			Q: append(base, ring.GenerateNTTPrimesQ(50, n2, 8)...), P: p61[:3], Scale: 1 << 50, Sigma: rlwe.DefaultSigma}
	case "LR-D60": // same depth, Delta = 2^60
		lit = ckks.ParametersLiteral{LogN: 15, LogSlots: logSlots,
			Q: append([]uint64{p61[3]}, ring.GenerateNTTPrimesQ(60, n2, 8)...), P: p61[:3], Scale: 1 << 60, Sigma: rlwe.DefaultSigma}
	default:
		t.Fatalf("unknown %s", name)
	}
	p, err := ckks.NewParametersFromLiteral(lit)
	if err != nil {
		t.Fatalf("%s: %v", name, err)
	}
	mk := mkckks.NewParameters(p)
	for _, rot := range getRotations(config.BatchConfig) {
		mk.AddCRS(rot)
	}
	return mk
}

func describeParams(p mkckks.Parameters) string {
	q, pp := p.RingQ().Modulus, p.RingP().Modulus
	qs, ps := make([]string, len(q)), make([]string, len(pp))
	lq, lp := 0.0, 0.0
	for i, v := range q {
		qs[i] = fmt.Sprintf("%#x(%.2f)", v, math.Log2(float64(v)))
		lq += math.Log2(float64(v))
	}
	for i, v := range pp {
		ps[i] = fmt.Sprintf("%#x(%.2f)", v, math.Log2(float64(v)))
		lp += math.Log2(float64(v))
	}
	return fmt.Sprintf("logN=%d logSlots=%d logScale=%.0f logQ=%.1f logP=%.1f logQP=%.1f Q=[%s] P=[%s]",
		p.LogN(), p.LogSlots(), math.Log2(p.Scale()), lq, lp, lq+lp, strings.Join(qs, " "), strings.Join(ps, " "))
}

// clientSecretKey reads the client's own secret key (unexported field) for the
// ground-truth harness only. Never used by any protocol-side computation.
func clientSecretKey(cl interface{}) *mkrlwe.SecretKey {
	v := reflect.ValueOf(cl).Elem().FieldByName("sk")
	return reflect.NewAt(v.Type(), unsafe.Pointer(v.UnsafeAddr())).Elem().Interface().(*mkrlwe.SecretKey)
}

func clientPhase(p mkckks.Parameters, ct *mkckks.Ciphertext, sk *mkrlwe.SecretKey) *ring.Poly {
	skSet := mkrlwe.NewSecretKeySet()
	skSet.AddSecretKey(sk)
	return mkckks.NewDecryptor(p).DecryptToPtxt(ct, skSet)
}

// phaseDiffStats returns log2 of max and rms |centered(a-b)| over coefficients.
func phaseDiffStats(p mkckks.Parameters, level int, a, b *ring.Poly) (float64, float64) {
	ringQ := p.RingQ()
	Q := big.NewInt(1)
	for i := 0; i <= level; i++ {
		Q.Mul(Q, new(big.Int).SetUint64(ringQ.Modulus[i]))
	}
	half := new(big.Int).Rsh(Q, 1)
	crt := make([]*big.Int, level+1)
	for i := 0; i <= level; i++ {
		qi := new(big.Int).SetUint64(ringQ.Modulus[i])
		Qi := new(big.Int).Quo(Q, qi)
		inv := new(big.Int).ModInverse(new(big.Int).Mod(Qi, qi), qi)
		crt[i] = inv.Mul(inv, Qi)
	}
	maxv, sum := 0.0, 0.0
	acc, term := new(big.Int), new(big.Int)
	for j := 0; j < ringQ.N; j++ {
		acc.SetInt64(0)
		for i := 0; i <= level; i++ {
			qi := ringQ.Modulus[i]
			d := (a.Coeffs[i][j]%qi + qi - b.Coeffs[i][j]%qi) % qi
			term.SetUint64(d)
			term.Mul(term, crt[i])
			acc.Add(acc, term)
		}
		acc.Mod(acc, Q)
		if acc.Cmp(half) > 0 {
			acc.Sub(acc, Q)
		}
		f, _ := new(big.Float).SetInt(acc).Float64()
		f = math.Abs(f)
		maxv = math.Max(maxv, f)
		sum += f * f
	}
	return lg2(maxv), lg2(math.Sqrt(sum / float64(ringQ.N)))
}

func memSysMiB() float64 {
	var m runtime.MemStats
	runtime.ReadMemStats(&m)
	return float64(m.Sys) / (1 << 20)
}

func TestLRFloodingScale(t *testing.T) {
	if os.Getenv("FLOOD_SCALE") != "1" {
		t.Skip("set FLOOD_SCALE=1")
	}
	dataset, n := "heart_disease", 2
	config := ExperimentConfig{DataSet: dataset, PartyCount: n, Split: "horizontal", Imbalance: "balanced",
		BatchConfig: datasetConfigs[dataset], CSPAddress: "localhost:50051"}

	// plaintext reference: same models, inputs, polynomial and scalings as the CSP
	path := filepath.Join("data", dataset, config.Imbalance, config.Split, fmt.Sprintf("%s_%s_n%d_models.json", dataset, config.Split, n))
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var models []ModelParams
	if err := json.Unmarshal(raw, &models); err != nil {
		t.Fatal(err)
	}
	x, labels, err := loadTestData(config)
	if err != nil {
		t.Fatal(err)
	}
	S := config.BatchConfig.SampleCount
	sc := smokeScaling[dataset]
	pSoft, pLogit := make([]float64, S), make([]float64, S)
	for s := 0; s < S; s++ {
		sum := 0.0
		for _, m := range models {
			z := m.Intercept[0]
			for f := 0; f < config.BatchConfig.FeatureDim; f++ {
				z += m.Weights[f] * x[f][s]
			}
			pSoft[s] += evalPoly(logisticPolyCoefs, z/sc[0]) / float64(n)
			sum += z
		}
		pLogit[s] = evalPoly(logisticPolyCoefs, sum/sc[1])
	}
	minMargin := func(v []float64) float64 {
		m := math.Inf(1)
		for _, p := range v {
			m = math.Min(m, math.Abs(p-0.5))
		}
		return m
	}
	t.Logf("== LR %s n=%d, %d test samples (labels %d); plaintext min decision margin |p-0.5|: soft=%.3g logit=%.3g",
		dataset, n, S, len(labels), minMargin(pSoft), minMargin(pLogit))
	t.Logf("CSV,params,flooding,out_level,out_logscale,out_logQ,phase_diff_max_log2,phase_diff_rms_log2,soft_max_log2,soft_rms_log2,soft_flips,logit_max_log2,logit_rms_log2,logit_flips,nonfinite,runtime_s,go_sys_mib")

	cls := func(v float64) int {
		if v > 0.5 {
			return 1
		}
		return 0
	}
	stat := func(got, want []float64) (mx, rms float64, flips, nonfinite int) {
		for s := range got {
			e := math.Abs(got[s] - want[s])
			if math.IsNaN(e) || math.IsInf(e, 0) {
				nonfinite++
				continue
			}
			mx = math.Max(mx, e)
			rms += e * e
			if cls(got[s]) != cls(want[s]) {
				flips++
			}
		}
		return mx, math.Sqrt(rms / float64(len(got))), flips, nonfinite
	}

	plan := map[string][]mkrlwe.FloodingConfig{
		"LR-runner": {mkrlwe.LegacyFloodingConfig(), mkrlwe.LegacyFloodingConfig()},
		"LR-D50": {mkrlwe.LegacyFloodingConfig(), mkrlwe.LegacyFloodingConfig(),
			mkrlwe.WideGaussianFloodingConfig(30, 6), mkrlwe.WideGaussianFloodingConfig(35, 6),
			mkrlwe.WideGaussianFloodingConfig(40, 6), mkrlwe.WideGaussianFloodingConfig(45, 6)},
		"LR-D60": {mkrlwe.LegacyFloodingConfig(), mkrlwe.LegacyFloodingConfig(),
			mkrlwe.WideGaussianFloodingConfig(40, 6), mkrlwe.WideGaussianFloodingConfig(45, 6),
			mkrlwe.WideGaussianFloodingConfig(49, 6), mkrlwe.UniformFloodingConfig(52),
			mkrlwe.UniformFloodingConfig(56)},
	}
	for _, name := range []string{"LR-runner", "LR-D50", "LR-D60"} {
		mkParams := lrCandidateParams(t, name, config)
		t.Logf("PARAMS %s: %s", name, describeParams(mkParams))
		var legacyPhase [2]*ring.Poly
		legacyIdx := 0
		for _, cfg := range plan[name] {
			start := time.Now()
			r := runLRWithFlooding(t, config, mkParams, cfg)
			el := time.Since(start).Seconds()
			lvl, lsc, lq := -1, 0.0, 0.0
			pdMax, pdRms := math.NaN(), math.NaN()
			if r.ctSoft != nil {
				lvl, lsc = r.ctSoft.Level(), math.Log2(r.ctSoft.Scale)
				for i := 0; i <= lvl; i++ {
					lq += math.Log2(float64(mkParams.RingQ().Modulus[i]))
				}
				if cfg.Distribution == mkrlwe.FloodingGaussianLegacy && legacyIdx < 2 {
					legacyPhase[legacyIdx] = clientPhase(mkParams, r.ctSoft, clientSecretKey(r.cl))
					legacyIdx++
					if legacyIdx == 2 {
						pdMax, pdRms = phaseDiffStats(mkParams, lvl, legacyPhase[0], legacyPhase[1])
					}
				}
			}
			m1, r1, f1, nf1 := stat(r.soft, pSoft)
			m2, r2, f2, nf2 := stat(r.logit, pLogit)
			t.Logf("CSV,%s,%v,%d,%.2f,%.1f,%.1f,%.1f,%.1f,%.1f,%d,%.1f,%.1f,%d,%d,%.1f,%.0f",
				name, cfg, lvl, lsc, lq, pdMax, pdRms, lg2(m1), lg2(r1), f1, lg2(m2), lg2(r2), f2, nf1+nf2, el, memSysMiB())
		}
	}
}
