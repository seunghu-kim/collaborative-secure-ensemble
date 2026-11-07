package mnist_ensemble

// R1-3 follow-up v2, Section 6: limited scale/flooding feasibility on the REAL
// MNIST pipeline. TEST-ONLY candidate parameters; setupParameters() untouched.
//
// Run with: FLOOD_SCALE=1 go test -run TestMNISTFloodingScale -v -timeout 0
//
// Also reports, from the client's own decryption (ground-truth harness), how
// many of the 8192 slots other than the 10 score slots carry non-negligible
// values (information the client receives beyond the 10 scores).

import (
	"fmt"
	"math"
	"math/big"
	"os"
	"reflect"
	"runtime"
	"strings"
	"testing"
	"time"
	"unsafe"

	"cnn/mnist/go_inference/client"

	"github.com/seunghu-kim/snu-mghe/mkckks"
	"github.com/seunghu-kim/snu-mghe/mkrlwe"
	"github.com/ldsec/lattigo/v2/ckks"
	"github.com/ldsec/lattigo/v2/ring"
	"github.com/ldsec/lattigo/v2/rlwe"
)

func mnistRotations() []int {
	return []int{1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32,
		34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62, 64,
		128, 256, 512, 1024, 2048, 4096}
}

func mnistCandidateParams(t *testing.T, name string) mkckks.Parameters {
	if name == "MNIST-runner" {
		return setupParameters()
	}
	if name != "MNIST-N15-D60" {
		t.Fatalf("unknown %s", name)
	}
	// N = 2^15, LogSlots = 13 (sparse packing keeps the 8192-slot layout),
	// same depth (1 base + 6 rescale primes), Delta = 2^60, 2 special primes.
	n2 := 1 << 16
	p61 := ring.GenerateNTTPrimesP(61, n2, 3)
	lit := ckks.ParametersLiteral{LogN: 15, LogSlots: 13,
		Q: append([]uint64{p61[2]}, ring.GenerateNTTPrimesQ(60, n2, 6)...), P: p61[:2], Scale: 1 << 60, Sigma: rlwe.DefaultSigma}
	p, err := ckks.NewParametersFromLiteral(lit)
	if err != nil {
		t.Fatal(err)
	}
	mk := mkckks.NewParameters(p)
	for _, rot := range mnistRotations() {
		mk.AddCRS(rot)
	}
	return mk
}

func describeMNISTParams(p mkckks.Parameters) string {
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

// ground-truth harness only
func mnistClientSK(cl interface{}) *mkrlwe.SecretKey {
	v := reflect.ValueOf(cl).Elem().FieldByName("sk")
	return reflect.NewAt(v.Type(), unsafe.Pointer(v.UnsafeAddr())).Elem().Interface().(*mkrlwe.SecretKey)
}

func mnistPhase(p mkckks.Parameters, ct *mkckks.Ciphertext, sk *mkrlwe.SecretKey) *ring.Poly {
	skSet := mkrlwe.NewSecretKeySet()
	skSet.AddSecretKey(sk)
	return mkckks.NewDecryptor(p).DecryptToPtxt(ct, skSet)
}

func mnistDecryptAll(p mkckks.Parameters, ct *mkckks.Ciphertext, sk *mkrlwe.SecretKey) []complex128 {
	skSet := mkrlwe.NewSecretKeySet()
	skSet.AddSecretKey(sk)
	return mkckks.NewDecryptor(p).Decrypt(ct, skSet).Value
}

func mnistPhaseDiff(p mkckks.Parameters, level int, a, b *ring.Poly) (float64, float64) {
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
			term.SetUint64((a.Coeffs[i][j]%qi + qi - b.Coeffs[i][j]%qi) % qi)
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
	l := func(x float64) float64 {
		if x == 0 {
			return math.Inf(-1)
		}
		return math.Log2(x)
	}
	return l(maxv), l(math.Sqrt(sum / float64(ringQ.N)))
}

func TestMNISTFloodingScale(t *testing.T) {
	if os.Getenv("FLOOD_SCALE") != "1" {
		t.Skip("set FLOOD_SCALE=1")
	}
	const nSamples = 8
	config := ExperimentConfig{NumDataOwners: 2, NumTestSamples: nSamples, Distribution: "balanced"}
	var models []mnistModel
	for i := 0; i < config.NumDataOwners; i++ {
		w1, b1, w2, b2, err := loadModelParams(config, i)
		if err != nil {
			t.Fatal(err)
		}
		models = append(models, mnistModel{w1, w2, b1, b2})
	}
	loader, _ := client.NewClient("loader", setupParameters(), "127.0.0.1:1")
	var inputs [][]float64
	var labels []int
	for i := 0; i < nSamples; i++ {
		x, y, err := loader.LoadTestData(i)
		if err != nil {
			t.Fatal(err)
		}
		inputs, labels = append(inputs, x), append(labels, y)
	}
	plain := make([][]float64, nSamples)
	maxAbs, minMargin := 0.0, math.Inf(1)
	for i, x := range inputs {
		plain[i] = plainScores(models, x)
		best, second := math.Inf(-1), math.Inf(-1)
		for _, v := range plain[i] {
			maxAbs = math.Max(maxAbs, math.Abs(v))
			if v > best {
				best, second = v, best
			} else if v > second {
				second = v
			}
		}
		minMargin = math.Min(minMargin, best-second)
	}
	pc := 0
	for i := range plain {
		if getPredictedClass(plain[i]) == labels[i] {
			pc++
		}
	}
	t.Logf("== MNIST n=2 balanced, %d samples: plaintext acc=%d/%d, max|score|=%.2f, min top1-top2 margin=%.3g",
		nSamples, pc, nSamples, maxAbs, minMargin)
	t.Logf("CSV,params,flooding,out_level,out_logscale,out_logQ,phase_diff_max_log2,phase_diff_rms_log2,max_err_log2,rms_err_log2,class_flips,acc,extra_slots_gt_1e-2,extra_slot_max_abs,runtime_s,go_sys_mib")

	plan := map[string][]mkrlwe.FloodingConfig{
		"MNIST-runner": {mkrlwe.LegacyFloodingConfig(), mkrlwe.LegacyFloodingConfig()},
		"MNIST-N15-D60": {mkrlwe.LegacyFloodingConfig(), mkrlwe.LegacyFloodingConfig(),
			mkrlwe.WideGaussianFloodingConfig(40, 6), mkrlwe.WideGaussianFloodingConfig(45, 6),
			mkrlwe.WideGaussianFloodingConfig(49, 6), mkrlwe.UniformFloodingConfig(55),
			mkrlwe.UniformFloodingConfig(61)},
	}
	for _, name := range []string{"MNIST-runner", "MNIST-N15-D60"} {
		mkParams := mnistCandidateParams(t, name)
		t.Logf("PARAMS %s: %s", name, describeMNISTParams(mkParams))
		var legacyPhase [2]*ring.Poly
		li := 0
		for _, cfg := range plan[name] {
			start := time.Now()
			r := runMNISTWithFlooding(t, config, mkParams, cfg, inputs)
			el := time.Since(start).Seconds()
			mx, rms, flips, correct, cnt := 0.0, 0.0, 0, 0, 0
			for i := range r.scores {
				for c := 0; c < 10; c++ {
					e := math.Abs(r.scores[i][c] - plain[i][c])
					mx = math.Max(mx, e)
					rms += e * e
					cnt++
				}
				if getPredictedClass(r.scores[i]) != getPredictedClass(plain[i]) {
					flips++
				}
				if getPredictedClass(r.scores[i]) == labels[i] {
					correct++
				}
			}
			rms = math.Sqrt(rms / float64(cnt))
			lvl, lsc, lq := -1, 0.0, 0.0
			pdMax, pdRms := math.NaN(), math.NaN()
			extra, extraMax := -1, math.NaN()
			if r.ct != nil {
				lvl, lsc = r.ct.Level(), math.Log2(r.ct.Scale)
				for i := 0; i <= lvl; i++ {
					lq += math.Log2(float64(mkParams.RingQ().Modulus[i]))
				}
				sk := mnistClientSK(r.cl)
				if cfg.Distribution == mkrlwe.FloodingGaussianLegacy {
					if li < 2 {
						legacyPhase[li] = mnistPhase(mkParams, r.ct, sk)
						li++
						if li == 2 {
							pdMax, pdRms = mnistPhaseDiff(mkParams, lvl, legacyPhase[0], legacyPhase[1])
						}
					}
					// slots beyond the 10 scores, over all captured results
					extra, extraMax = 0, 0
					for _, ct := range r.cts {
						vals := mnistDecryptAll(mkParams, ct, sk)
						for j := 10; j < len(vals); j++ {
							a := math.Hypot(real(vals[j]), imag(vals[j]))
							if a > 1e-2 {
								extra++
							}
							extraMax = math.Max(extraMax, a)
						}
					}
				}
			}
			t.Logf("CSV,%s,%v,%d,%.1f,%.0f,%.1f,%.1f,%.1f,%.1f,%d,%d/%d,%d,%.3g,%.1f,%.0f",
				name, cfg, lvl, lsc, lq, pdMax, pdRms, math.Log2(mx), math.Log2(rms), flips, correct, nSamples,
				extra, extraMax, el, func() float64 { var m runtime.MemStats; runtime.ReadMemStats(&m); return float64(m.Sys) / (1 << 20) }())
		}
	}
}
