package exactlr

import (
	"math"
	"math/big"

	"secure-ensemble/pkg/logistic"
)

// Model is one owner's logistic-regression model over the full feature vector (zeros on features a vertical
// owner does not hold).
type Model struct {
	Weights   []float64 `json:"weights"`
	Intercept []float64 `json:"intercept"`
}

func bf(x float64) *big.Float { return new(big.Float).SetPrec(Prec).SetFloat64(x) }

// slotsOf returns the packed vector of a feature-major matrix as 256-bit floats over all slots.
func slotsOf(m [][]float64, cfg logistic.BatchConfig, slots int) []*big.Float {
	v := logistic.CreateBatchedMatrix(m, cfg)
	out := make([]*big.Float, slots)
	for i := range out {
		out[i] = bf(0)
		if i < len(v) {
			out[i].SetFloat64(real(v[i]))
		}
	}
	return out
}

// linearRef replays Evaluator.Linear slot-wise: product, rotate-and-sum (left rotations), intercept.
func linearRef(cfg logistic.BatchConfig, slots int, x [][]float64, m Model) []*big.Float {
	xs := slotsOf(x, cfg, slots)
	wv, bv := ModelSlots(cfg, m.Weights, m.Intercept[0])
	r := make([]*big.Float, slots)
	for i := range r {
		w := bf(0)
		if i < len(wv) {
			w.SetFloat64(real(wv[i]))
		}
		r[i] = new(big.Float).SetPrec(Prec).Mul(w, xs[i])
	}
	for j := bitsLen(cfg.FeaturePad) - 2; j >= 0; j-- {
		k := (1 << j) * cfg.SamplePad
		n := make([]*big.Float, slots)
		for i := range n {
			n[i] = new(big.Float).SetPrec(Prec).Add(r[i], r[(i+k)%slots])
		}
		r = n
	}
	for i := range r {
		if i < len(bv) {
			r[i].Add(r[i], bf(real(bv[i])))
		}
	}
	return r
}

func polyRef(z *big.Float, s float64, mult *big.Float) *big.Float {
	u := new(big.Float).SetPrec(Prec).Quo(z, bf(s))
	acc, pw := bf(0), bf(1)
	for _, c := range Coefs {
		if c != 0 {
			acc.Add(acc, new(big.Float).SetPrec(Prec).Mul(bf(c), pw))
		}
		pw = new(big.Float).SetPrec(Prec).Mul(pw, u)
	}
	return acc.Mul(acc, mult)
}

// Reference is the exact (256-bit) plaintext value of the encrypted circuit in every slot: "soft" =
// (1/n) sum_i p(z_i/s), "logit" = p(sum_i z_i / s). x is feature-major (logistic.LoadTestData).
func Reference(cfg logistic.BatchConfig, slots int, x [][]float64, models []Model, voting string, s float64) []*big.Float {
	zs := make([][]*big.Float, len(models))
	for i, m := range models {
		zs[i] = linearRef(cfg, slots, x, m)
	}
	out := make([]*big.Float, slots)
	n := bf(float64(len(models)))
	for k := range out {
		if voting == "soft" {
			acc := bf(0)
			for i := range models {
				acc.Add(acc, polyRef(zs[i][k], s, new(big.Float).SetPrec(Prec).Quo(bf(1), n)))
			}
			out[k] = acc
		} else {
			sum := bf(0)
			for i := range models {
				sum.Add(sum, zs[i][k])
			}
			out[k] = polyRef(sum, s, bf(1))
		}
	}
	return out
}

// PlainOriginal is the original float64 rule of the Table 3 plaintext ensemble (sigmoid, not the polynomial):
// soft: mean_i sigmoid(z_i) >= 0.5; logit: sigmoid(sum_i z_i) >= 0.5. Returns scores and predictions per sample.
func PlainOriginal(x [][]float64, models []Model, voting string, samples int) ([]float64, []int) {
	sc, pr := make([]float64, samples), make([]int, samples)
	for s := 0; s < samples; s++ {
		sum, mean := 0.0, 0.0
		for _, m := range models {
			z := m.Intercept[0]
			for f := range m.Weights {
				z += m.Weights[f] * x[f][s]
			}
			sum += z
			mean += 1 / (1 + math.Exp(-z))
		}
		mean /= float64(len(models))
		if voting == "soft" {
			sc[s] = mean
		} else {
			sc[s] = 1 / (1 + math.Exp(-sum))
		}
		if sc[s] >= 0.5 {
			pr[s] = 1
		}
	}
	return sc, pr
}
