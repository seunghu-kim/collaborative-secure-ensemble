package common

import (
	"math/big"

	"github.com/seunghu-kim/snu-mghe/mkckks"
)

// ExactScales are the scales of the NN3 circuit (server.CSPServer with first-term accumulators) computed from
// public data only: the CKKS profile (Q primes, Delta) and the circuit. Freshly encoded operands (client input,
// owner weights, CSP masks) are at Delta and at the top level. Rescale follows mkckks (divide by successive
// primes while scale/q >= Delta/2). Chain (bias adds marked *):
//
//	conv1 = input x weight -> rescale                       * b1 at S[0]
//	square1 -> conv2 = x weight -> rescale                  * b2 at S[1]
//	conv2 mask -> square2 -> fc1 = x weight -> rescale      * b3 at S[2]
//	fc1 mask -> square3 -> fc2 = x weight -> mask           * b4 at S[3] (= output, owner sum, aggregation)
//
// Meta reproduces the float64 metadata; T is the same chain in exact rational arithmetic with the actual primes,
// continuing after every bias add from the exact scale (the bias is encoded at T).
type ExactScales struct {
	Meta     [4]float64
	T        [4]*big.Float
	Stages   map[string]float64 // float64 metadata of every hooked stage (diagnostics)
	OutLevel int
}

// ComputeExactScales: see ExactScales.
func ComputeExactScales(params mkckks.Parameters) ExactScales {
	qs := params.RingQ().Modulus
	delta := params.Scale()
	bf := func(x float64) *big.Float { return new(big.Float).SetPrec(HighPrecBits).SetFloat64(x) }
	mul := func(a, b *big.Float) *big.Float { return new(big.Float).SetPrec(HighPrecBits).Mul(a, b) }
	type st struct {
		s float64
		t *big.Float
		l int
	}
	resc := func(s float64, t *big.Float, lvl int) st {
		t = new(big.Float).SetPrec(HighPrecBits).Set(t)
		for lvl > 0 && s/float64(qs[lvl]) >= delta/2 {
			s /= float64(qs[lvl])
			t.Quo(t, bf(float64(qs[lvl])))
			lvl--
		}
		return st{s, t, lvl}
	}
	D := bf(delta)
	sq := func(a st) st { return resc(a.s*a.s, mul(a.t, a.t), a.l) }
	byD := func(a st) st { return resc(a.s*delta, mul(a.t, D), a.l) }
	c1 := resc(delta*delta, mul(D, D), params.MaxLevel())
	s1 := sq(c1)
	c2 := byD(s1)
	m2 := byD(c2)
	s2 := sq(m2)
	f1 := byD(s2)
	m3 := byD(f1)
	s3 := sq(m3)
	f2 := byD(s3)
	f2m := byD(f2)
	return ExactScales{
		Meta: [4]float64{c1.s, c2.s, f1.s, f2m.s},
		T:    [4]*big.Float{c1.t, c2.t, f1.t, f2m.t},
		Stages: map[string]float64{"conv1_lin": c1.s, "conv1": c1.s, "square1": s1.s, "conv2_lin": c2.s, "conv2_bias": c2.s,
			"conv2": m2.s, "square2": s2.s, "fc1_lin": f1.s, "fc1_bias": f1.s, "fc1": m3.s, "square3": s3.s,
			"fc2_lin": f2.s, "fc2_masked": f2m.s, "fc2": f2m.s, "eval": f2m.s, "aggregated": f2m.s},
		OutLevel: f2m.l,
	}
}
