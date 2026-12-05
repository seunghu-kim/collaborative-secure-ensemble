package common

import (
	"math/big"

	"github.com/seunghu-kim/snu-mghe/mkckks"
)

// ExactScales are the scales of the NN2 circuit (server.CSPServer with first-term accumulators) computed from
// public data only: the CKKS profile (Q primes, Delta) and the circuit. Freshly encoded operands (client input,
// owner weights, CSP masks) are at Delta and at the top level; Rescale follows mkckks (successive primes while
// scale/q >= Delta/2). Chain (bias adds marked *):
//
//	conv = input x conv weight -> rescale                          * b_conv at Meta[0]
//	square1 -> fc1 = mask -> rescale; x fc1 weight -> rescale        * b1 at Meta[1]
//	square2 -> fc2 = mask -> rescale; x fc2 weight -> rescale        * b2 at Meta[2] (= output)
//
// Meta reproduces the float64 metadata; T is the same chain in exact rational arithmetic with the actual primes,
// continuing after every bias add from the exact scale (the bias is encoded at T).
type ExactScales struct {
	Meta     [3]float64
	T        [3]*big.Float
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
	c := resc(delta*delta, mul(D, D), params.MaxLevel())
	f1 := byD(byD(sq(c)))
	f2 := byD(byD(sq(f1)))
	return ExactScales{Meta: [3]float64{c.s, f1.s, f2.s}, T: [3]*big.Float{c.t, f1.t, f2.t}, OutLevel: f2.l}
}
