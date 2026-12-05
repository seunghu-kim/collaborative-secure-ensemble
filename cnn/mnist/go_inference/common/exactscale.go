package common

import (
	"math/big"

	"github.com/seunghu-kim/snu-mghe/mkckks"
)

// ExactScales are the scales of the NN1 circuit (as run by server.CSPServer) computed from public data only:
// the CKKS profile (Q primes, default scale Delta) and the circuit. Every operand that is freshly encoded
// (client input, CSP masks, owner weights) is at Delta and at the top level.
//
//	fc1 linear sum:  input x mask -> rescale; x fc1 weight -> rescale          => S_a (float64), T_a (exact)
//	fc1 + b1:        b1 encoded at T_a (meta S_a)                              => value at T_a
//	square, fc2:     square -> rescale; x mask -> rescale; x fc2 weight -> rescale => S_b, T_b
//	fc2 + b2:        b2 encoded at T_b (meta S_b); owner sum, encrypted-share aggregation keep it
//
// S_* reproduce the float64 metadata mkckks computes (Mul: s0*s1; Rescale: successive float64 divisions by
// q while scale/q >= Delta/2). T_* are the same chains in exact rational arithmetic (HighPrecBits) with the
// actual primes; after the fc1 bias add the exact chain continues from T_a.
type ExactScales struct {
	SA, SB     float64    // float64 metadata of the fc1 / fc2 linear sums
	TA, TB     *big.Float // exact scales of the fc1 / fc2 linear sums (and of the output)
	LevelA     int        // level of the fc1 linear sum
	OutLevel   int        // level of the fc2 output (= level the client receives)
	SquareMeta float64
}

// ComputeExactScales: see ExactScales.
func ComputeExactScales(params mkckks.Parameters) ExactScales {
	qs := params.RingQ().Modulus
	delta := params.Scale()
	bf := func(x float64) *big.Float { return new(big.Float).SetPrec(HighPrecBits).SetFloat64(x) }
	mul := func(a, b *big.Float) *big.Float { return new(big.Float).SetPrec(HighPrecBits).Mul(a, b) }
	// resc mirrors mkckks Evaluator.Rescale with minScale = Delta on (meta, exact) pairs.
	resc := func(s float64, t *big.Float, lvl int) (float64, *big.Float, int) {
		t = new(big.Float).SetPrec(HighPrecBits).Set(t)
		for lvl > 0 && s/float64(qs[lvl]) >= delta/2 {
			s /= float64(qs[lvl])
			t.Quo(t, bf(float64(qs[lvl])))
			lvl--
		}
		return s, t, lvl
	}
	D := bf(delta)
	L := params.MaxLevel()
	s1, t1, l1 := resc(delta*delta, mul(D, D), L) // input x mask
	sA, tA, lA := resc(delta*s1, mul(D, t1), l1)  // fc1 weight x rotated sums
	sSq, tSq, lS := resc(sA*sA, mul(tA, tA), lA)  // square (exact chain from T_a: the bias is at T_a)
	s2, t2, l2 := resc(sSq*delta, mul(tSq, D), lS)
	sB, tB, lB := resc(delta*s2, mul(D, t2), l2)
	return ExactScales{SA: sA, SB: sB, TA: tA, TB: tB, LevelA: lA, OutLevel: lB, SquareMeta: sSq}
}
