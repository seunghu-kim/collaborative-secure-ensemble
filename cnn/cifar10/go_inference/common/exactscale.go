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
	// NN3Res residual block (res = true): conv_a / conv_b bias scales, and the plaintext constant 1 that the skip
	// branch (square2 output) is multiplied by, encoded at SkipT (metadata SkipMeta) so that after the rescale the
	// skip branch is at exactly the scale of conv_b's output (ResT[1]).
	ResMeta  [2]float64
	ResT     [2]*big.Float
	SkipMeta float64
	SkipT    *big.Float
	// ResInLevel: levels of the conv_a and conv_b inputs; the owners encrypt the residual weights at these levels
	// (a ciphertext-ciphertext product is evaluated at the lower of the two levels, so the dropped primes are unused).
	ResInLevel [2]int
}

// ComputeExactScales: see ExactScales. res selects the NN3Res circuit (one residual block after square2).
func ComputeExactScales(params mkckks.Parameters, res bool) ExactScales {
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
	var es ExactScales
	stages := map[string]float64{"conv1_lin": c1.s, "conv1": c1.s, "square1": s1.s, "conv2_lin": c2.s, "conv2_bias": c2.s,
		"conv2": m2.s, "square2": s2.s}
	h := s2
	if res {
		ra := byD(s2)
		rs := sq(ra)
		rb := byD(rs)
		// skip: square2 output x (1 encoded at sigma) -> rescale must give exactly rb.t. With sigma ~ Delta the rescale
		// divides by the two primes at the skip's level (checked below against the metadata rule).
		ql := bf(float64(qs[s2.l]))
		ql1 := bf(float64(qs[s2.l-1]))
		sigT := new(big.Float).SetPrec(HighPrecBits).Quo(mul(mul(rb.t, ql), ql1), s2.t)
		sigM, _ := sigT.Float64()
		chk := resc(s2.s*sigM, mul(s2.t, sigT), s2.l)
		if chk.l != s2.l-2 {
			panic("NN3Res: skip-branch rescale does not drop exactly two primes")
		}
		es.ResMeta = [2]float64{ra.s, rb.s}
		es.ResT = [2]*big.Float{ra.t, rb.t}
		es.SkipMeta, es.SkipT = sigM, sigT
		es.ResInLevel = [2]int{s2.l, rs.l}
		stages["res_a"], stages["res_sq"], stages["res_b"], stages["res"] = ra.s, rs.s, rb.s, rb.s
		h = rb // sum at rb's scale and (lower) level
	}
	f1 := byD(h)
	m3 := byD(f1)
	s3 := sq(m3)
	f2 := byD(s3)
	f2m := byD(f2)
	for k, v := range map[string]float64{"fc1_lin": f1.s, "fc1_bias": f1.s, "fc1": m3.s, "square3": s3.s,
		"fc2_lin": f2.s, "fc2_masked": f2m.s, "fc2": f2m.s, "eval": f2m.s, "aggregated": f2m.s} {
		stages[k] = v
	}
	es.Meta = [4]float64{c1.s, c2.s, f1.s, f2m.s}
	es.T = [4]*big.Float{c1.t, c2.t, f1.t, f2m.t}
	es.Stages = stages
	es.OutLevel = f2m.l
	return es
}
