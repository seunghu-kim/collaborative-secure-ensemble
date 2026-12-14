// Package exactlr is the high-precision CKKS path of the logistic-regression ensemble (profile LR-N15-D90).
//
// Same model, preprocessing, packing (logistic.BatchConfig), per-dataset scalings, degree-15 logistic polynomial,
// soft voting (mean of p(z_i/s_soft)) and logit soft voting (p(sum_i z_i / s_logit)) and decision rule (> 0.5) as
// the legacy runner profile; what changes is the arithmetic, so that the output carries an exact public scale and
// owner flooding of sigma^2 = q 2^(2 kappa + 2 b) leaves enough precision:
//
//   - CKKS: N = 2^15, Q = one 61-bit prime + 15 primes of 45 bits, P = two 61-bit primes (log2 QP ~ 858), output
//     scale Delta_out = 2^90 (exactly), output level 2.
//   - Client input x and owner weights w are encoded with a 256-bit encoder at 2^75; the intercept at 2^150; the
//     linear score z = sum_f w_f x_f + b is therefore at the exact scale 2^150 (no rescale).
//   - Every constant multiplication is a multiplication by an integer K followed by an exact division by k
//     chosen primes (DivRoundByLastModulusMany). The scale after each step is tracked as an exact rational from
//     public data only (the primes, K, s); polynomial coefficients enter through K = round(c T_target prod q / T),
//     so all terms that are added have the same exact scale up to |c u^i| T / prod q < 1 coefficient unit.
//   - p(u) = sum_j q_j(u) G_j, q_j of degree <= 3 (baby steps u, u^2, u^3), giants 1, u^4, u^8, u^12; the target
//     scale of every q_j is chosen so that q_j G_j lands at exactly Delta_out at the output level.
//
// Levels (from the top level L = 15): z at 15; u = z/s at 12; u^2 10; u^3, u^4 8; u^8 6; u^12 4; q_j 6; output 2.
package exactlr

import (
	"fmt"
	"math"
	"math/big"

	"secure-ensemble/pkg/logistic"

	"github.com/ldsec/lattigo/v2/ckks"
	"github.com/ldsec/lattigo/v2/ring"
	"github.com/ldsec/lattigo/v2/rlwe"
	"github.com/seunghu-kim/snu-mghe/mkckks"
	"github.com/seunghu-kim/snu-mghe/mkrlwe"
)

const (
	Profile     = "LR-N15-D90"
	LogInScale  = 75 // client input and owner weights
	LogOutScale = 90 // exact public output scale
	Prec        = 256
	levelsUsed  = 13 // z (top) -> output
)

// Coefs is the degree-15 logistic polynomial of pkg/activation.EvalLogistic (unchanged).
var Coefs = []float64{
	5.0000000000e-01, 2.4250510146e-01, 1.3290526344e-14, -1.5524259607e-02,
	-7.7605063158e-16, 7.8715742808e-04, 1.2932654458e-17, -2.4803847179e-05,
	0, 4.7027883543e-07, 0, -5.2000211423e-09, 0, 3.0802408045e-11, 0, -7.5384645302e-14,
}

// Params returns the LR-N15-D90 parameters for a packing configuration (rotations as the runner profile).
func Params(cfg logistic.BatchConfig, rotations []int) (mkckks.Parameters, error) {
	logSlots := int(math.Round(math.Log2(float64(cfg.FeaturePad * cfg.SamplePad))))
	n2 := 1 << 16
	p61 := ring.GenerateNTTPrimesP(61, n2, 3)
	q := append([]uint64{p61[2]}, ring.GenerateNTTPrimesQ(45, n2, 15)...)
	lit := ckks.ParametersLiteral{LogN: 15, LogSlots: logSlots, Q: q, P: p61[:2], Scale: math.Exp2(LogOutScale),
		Sigma: rlwe.DefaultSigma}
	p, err := ckks.NewParametersFromLiteral(lit)
	if err != nil {
		return mkckks.Parameters{}, err
	}
	mk := mkckks.NewParameters(p)
	for _, r := range rotations {
		mk.AddCRS(r)
	}
	return mk, nil
}

// OutLevel is the level of the soft / logit output ciphertext.
func OutLevel(p mkckks.Parameters) int { return p.MaxLevel() - levelsUsed }

func rat(x float64) *big.Rat     { return new(big.Rat).SetFloat64(x) }
func pow2(e int) *big.Rat        { return new(big.Rat).SetInt(new(big.Int).Lsh(big.NewInt(1), uint(e))) }
func ratInt(x *big.Int) *big.Rat { return new(big.Rat).SetInt(x) }
func mulR(a, b *big.Rat) *big.Rat {
	return new(big.Rat).Mul(a, b)
}
func quoR(a, b *big.Rat) *big.Rat { return new(big.Rat).Quo(a, b) }

func roundRat(r *big.Rat) *big.Int {
	// round half away from zero
	num, den := new(big.Int).Set(r.Num()), r.Denom()
	twice := new(big.Int).Lsh(num, 1)
	neg := twice.Sign() < 0
	twice.Abs(twice)
	twice.Add(twice, den)
	q := new(big.Int).Quo(twice, new(big.Int).Lsh(den, 1))
	if neg {
		q.Neg(q)
	}
	return q
}

// prodQ returns q_{level-k+1} * ... * q_level.
func prodQ(p mkckks.Parameters, level, k int) *big.Int {
	r := big.NewInt(1)
	for i := level; i > level-k; i-- {
		r.Mul(r, new(big.Int).SetUint64(p.RingQ().Modulus[i]))
	}
	return r
}

// EncodeBig encodes real values (one per slot; missing slots 0) at an exact power-of-two scale and level with the
// 256-bit encoder, coefficient domain (as mkckks).
func EncodeBig(p mkckks.Parameters, vals []complex128, logScale, level int) *ckks.Plaintext {
	cp, _ := ckks.NewParameters(p.Parameters.Parameters, p.LogSlots(), p.Scale())
	enc := ckks.NewEncoderBigComplex(cp, Prec)
	pt := ckks.NewPlaintext(cp, level, math.Exp2(float64(logScale)))
	bv := make([]*ring.Complex, p.Slots())
	for i := range bv {
		v := complex(0, 0)
		if i < len(vals) {
			v = vals[i]
		}
		bv[i] = ring.NewComplex(ring.NewFloat(real(v), Prec), ring.NewFloat(imag(v), Prec))
	}
	enc.Encode(pt, bv, p.LogSlots())
	pt.Value.IsNTT = false
	return pt
}

// EncryptBig encodes with EncodeBig at the top level and encrypts under pk.
func EncryptBig(p mkckks.Parameters, enc *mkckks.Encryptor, vals []complex128, logScale int, pk *mkrlwe.PublicKey) *mkckks.Ciphertext {
	pt := EncodeBig(p, vals, logScale, p.MaxLevel())
	ids := mkrlwe.NewIDSet()
	ids.Add(pk.ID)
	ct := mkckks.NewCiphertext(p, ids, p.MaxLevel(), pt.Scale)
	enc.EncryptPtxt(pt, pk, ct)
	return ct
}

// ModelSlots returns the packed weight and intercept vectors of an owner model (layout of dataowner.EnrollModel).
func ModelSlots(cfg logistic.BatchConfig, weights []float64, intercept float64) (w, b []complex128) {
	w = logistic.CreateBatchedMatrix(logistic.CreateWeightMatrix(weights, cfg.SampleCount), cfg)
	im := make([][]float64, cfg.FeatureDim)
	for k := range im {
		im[k] = make([]float64, cfg.SampleCount)
		for l := range im[k] {
			im[k][l] = intercept
		}
	}
	return w, logistic.CreateBatchedMatrix(im, cfg)
}

// Evaluator runs the exact circuit; owners' and client's keys in the CSP's key sets.
type Evaluator struct {
	P    mkckks.Parameters
	Eval *mkckks.Evaluator
	Rlk  *mkrlwe.RelinearizationKeySet
	Rtk  *mkrlwe.RotationKeySet
	Cfg  logistic.BatchConfig
	pool *ring.Poly
}

func NewEvaluator(p mkckks.Parameters, eval *mkckks.Evaluator, rlk *mkrlwe.RelinearizationKeySet,
	rtk *mkrlwe.RotationKeySet, cfg logistic.BatchConfig) *Evaluator {
	return &Evaluator{P: p, Eval: eval, Rlk: rlk, Rtk: rtk, Cfg: cfg, pool: p.RingQ().NewPoly()}
}

// val is a ciphertext with its exact scale.
type val struct {
	ct *mkckks.Ciphertext
	T  *big.Rat
}

func (e *Evaluator) lvl(v val) int { return v.ct.Level() }

// truncate returns a copy of ct reduced to level l (drops RNS rows; scale unchanged).
func (e *Evaluator) truncate(ct *mkckks.Ciphertext, l int) *mkckks.Ciphertext {
	out := ct.CopyNew()
	if out.Level() > l {
		for _, p := range out.Value {
			p.Coeffs = p.Coeffs[:l+1]
		}
	}
	return out
}

// mulIntDrop multiplies by the integer K and divides by the last k primes: phase -> round(K phase / prod q).
func (e *Evaluator) mulIntDrop(ct *mkckks.Ciphertext, K *big.Int, k int) *mkckks.Ciphertext {
	rq := e.P.RingQ()
	l := ct.Level()
	out := ct.CopyNew()
	for _, p := range out.Value {
		rq.MulScalarBigintLvl(l, p, K, p)
		if k > 0 {
			rq.DivRoundByLastModulusManyLvl(l, k, p, e.pool, p)
			p.Coeffs = p.Coeffs[:l+1-k]
		}
	}
	return out
}

// mulNoRescale is MulRelinNew without its automatic Rescale: mkckks rescales the product while label/q >=
// Delta/2; operands are passed as shallow wrappers with label 1 so that no prime is dropped (all divisions here are
// explicit and exact-scale tracked). The result's label is the product of the true labels.
func (e *Evaluator) mulNoRescale(a, b *mkckks.Ciphertext) *mkckks.Ciphertext {
	r := e.Eval.MulRelinNew(&mkckks.Ciphertext{Ciphertext: a.Ciphertext, Scale: 1},
		&mkckks.Ciphertext{Ciphertext: b.Ciphertext, Scale: 1}, e.Rlk)
	if r.Level() != a.Level() || r.Level() != b.Level() {
		panic(fmt.Sprintf("exactlr: product at level %d from %d, %d", r.Level(), a.Level(), b.Level()))
	}
	r.Scale = a.Scale * b.Scale
	return r
}

// mulCt multiplies two ciphertexts at their common level, relinearizes and divides by the last k primes.
func (e *Evaluator) mulCt(a, b val, k int) val {
	l := e.lvl(a)
	if e.lvl(b) < l {
		l = e.lvl(b)
	}
	x, y := e.truncate(a.ct, l), e.truncate(b.ct, l)
	r := e.mulNoRescale(x, y)
	T := mulR(a.T, b.T)
	if k > 0 {
		T = quoR(T, ratInt(prodQ(e.P, l, k)))
		rq := e.P.RingQ()
		for _, p := range r.Value {
			rq.DivRoundByLastModulusManyLvl(l, k, p, e.pool, p)
			p.Coeffs = p.Coeffs[:l+1-k]
		}
	}
	f, _ := T.Float64()
	r.Scale = f
	return val{r, T}
}

// addConst adds the integer v to the constant coefficient of the c0 component (= v / T in every slot).
func (e *Evaluator) addConst(ct *mkckks.Ciphertext, v *big.Int) {
	rq := e.P.RingQ()
	p := ct.Value["0"]
	t := new(big.Int)
	for i := 0; i <= ct.Level(); i++ {
		qi := rq.Modulus[i]
		t.Mod(v, new(big.Int).SetUint64(qi))
		p.Coeffs[i][0] = (p.Coeffs[i][0] + t.Uint64()) % qi
	}
}

// combine returns sum_i coef_i * basis_i + c0 at exact scale T and level l (basis at levels >= l).
func (e *Evaluator) combine(basis []val, coefs []float64, c0 float64, mult *big.Rat, T *big.Rat, l int) (*mkckks.Ciphertext, error) {
	var acc *mkckks.Ciphertext
	for i, b := range basis {
		if coefs[i] == 0 {
			continue
		}
		k := e.lvl(b) - l
		if k < 1 {
			return nil, fmt.Errorf("exactlr: basis %d at level %d, target %d", i+1, e.lvl(b), l)
		}
		// K = c * mult * T * prod q / T_b
		K := roundRat(quoR(mulR(mulR(mulR(rat(coefs[i]), mult), T), ratInt(prodQ(e.P, e.lvl(b), k))), b.T))
		t := e.mulIntDrop(b.ct, K, k)
		t.Scale, _ = T.Float64()
		if acc == nil {
			acc = t
		} else {
			acc = e.Eval.AddNew(acc, t)
		}
	}
	if acc == nil {
		return nil, nil
	}
	if c0 != 0 {
		e.addConst(acc, roundRat(mulR(mulR(rat(c0), mult), T)))
	}
	return acc, nil
}

// Logistic evaluates mult * p(z / s) for z at exact scale Tz (level >= 13 above the bottom); result at the exact
// scale 2^90 and level OutLevel.
func (e *Evaluator) Logistic(z *mkckks.Ciphertext, Tz *big.Rat, s float64, mult *big.Rat) (*mkckks.Ciphertext, error) {
	L := z.Level()
	if L < levelsUsed {
		return nil, fmt.Errorf("exactlr: input at level %d, need %d", L, levelsUsed)
	}
	out := L - levelsUsed
	Dout := pow2(LogOutScale)
	// u = z / s: K0 = round(2^90 prod / (Tz s)); exact T0 = s Tz K0 / prod (no rounding error enters the value)
	P3 := ratInt(prodQ(e.P, L, 3))
	K0 := roundRat(quoR(mulR(Dout, P3), mulR(Tz, rat(s))))
	u := val{e.mulIntDrop(z, K0, 3), quoR(mulR(mulR(rat(s), Tz), ratInt(K0)), P3)}
	u.ct.Scale, _ = u.T.Float64()
	u2 := e.mulCt(u, u, 2)
	u3 := e.mulCt(u2, u, 2)
	u4 := e.mulCt(u2, u2, 2)
	u8 := e.mulCt(u4, u4, 2)
	u12 := e.mulCt(u8, u4, 2)
	basis := []val{u, u2, u3}
	lq := e.lvl(u3) - 2
	giants := []val{{}, u4, u8, u12}
	var res *mkckks.Ciphertext
	for j := 3; j >= 0; j-- {
		c := Coefs[4*j : 4*j+4]
		var term *mkckks.Ciphertext
		if j == 0 {
			t, err := e.combine(basis, c[1:], c[0], mult, Dout, out)
			if err != nil {
				return nil, err
			}
			if t == nil { // constant only
				t = e.truncate(u.ct, out)
				for _, p := range t.Value {
					for i := range p.Coeffs {
						for k := range p.Coeffs[i] {
							p.Coeffs[i][k] = 0
						}
					}
				}
				e.addConst(t, roundRat(mulR(mulR(rat(c[0]), mult), Dout)))
			}
			term = t
		} else {
			G := giants[j]
			pl := lq
			if e.lvl(G) < pl {
				pl = e.lvl(G)
			}
			k := pl - out
			// T_q such that T_q T_G / prod(k primes at pl) = 2^90
			Tq := quoR(mulR(Dout, ratInt(prodQ(e.P, pl, k))), G.T)
			q, err := e.combine(basis, c[1:], c[0], mult, Tq, lq)
			if err != nil {
				return nil, err
			}
			if q == nil {
				if c[0] == 0 {
					continue
				}
				return nil, fmt.Errorf("exactlr: giant %d with a constant-only baby polynomial is not supported", j)
			}
			pr := e.mulCt(val{q, Tq}, G, k)
			if pr.T.Cmp(Dout) != 0 || pr.ct.Level() != out {
				return nil, fmt.Errorf("exactlr: giant %d lands at scale %s level %d", j, pr.T.FloatString(6), pr.ct.Level())
			}
			term = pr.ct
		}
		if res == nil {
			res = term
		} else {
			res = e.Eval.AddNew(res, term)
		}
	}
	res.Scale = math.Exp2(LogOutScale)
	return res, nil
}

// Linear returns z = sum_f w_f x_f + b (rotations of the runner) at the exact scale 2^150, top level.
func (e *Evaluator) Linear(encW, encB, x *mkckks.Ciphertext) *mkckks.Ciphertext {
	r := e.mulNoRescale(encW, x)
	for j := bitsLen(e.Cfg.FeaturePad) - 2; j >= 0; j-- {
		r = e.Eval.AddNew(r, e.Eval.RotateNew(r, (1<<j)*e.Cfg.SamplePad, e.Rtk))
	}
	return e.Eval.AddNew(r, encB)
}

func bitsLen(x int) int {
	n := 0
	for x > 0 {
		n++
		x >>= 1
	}
	return n
}

// LinearScale is the exact scale of Linear's output.
func LinearScale() *big.Rat { return pow2(2 * LogInScale) }

// Soft: (1/n) sum_i p(z_i / s); Logit: p(sum_i z_i / s). zs: per-owner linear scores (Linear).
func (e *Evaluator) Soft(zs []*mkckks.Ciphertext, s float64) (*mkckks.Ciphertext, error) {
	mult := new(big.Rat).SetFrac64(1, int64(len(zs)))
	var acc *mkckks.Ciphertext
	for _, z := range zs {
		p, err := e.Logistic(z, LinearScale(), s, mult)
		if err != nil {
			return nil, err
		}
		if acc == nil {
			acc = p
		} else {
			acc = e.Eval.AddNew(acc, p)
		}
	}
	acc.Scale = math.Exp2(LogOutScale)
	return acc, nil
}

func (e *Evaluator) Logit(zs []*mkckks.Ciphertext, s float64) (*mkckks.Ciphertext, error) {
	sum := zs[0]
	for _, z := range zs[1:] {
		sum = e.Eval.AddNew(sum, z)
	}
	return e.Logistic(sum, LinearScale(), s, big.NewRat(1, 1))
}
