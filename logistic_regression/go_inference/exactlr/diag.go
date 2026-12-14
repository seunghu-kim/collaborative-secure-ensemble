package exactlr

// Validation diagnostics (secret keys; never on the protocol path). For an evaluated output ciphertext ct at level l
// and the exact public output scale 2^90, with m the 256-bit encoding of the Reference message over ALL slots:
//
//	e_eval = [phase under all keys (owners + client)](ct) - m                      (before masking and flooding)
//	eps_i  = phase_C(r_i0, r_i1),  (r_i0, r_i1) = the Enc(pk_C, 0) owner i adds (EncryptShareForClient, d_i
//	         subtracted again)
//	e_out  = phase_C(Aggregate(ct, {(d_i + r_i0, r_i1)})) - m  with d_i = c_i s_i exactly (no flooding, phi = 0),
//	         measured directly; the identity e_out = e_eval + sum_i eps_i is checked coefficient by coefficient.
//
// Coefficients are taken mod Q_l, centered, out of NTT / Montgomery form (mkckks keeps ciphertexts in the
// coefficient domain; the secret key is NTT+Montgomery and is used as such); norms are l2 over all N coefficients.

import (
	"fmt"
	"math"
	"math/big"

	"secure-ensemble/pkg/encshare"
	"secure-ensemble/pkg/serialization"

	"github.com/ldsec/lattigo/v2/ckks"
	"github.com/ldsec/lattigo/v2/ring"
	"github.com/seunghu-kim/snu-mghe/mkckks"
	"github.com/seunghu-kim/snu-mghe/mkrlwe"
)

// Centered returns the centered representatives mod Q_level of the coefficients of p (coefficient domain).
func Centered(rq *ring.Ring, level int, p *ring.Poly) []*big.Int {
	Q := big.NewInt(1)
	for i := 0; i <= level; i++ {
		Q.Mul(Q, new(big.Int).SetUint64(rq.Modulus[i]))
	}
	half := new(big.Int).Rsh(Q, 1)
	crt := make([]*big.Int, level+1)
	for i := 0; i <= level; i++ {
		qi := new(big.Int).SetUint64(rq.Modulus[i])
		Qi := new(big.Int).Quo(Q, qi)
		inv := new(big.Int).ModInverse(new(big.Int).Mod(Qi, qi), qi)
		crt[i] = inv.Mul(inv, Qi)
	}
	out := make([]*big.Int, rq.N)
	term := new(big.Int)
	for j := range out {
		acc := new(big.Int)
		for i := 0; i <= level; i++ {
			term.SetUint64(p.Coeffs[i][j] % rq.Modulus[i])
			term.Mul(term, crt[i])
			acc.Add(acc, term)
		}
		acc.Mod(acc, Q)
		if acc.Cmp(half) > 0 {
			acc.Sub(acc, Q)
		}
		out[j] = acc
	}
	return out
}

// RefPoly encodes the reference slot values at the exact output scale 2^90 and level (256-bit encoder), centered.
func RefPoly(p mkckks.Parameters, ref []*big.Float, level int) []*big.Int {
	cp, _ := ckks.NewParameters(p.Parameters.Parameters, p.LogSlots(), p.Scale())
	enc := ckks.NewEncoderBigComplex(cp, Prec)
	pt := ckks.NewPlaintext(cp, level, math.Exp2(LogOutScale))
	bv := make([]*ring.Complex, p.Slots())
	for i := range bv {
		bv[i] = ring.NewComplex(new(big.Float).SetPrec(Prec).Set(ref[i]), new(big.Float).SetPrec(Prec))
	}
	enc.Encode(pt, bv, p.LogSlots())
	return Centered(p.RingQ(), level, pt.Value)
}

func sub(a, b []*big.Int) []*big.Int {
	o := make([]*big.Int, len(a))
	for i := range a {
		o[i] = new(big.Int).Sub(a[i], b[i])
	}
	return o
}

// L2Log2 is log2 of the l2 norm of an integer vector.
func L2Log2(v []*big.Int) float64 {
	s := new(big.Int)
	for _, x := range v {
		s.Add(s, new(big.Int).Mul(x, x))
	}
	f, _ := new(big.Float).SetInt(s).Float64()
	return math.Log2(f) / 2
}

// LinfLog2 is log2 of the max-abs entry.
func LinfLog2(v []*big.Int) float64 {
	m := new(big.Int)
	for _, x := range v {
		if a := new(big.Int).Abs(x); a.Cmp(m) > 0 {
			m = a
		}
	}
	f, _ := new(big.Float).SetInt(m).Float64()
	return math.Log2(f)
}

func phase(p mkckks.Parameters, ct *mkckks.Ciphertext, sks ...*mkrlwe.SecretKey) []*big.Int {
	set := mkrlwe.NewSecretKeySet()
	for _, sk := range sks {
		set.AddSecretKey(sk)
	}
	return Centered(p.RingQ(), ct.Level(), mkckks.NewDecryptor(p).DecryptToPtxt(ct, set))
}

// ErrorReport is the result of one diagnostic evaluation.
type ErrorReport struct {
	Level           int       `json:"out_level"`
	LogQl           float64   `json:"log2_Q_level"`
	EEvalL2Log2     float64   `json:"e_eval_l2_log2"`
	EEvalLinfLog2   float64   `json:"e_eval_linf_log2"`
	EpsL2Log2       []float64 `json:"eps_i_l2_log2"`
	EOutL2Log2      float64   `json:"e_out_l2_log2"` // = log2 B_obs candidate of this run
	EOutLinfLog2    float64   `json:"e_out_linf_log2"`
	IdentityOK      bool      `json:"e_out_eq_e_eval_plus_sum_eps"`
	MsgLinfLog2     float64   `json:"message_linf_log2"`
	MaxSlotErrEval  float64   `json:"max_used_slot_abs_err_eval"`
	ClientMaskLevel int       `json:"client_mask_level"`
}

// Measure computes e_eval, eps_i and e_out for ct (see the package comment of this file). sks: owners' keys in owner
// order; skC/pkC: client.
func Measure(p mkckks.Parameters, ct *mkckks.Ciphertext, ref []*big.Float, sks []*mkrlwe.SecretKey,
	skC *mkrlwe.SecretKey, pkC *mkrlwe.PublicKey, usedSlots []int) (ErrorReport, error) {
	l := ct.Level()
	rq := p.RingQ()
	var r ErrorReport
	r.Level = l
	for i := 0; i <= l; i++ {
		r.LogQl += math.Log2(float64(rq.Modulus[i]))
	}
	m := RefPoly(p, ref, l)
	r.MsgLinfLog2 = LinfLog2(m)
	all := append([]*mkrlwe.SecretKey{skC}, sks...)
	eEval := sub(phase(p, ct, all...), m)
	r.EEvalL2Log2, r.EEvalLinfLog2 = L2Log2(eEval), LinfLog2(eEval)
	set := mkrlwe.NewSecretKeySet()
	for _, sk := range all {
		set.AddSecretKey(sk)
	}
	v := mkckks.NewDecryptor(p).Decrypt(ct, set).Value
	for _, s := range usedSlots {
		f, _ := ref[s].Float64()
		r.MaxSlotErrEval = math.Max(r.MaxSlotErrEval, math.Abs(real(v[s])-f))
	}
	sumEps := make([]*big.Int, rq.N)
	for j := range sumEps {
		sumEps[j] = new(big.Int)
	}
	dec := mkckks.NewDecryptor(p)
	resp := map[string]encshare.Response{}
	for _, sk := range sks {
		// d_i = c_i s_i exactly (phi = 0)
		d := rq.NewPolyLvl(l)
		rq.NTTLvl(l, ct.Value[sk.ID], d)
		rq.MulCoeffsMontgomeryLvl(l, d, sk.Value.Q, d)
		rq.InvNTTLvl(l, d, d)
		dc := rq.NewPolyLvl(l)
		ring.CopyValuesLvl(l, d, dc)
		sh, err := dec.EncryptShareForClient(ct, d, pkC)
		if err != nil {
			return r, err
		}
		r.ClientMaskLevel = sh.H0.Level()
		ids := mkrlwe.NewIDSet()
		ids.Add(skC.ID)
		z := mkckks.NewCiphertext(p, ids, l, ct.Scale)
		rq.SubLvl(l, sh.H0, dc, z.Value["0"])
		ring.CopyValuesLvl(l, sh.H1, z.Value[skC.ID])
		eps := phase(p, z, skC)
		r.EpsL2Log2 = append(r.EpsL2Log2, L2Log2(eps))
		for j := range sumEps {
			sumEps[j].Add(sumEps[j], eps[j])
		}
		b0, _ := serialization.SerializePoly(sh.H0)
		b1, _ := serialization.SerializePoly(sh.H1)
		resp[sk.ID] = encshare.Response{H0: b0, H1: b1}
	}
	agg, err := encshare.Aggregate(p, ct, resp, skC.ID)
	if err != nil {
		return r, fmt.Errorf("aggregate: %v", err)
	}
	eOut := sub(phase(p, agg, skC), m)
	r.EOutL2Log2, r.EOutLinfLog2 = L2Log2(eOut), LinfLog2(eOut)
	r.IdentityOK = true
	for j := range eOut {
		if new(big.Int).Add(eEval[j], sumEps[j]).Cmp(eOut[j]) != 0 {
			r.IdentityOK = false
			break
		}
	}
	return r, nil
}

// FloodingFromBobs is the rule b = ceil(log2 B_obs) + 1, sigma^2 = q 2^(2 kappa + 2 b), q = 200, kappa = 40.
func FloodingFromBobs(maxLog2Bobs float64) (b int, sigma2 *big.Int) {
	b = int(math.Ceil(maxLog2Bobs)) + 1
	sigma2 = new(big.Int).Lsh(big.NewInt(200), uint(80+2*b))
	return
}
