package main

// --mode layers: where does the pre-flooding evaluation error of NN1 arise?
//
// For one query, the CSP's diagnostic hooks hand over copies of the ciphertexts at
//   input (client), enroll/<owner>/{fc1w0..7, fc1b, fc2w, fc2b} (owner), and per owner
//   fc1_lin (before bias), fc1, square, fc2_lin (before bias), fc2, then eval (sum over owners).
// For each stage, at that ciphertext's ACTUAL level and scale:
//   e      = phase(ct; test keys) - Encode256(ideal stage output over all 8192 slots)   (centered, l_inf / l_2)
//   delta  = Decode256(e) / scale: slot error in message units (256-bit decode of the error polynomial)
//   pred   = error expected from the errors already present in the stage's INPUTS (observed deltas of the
//            operands propagated through the exact operation, incl. the scale ratio of additions done
//            without scale alignment)
//   fresh  = delta - pred (slot domain) and phase - Encode256(ideal + pred) (coefficient domain): what the
//            stage's own operations added (rescale rounding, key switching, mask encoding, ...).
// Additions are observed through the evaluator's AddLog (operand scales/levels).

import (
	"encoding/json"
	"fmt"
	"math"
	"math/big"
	"os"
	"path/filepath"
	"strings"
	"time"

	"cnn/mnist/go_inference/client"
	"cnn/mnist/go_inference/common"
	"cnn/mnist/go_inference/dataowner"
	"cnn/mnist/go_inference/server"
	"secure-ensemble/pkg/measure"

	"github.com/ldsec/lattigo/v2/ckks"
	"github.com/ldsec/lattigo/v2/ring"
	"github.com/seunghu-kim/snu-mghe/mkckks"
	"github.com/seunghu-kim/snu-mghe/mkrlwe"
)

// ---------------------------------------------------------------- float64 slot algebra (for small errors)
type fv []float64

func fz() fv { return make(fv, slots) }
func frot(a fv, k int) fv {
	o := fz()
	k = ((k % slots) + slots) % slots
	for i := range o {
		o[i] = a[(i+k)%slots]
	}
	return o
}
func fadd(a, b fv) fv {
	o := fz()
	for i := range o {
		o[i] = a[i] + b[i]
	}
	return o
}
func fmulv(a, b fv) fv {
	o := fz()
	for i := range o {
		o[i] = a[i] * b[i]
	}
	return o
}
func fscale(a fv, c float64) fv {
	o := fz()
	for i := range o {
		o[i] = a[i] * c
	}
	return o
}
func toF(v vec) fv {
	o := fz()
	for i := range o {
		o[i], _ = v[i].Float64()
	}
	return o
}

func fvecRots(pre []fv, is, np, stride int, repeated bool) fv {
	res := fz()
	for j := 0; j < stride/np; j++ {
		T := fz()
		for i := 0; i < np; i++ {
			var m []complex128
			if repeated {
				m = repeatedMask(1024, 64, np*j+i)
			} else {
				m = maskVec(np*j+i, 1024)
			}
			m = vrot(m, -is*stride-j*np)
			mf := fz()
			for t := range mf {
				mf[t] = real(m[t])
			}
			T = fadd(T, fmulv(pre[i], mf))
		}
		res = fadd(res, frot(T, is*stride+j*np))
	}
	return res
}

// bilinear maps of the two linear layers (no bias): L1(W, X), L2(W2, H)
func fL1(w [8]fv, x fv) fv {
	bs := []fv{frot(x, 0), frot(x, 1)}
	r := fz()
	for i := 0; i < 8; i++ {
		r = fadd(r, fmulv(w[i], fvecRots(bs, i, 2, 8, false)))
	}
	for i := 1; i <= 7; i++ {
		r = fadd(r, frot(r, slots/(1<<i)))
	}
	return r
}
func fL2(w fv, h fv) fv {
	bs := []fv{frot(h, 0), frot(h, 1), frot(h, 2), frot(h, 3)}
	o := fmulv(w, fvecRots(bs, 0, 4, 16, true))
	for i := 1; i <= 6; i++ {
		o = fadd(o, frot(o, 1024/(1<<i)))
	}
	return o
}

// ---------------------------------------------------------------- exact stage values (big)
type ownerStages struct {
	w1                           [8]vec
	b1, w2, b2                   vec
	fc1lin, fc1, sq, fc2lin, fc2 vec
}

func stagesBig(m modelParams, X vec) ownerStages {
	var st ownerStages
	st.w1, st.b1, st.w2, st.b2 = ownerVectors(m)
	bs := []vec{rot(X, 0), rot(X, 1)}
	r := newVec()
	for i := 0; i < 8; i++ {
		r = add(r, mul(st.w1[i], vecRots(bs, i, 2, 8, false)))
	}
	for i := 1; i <= 7; i++ {
		r = add(r, rot(r, slots/(1<<i)))
	}
	st.fc1lin = r
	st.fc1 = add(r, st.b1)
	st.sq = mul(st.fc1, st.fc1)
	bs2 := []vec{rot(st.sq, 0), rot(st.sq, 1), rot(st.sq, 2), rot(st.sq, 3)}
	o := mul(st.w2, vecRots(bs2, 0, 4, 16, true))
	for i := 1; i <= 6; i++ {
		o = add(o, rot(o, 1024/(1<<i)))
	}
	st.fc2lin = o
	st.fc2 = add(o, st.b2)
	return st
}

// ---------------------------------------------------------------- per-stage measurement
type stageRec struct {
	KeySet             int                `json:"keyset"`
	Index              int                `json:"index"`
	Stage              string             `json:"stage"`
	Owner              string             `json:"owner,omitempty"`
	Level              int                `json:"level"`
	ScaleLog2          float64            `json:"scale_log2"`
	ScaleExact         float64            `json:"scale_exact"`
	ScaleOverDelta     float64            `json:"scale_over_default_delta"`
	LogQl              float64            `json:"log2_Q_level"`
	KeyComponents      int                `json:"key_components"`
	E                  norms              `json:"e_coeff"`
	ELinfOverScaleLog2 float64            `json:"e_linf_over_scale_log2"`
	IdealMaxAbs        float64            `json:"ideal_max_abs_all_slots"`
	DeltaMax           float64            `json:"delta_slot_max_abs"`
	DeltaRMS           float64            `json:"delta_slot_rms"`
	DeltaImagMax       float64            `json:"delta_slot_imag_max_abs"`
	DeltaImagRMS       float64            `json:"delta_slot_imag_rms"`
	PredMax            *float64           `json:"pred_slot_max_abs,omitempty"`
	FreshMax           *float64           `json:"fresh_slot_max_abs,omitempty"`
	FreshRMS           *float64           `json:"fresh_slot_rms,omitempty"`
	FreshCoeff         *norms             `json:"fresh_coeff,omitempty"`
	ScaleMismatch      *float64           `json:"scale_mismatch_term_slot_max_abs,omitempty"`
	FitRelScale        *float64           `json:"fresh_fit_relative_scale_c,omitempty"`
	FitR2              *float64           `json:"fresh_fit_r2,omitempty"`
	DeltaFitRel        *float64           `json:"delta_fit_relative_scale_c,omitempty"`
	DeltaFitR2         *float64           `json:"delta_fit_r2,omitempty"`
	Adds               []addEvent         `json:"adds_with_unequal_scale_or_level,omitempty"`
	AddsTotal          int                `json:"adds_total,omitempty"`
	Extra              map[string]float64 `json:"extra,omitempty"`
	AccInit            string             `json:"acc_init,omitempty"`
	FC1Bias            string             `json:"fc1_bias,omitempty"`   // delta (encoded at Delta) | matched (encoded at S_a)
	ScaleMode          string             `json:"scale_mode,omitempty"` // meta | exact (--exact-scale)
	FC2Bias            string             `json:"fc2_bias,omitempty"`   // delta (encoded at Delta) | matched (encoded at S_b) // CSP accumulator start: legacy (Enc(0)) | first (first term)
}

type addEvent struct {
	ScaleA, ScaleB float64
	LevelA, LevelB int
	RatioMinus1    float64
	Count          int
}

// exactModes: "meta" (biases at the float64 metadata scales) and/or "exact" (biases at the exact rational scales,
// client decodes at the exact output scale); set from --exact-scale.
var exactModes = []string{"meta"}

// evalOnly (--eval-only): measure and record only the final owner-sum ("eval") ciphertext; the stage-wise and
// enrollment measurements are skipped (their records are not written).
var evalOnly bool

// releaseEvalKeys (--release-eval-keys): owners and client drop their own evaluation keys once sent.
var releaseEvalKeys bool

type recEncoder struct{ e *json.Encoder }

func (w recEncoder) Encode(v interface{}) error {
	if r, ok := v.(stageRec); ok && evalOnly && r.Stage != "eval" {
		return nil
	}
	return w.e.Encode(v)
}

// encodeRefAt: Encode256(y) at the exact rational scale T (values multiplied by T/meta, encoded at meta).
func encodeRefAt(cp ckks.Parameters, y vec, level int, meta float64, T *big.Float) *ring.Poly {
	f := new(big.Float).SetPrec(prec).Quo(T, new(big.Float).SetPrec(prec).SetFloat64(meta))
	z := make(vec, len(y))
	for i := range y {
		z[i] = new(big.Float).SetPrec(prec).Mul(y[i], f)
	}
	return encodeRef(cp, z, level, meta)
}

// measureAt: e against Encode256(ideal) at the exact scale T; stored in r.Extra (the e_coeff / delta fields of
// the record stay relative to the float64 metadata scale).
func (m *measurer) measureAt(ct *mkckks.Ciphertext, ideal vec, T *big.Float, r *stageRec) {
	if evalOnly && r.Stage != "eval" {
		return
	}
	l := ct.Level()
	ph := centered(m.ringQ, l, m.dc.DecryptToPtxt(ct, m.all))
	e := sub(ph, centered(m.ringQ, l, encodeRefAt(m.cp, ideal, l, ct.Scale, T)))
	n := normsOf(e, m.gap)
	d, _ := m.decodeErr(l, ct.Scale, e)
	c, r2 := fitRel(d, toF(ideal))
	if r.Extra == nil {
		r.Extra = map[string]float64{}
	}
	rel := new(big.Float).SetPrec(prec).Quo(T, new(big.Float).SetPrec(prec).SetFloat64(ct.Scale))
	rel.Sub(rel, big.NewFloat(1))
	rf, _ := rel.Float64()
	r.Extra["exactref_e_l2_log2"] = n.L2Log2
	r.Extra["exactref_e_linf_log2"] = n.LinfLog2
	r.Extra["exactref_delta_max"] = maxAbs(d)
	r.Extra["exactref_fit_c"] = c
	r.Extra["exactref_fit_r2"] = r2
	r.Extra["exact_scale_over_meta_minus1"] = rf
}

type measurer struct {
	params mkckks.Parameters
	cp     ckks.Parameters
	ringQ  *ring.Ring
	gap    int
	all    *mkrlwe.SecretKeySet
	dc     *mkckks.Decryptor
	enc    ckks.EncoderBigComplex
}

func (m *measurer) bigToPoly(level int, v []*big.Int) *ring.Poly {
	p := m.ringQ.NewPolyLvl(level)
	m.ringQ.SetCoefficientsBigintLvl(level, v, p)
	return p
}

// decodeErr returns Decode256(e)/scale (real parts), e given as centered big ints.
func (m *measurer) decodeErr(level int, scale float64, e []*big.Int) (fv, fv) {
	p := m.bigToPoly(level, e)
	m.ringQ.NTTLvl(level, p, p)
	pt := ckks.NewPlaintext(m.cp, level, scale)
	ring.CopyValuesLvl(level, p, pt.Value)
	vals := m.enc.Decode(pt, m.cp.LogSlots())
	o, im := fz(), fz()
	for i := range o {
		o[i], _ = vals[i].Real().Float64()
		im[i], _ = vals[i].Imag().Float64()
	}
	return o, im
}

func addF(ideal vec, d fv) vec {
	o := newVec()
	for i := range o {
		o[i].Add(ideal[i], new(big.Float).SetPrec(prec).SetFloat64(d[i]))
	}
	return o
}

func maxAbs(v fv) float64 {
	m := 0.0
	for _, x := range v {
		m = math.Max(m, math.Abs(x))
	}
	return m
}
func rms(v fv) float64 {
	s := 0.0
	for _, x := range v {
		s += x * x
	}
	return math.Sqrt(s / float64(len(v)))
}
func fsub(a, b fv) fv {
	o := fz()
	for i := range o {
		o[i] = a[i] - b[i]
	}
	return o
}
func pf(x float64) *float64 { return &x }

// fitRel: least-squares c in v ~ c*y and R^2 = 1 - |v - c y|^2 / |v|^2.
func fitRel(v, y fv) (float64, float64) {
	var vy, yy, vv float64
	for i := range v {
		vy += v[i] * y[i]
		yy += y[i] * y[i]
		vv += v[i] * v[i]
	}
	if yy == 0 || vv == 0 {
		return 0, 0
	}
	c := vy / yy
	res := 0.0
	for i := range v {
		d := v[i] - c*y[i]
		res += d * d
	}
	return c, 1 - res/vv
}

// measure: e, delta, and (if pred != nil) the fresh part. Returns delta.
func (m *measurer) measure(ct *mkckks.Ciphertext, ideal vec, pred fv, r *stageRec) fv {
	if evalOnly && r.Stage != "eval" {
		return fz()
	}
	l := ct.Level()
	ph := centered(m.ringQ, l, m.dc.DecryptToPtxt(ct, m.all))
	ref := centered(m.ringQ, l, encodeRef(m.cp, ideal, l, ct.Scale))
	e := sub(ph, ref)
	d, dIm := m.decodeErr(l, ct.Scale, e)
	Q := 0.0
	for i := 0; i <= l; i++ {
		Q += math.Log2(float64(m.ringQ.Modulus[i]))
	}
	r.Level, r.ScaleLog2, r.ScaleExact, r.LogQl = l, math.Log2(ct.Scale), ct.Scale, Q
	r.ScaleOverDelta = ct.Scale / m.params.Scale()
	r.KeyComponents = len(ct.Value) - 1
	r.E = normsOf(e, m.gap)
	r.ELinfOverScaleLog2 = r.E.LinfLog2 - math.Log2(ct.Scale)
	r.IdealMaxAbs = maxAbs(toF(ideal))
	r.DeltaMax, r.DeltaRMS = maxAbs(d), rms(d)
	r.DeltaImagMax, r.DeltaImagRMS = maxAbs(dIm), rms(dIm)
	if pred != nil {
		fr := fsub(d, pred)
		r.PredMax, r.FreshMax, r.FreshRMS = pf(maxAbs(pred)), pf(maxAbs(fr)), pf(rms(fr))
		refP := centered(m.ringQ, l, encodeRef(m.cp, addF(ideal, pred), l, ct.Scale))
		n := normsOf(sub(ph, refP), m.gap)
		r.FreshCoeff = &n
		c, r2 := fitRel(fr, toF(ideal))
		r.FitRelScale, r.FitR2 = pf(c), pf(r2)
	}
	c, r2 := fitRel(d, toF(ideal))
	r.DeltaFitRel, r.DeltaFitR2 = pf(c), pf(r2)
	return d
}

// addPred: decoded error of AddNew(a, b) without scale alignment, result scale = max(Sa, Sb):
// (a+da)Sa/S + (b+db)Sb/S - (a+b) = da Sa/S + db Sb/S + a(Sa/S-1) + b(Sb/S-1). Returns pred and the
// pure scale-mismatch term a(Sa/S-1) + b(Sb/S-1).
func addPred(a, da fv, sa float64, b, db fv, sb float64) (fv, fv) {
	s := math.Max(sa, sb)
	ra, rb := sa/s, sb/s
	p, mm := fz(), fz()
	for i := range p {
		mm[i] = a[i]*(ra-1) + b[i]*(rb-1)
		p[i] = da[i]*ra + db[i]*rb + mm[i]
	}
	return p, mm
}

// ---------------------------------------------------------------- driver
func runLayers(params mkckks.Parameters, models []modelParams, qs []query, keysets int, outDir string,
	fcfg mkrlwe.FloodingConfig, profile, floodSpec, ckptDir string, ckptSHA []string, queriesPath string,
	accModes, biasModes, bias2Modes []string) error {
	for _, v := range accModes {
		if v != "legacy" && v != "first" {
			return fmt.Errorf("--acc: unknown accumulator mode %q", v)
		}
	}
	var variants [][3]string // (accumulator start, fc1 bias, fc2 bias encoding), run in this order on the same input ciphertext
	matched, matched2 := false, false
	for _, a := range accModes {
		for _, b := range biasModes {
			if b != "delta" && b != "matched" {
				return fmt.Errorf("--fc1bias: unknown mode %q", b)
			}
			for _, b2 := range bias2Modes {
				if b2 != "delta" && b2 != "matched" {
					return fmt.Errorf("--fc2bias: unknown mode %q", b2)
				}
				if b2 == "matched" && b != "matched" {
					return fmt.Errorf("--fc2bias matched requires --fc1bias matched (S_b is computed from S_a)")
				}
				matched = matched || b == "matched"
				matched2 = matched2 || b2 == "matched"
				variants = append(variants, [3]string{a, b, b2})
			}
		}
	}
	sbLog := map[string]interface{}{}
	saLog := map[string]interface{}{}
	cp := ckksParams(params)
	ringQ := params.RingQ()
	gap := params.N() / 2 / params.Slots()
	path := filepath.Join(outDir, "layers.jsonl")
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	jenc := recEncoder{json.NewEncoder(f)}

	for ks := 0; ks < keysets; ks++ {
		cts := map[string]*mkckks.Ciphertext{}
		var events []addEvent // add events of the segment that ends at the next hook
		adds := map[string][]addEvent{}
		addsTotal := map[string]int{}
		var segAdds int
		csp := server.NewCSPServer(params)
		csp.OwnerTimeout = 10 * time.Minute
		csp.DiagHook = func(stage string, ct *mkckks.Ciphertext) {
			cts[stage] = ct
			adds[stage] = events
			addsTotal[stage] = segAdds
			events, segAdds = nil, 0
		}
		csp.SetAddLog(func(sa, sb float64, la, lb int) {
			segAdds++
			if sa == sb && la == lb {
				return
			}
			ev := addEvent{ScaleA: sa, ScaleB: sb, LevelA: la, LevelB: lb, RatioMinus1: math.Min(sa, sb)/math.Max(sa, sb) - 1, Count: 1}
			for i := range events {
				if events[i].ScaleA == sa && events[i].ScaleB == sb && events[i].LevelA == la && events[i].LevelB == lb {
					events[i].Count++
					return
				}
			}
			events = append(events, ev)
		})
		addr, err := common.GetAvailableAddress()
		if err != nil {
			return err
		}
		if err := csp.Start(addr); err != nil {
			return err
		}
		var owners []*dataowner.DataOwner
		var cleanups []func()
		ids := map[string]string{}
		for i, mp := range models {
			id := fmt.Sprintf("owner%d", i)
			o, err := dataowner.NewDataOwner(id, params, addr)
			if err != nil {
				return err
			}
			if err := o.GenerateKeys(); err != nil {
				return err
			}
			o.ReleaseEvalKeys = releaseEvalKeys
			if err := o.SetFloodingConfig(fcfg); err != nil {
				return err
			}
			oaddr, _ := common.GetAvailableAddress()
			c, err := o.StartServer(oaddr)
			if err != nil {
				return err
			}
			cleanups = append(cleanups, c)
			if err := csp.ConnectToDataOwner(id, oaddr); err != nil {
				return err
			}
			if err := o.EnrollModel(mp.FC1Weights, mp.FC1Bias, mp.FC2Weights, mp.FC2Bias); err != nil {
				return err
			}
			owners = append(owners, o)
			ids[id] = publicKeyHash(o)
		}
		cl, err := client.NewClient("client", params, addr)
		if err != nil {
			return err
		}
		if err := cl.GenerateKeys(); err != nil {
			return err
		}
		cl.ReleaseEvalKeys = releaseEvalKeys
		if _, err := cl.RegisterKeys(); err != nil {
			return err
		}
		ids["client"] = publicKeyHash(cl)
		// with several accumulator modes every mode of a query gets the same input ciphertext
		cl.ReuseEncryptedInput = len(variants)*len(exactModes) > 1
		all := mkrlwe.NewSecretKeySet()
		all.AddSecretKey(secretKey(cl))
		onlyC := mkrlwe.NewSecretKeySet()
		onlyC.AddSecretKey(secretKey(cl))
		for _, o := range owners {
			all.AddSecretKey(secretKey(o))
		}
		M := &measurer{params: params, cp: cp, ringQ: ringQ, gap: gap, all: all, dc: mkckks.NewDecryptor(params),
			enc: ckks.NewEncoderBigComplex(cp, prec)}
		fmt.Printf("key set %d: %v\n", ks, ids)

		// enrollment stages (once per key set): owner weight ciphertexts vs exact weights
		wDelta := make([]struct {
			w1         [8]fv
			b1, w2, b2 fv
			sb1, sb2   float64
		}, len(models))
		for i, mp := range models {
			oid := fmt.Sprintf("owner%d", i)
			st := stagesBig(mp, inputVec(qs[0].x))
			emit := func(name string, ideal vec) fv {
				r := stageRec{KeySet: ks, Index: -1, Stage: "enroll/" + name, Owner: oid}
				d := M.measure(cts["enroll/"+oid+"/"+name], ideal, nil, &r)
				if err := jenc.Encode(r); err != nil {
					panic(err)
				}
				return d
			}
			for g := 0; g < 8; g++ {
				wDelta[i].w1[g] = emit(fmt.Sprintf("fc1w%d", g), st.w1[g])
			}
			wDelta[i].b1 = emit("fc1b", st.b1)
			wDelta[i].w2 = emit("fc2w", st.w2)
			wDelta[i].b2 = emit("fc2b", st.b2)
			wDelta[i].sb1 = cts["enroll/"+oid+"/fc1b"].Scale
			wDelta[i].sb2 = cts["enroll/"+oid+"/fc2b"].Scale
		}

		// fc1 bias encoded at the scale S_a of the fc1 linear sum, computed from public scale arithmetic:
		// input (client, default scale, top level L) x mask plaintext (default scale) -> rescale by q_L;
		// x owner weight ciphertext -> rescale by q_{L-1}; rotations and same-scale additions keep the scale.
		// (mkckks: Mul sets scale = s0*s1, Rescale divides by float64(q).)
		tAll := map[string]map[string]*big.Float{}
		exAlt1, exAlt2 := map[string]*mkckks.Ciphertext{}, map[string]*mkckks.Ciphertext{}
		wAlt := make([]struct {
			b1, b2   fv
			sb1, sb2 float64
		}, len(models))
		if matched {
			L := params.MaxLevel()
			qs64 := params.RingQ().Modulus
			sIn, sMask := params.Scale(), params.Scale()
			// rescale as mkckks does: divide by consecutive primes while scale/q >= Delta/2
			// (one prime per multiplication in N15-D60, two in N15-D100)
			resc := func(sc float64, lvl int) (float64, int) {
				for lvl > 0 && sc/float64(qs64[lvl]) >= params.Scale()/2 {
					sc /= float64(qs64[lvl])
					lvl--
				}
				return sc, lvl
			}
			sRots, lR := resc(sIn*sMask, L)
			// exact (rational, 256-bit) scale of the same chain with the actual primes, vs the float64 metadata
			// that mkckks carries (Mul: s0*s1 in float64; Rescale: sequential float64 divisions)
			bf := func(x float64) *big.Float { return new(big.Float).SetPrec(prec).SetFloat64(x) }
			rescX := func(t *big.Float, sc float64, lvl int) *big.Float {
				t = new(big.Float).SetPrec(prec).Set(t)
				for lvl > 0 && sc/float64(qs64[lvl]) >= params.Scale()/2 {
					sc /= float64(qs64[lvl])
					t.Quo(t, bf(float64(qs64[lvl])))
					lvl--
				}
				return t
			}
			relX := func(t *big.Float, meta float64) float64 {
				d := new(big.Float).SetPrec(prec).Quo(t, bf(meta))
				d.Sub(d, bf(1))
				f, _ := d.Float64()
				return f
			}
			tRots := rescX(new(big.Float).SetPrec(prec).Mul(bf(sIn), bf(sMask)), sIn*sMask, L)
			csp.FC1BiasAlt = map[string]*mkckks.Ciphertext{}
			for i, mp := range models {
				oid := fmt.Sprintf("owner%d", i)
				w0 := cts["enroll/"+oid+"/fc1w0"]
				sA, lA := resc(w0.Scale*sRots, lR)
				tA := rescX(new(big.Float).SetPrec(prec).Mul(bf(w0.Scale), tRots), w0.Scale*sRots, lR)
				tAll[oid] = map[string]*big.Float{"input": bf(sIn), "fc1_lin": tA}
				alt := owners[i].DiagEncryptFC1BiasAtScale(mp.FC1Bias, sA)
				csp.FC1BiasAlt[oid] = alt
				st := stagesBig(mp, inputVec(qs[0].x))
				r := stageRec{KeySet: ks, Index: -1, Stage: "enroll/fc1b_matched", Owner: oid}
				wAlt[i].b1 = M.measure(alt, st.b1, nil, &r)
				wAlt[i].sb1 = alt.Scale
				r.Extra = map[string]float64{"S_a_computed": sA, "S_a_computed_over_2^60_minus1": sA/math.Exp2(60) - 1,
					"weight_ct_scale": w0.Scale, "weight_ct_level": float64(w0.Level()), "input_scale": sIn, "mask_scale": sMask,
					"q_L": float64(qs64[L]), "q_L-1": float64(qs64[L-1]),
					"S_a_over_Delta_minus1": sA/params.Scale() - 1, "level_after_fc1_lin_computed": float64(lA),
					"fc1_lin_exact_over_meta_minus1": relX(tA, sA)}
				if err := jenc.Encode(r); err != nil {
					return err
				}
				saLog[fmt.Sprintf("ks%d/%s", ks, oid)] = r.Extra
				if matched2 {
					// fc2 linear-sum scale S_b: square of S_a at level L-2 -> rescale by q_{L-2};
					// x mask plaintext (default scale) -> rescale by q_{L-3}; x fc2 weight ciphertext -> rescale by q_{L-4}
					w2 := cts["enroll/"+oid+"/fc2w"]
					sSq, lS := resc(sA*sA, lA)
					sRots2, lR2 := resc(sSq*sMask, lS)
					sB, lB := resc(w2.Scale*sRots2, lR2)
					// after the fc1 bias add the value's scale is S_a (metadata; the bias is encoded exactly at it),
					// so the exact chain restarts from S_a: square -> x mask -> x fc2 weight
					tSq := rescX(new(big.Float).SetPrec(prec).Mul(bf(sA), bf(sA)), sA*sA, lA)
					tR2 := rescX(new(big.Float).SetPrec(prec).Mul(tSq, bf(sMask)), sSq*sMask, lS)
					tB := rescX(new(big.Float).SetPrec(prec).Mul(bf(w2.Scale), tR2), w2.Scale*sRots2, lR2)
					// exact mode: the fc1 bias is at T_a, so the chain continues from T_a
					tSqE := rescX(new(big.Float).SetPrec(prec).Mul(tA, tA), sA*sA, lA)
					tR2E := rescX(new(big.Float).SetPrec(prec).Mul(tSqE, bf(sMask)), sSq*sMask, lS)
					tBE := rescX(new(big.Float).SetPrec(prec).Mul(bf(w2.Scale), tR2E), w2.Scale*sRots2, lR2)
					tm := tAll[oid]
					// meta mode: no single exact scale after a bias add at the metadata scale; the bias defines it
					tm["meta/fc1"], tm["meta/square"], tm["meta/fc2_lin"], tm["meta/fc2"] = bf(sA), tSq, tB, bf(sB)
					tm["exact/fc1"], tm["exact/square"], tm["exact/fc2_lin"], tm["exact/fc2"] = tA, tSqE, tBE, tBE
					if exactModes[len(exactModes)-1] == "exact" {
						exAlt1[oid] = owners[i].DiagEncryptBiasAtExactScale(1, mp.FC1Bias, tA, sA)
						exAlt2[oid] = owners[i].DiagEncryptBiasAtExactScale(2, mp.FC2Bias, tBE, sB)
						r3 := stageRec{KeySet: ks, Index: -1, Stage: "enroll/fc1b_exact", Owner: oid}
						M.measureAt(exAlt1[oid], st.b1, tA, &r3)
						r4 := stageRec{KeySet: ks, Index: -1, Stage: "enroll/fc2b_exact", Owner: oid}
						M.measureAt(exAlt2[oid], st.b2, tBE, &r4)
						for k, rr := range []*stageRec{&r3, &r4} {
							c := []*mkckks.Ciphertext{exAlt1[oid], exAlt2[oid]}[k]
							rr.Level, rr.ScaleExact, rr.ScaleLog2 = c.Level(), c.Scale, math.Log2(c.Scale)
							if err := jenc.Encode(*rr); err != nil {
								return err
							}
						}
						fmt.Printf("  %s exact-scale biases: T_a/S_a-1 = %.6e, T_b(exact chain)/S_b-1 = %.6e, fc1b e(exact ref) l2 2^%.2f, fc2b 2^%.2f\n",
							oid, r3.Extra["exact_scale_over_meta_minus1"], r4.Extra["exact_scale_over_meta_minus1"],
							r3.Extra["exactref_e_l2_log2"], r4.Extra["exactref_e_l2_log2"])
					}
					alt2 := owners[i].DiagEncryptFC2BiasAtScale(mp.FC2Bias, sB)
					if csp.FC2BiasAlt == nil {
						csp.FC2BiasAlt = map[string]*mkckks.Ciphertext{}
					}
					csp.FC2BiasAlt[oid] = alt2
					r2 := stageRec{KeySet: ks, Index: -1, Stage: "enroll/fc2b_matched", Owner: oid}
					wAlt[i].b2 = M.measure(alt2, st.b2, nil, &r2)
					wAlt[i].sb2 = alt2.Scale
					r2.Extra = map[string]float64{"S_b_computed": sB, "S_b_computed_over_2^60_minus1": sB/math.Exp2(60) - 1,
						"square_scale_computed": sSq, "fc2_weight_ct_scale": w2.Scale, "fc2_weight_ct_level": float64(w2.Level()),
						"q_L-2": float64(qs64[L-2]), "q_L-3": float64(qs64[L-3]), "q_L-4": float64(qs64[L-4]),
						"S_b_over_Delta_minus1": sB/params.Scale() - 1, "level_after_fc2_lin_computed": float64(lB),
						"square_exact_over_meta_minus1": relX(tSq, sSq), "fc2_lin_exact_over_meta_minus1": relX(tB, sB)}
					if err := jenc.Encode(r2); err != nil {
						return err
					}
					sbLog[fmt.Sprintf("ks%d/%s", ks, oid)] = r2.Extra
					fmt.Printf("  %s fc2 bias matched: S_b = %.17g (S_b/Delta-1 = %.6e), ct L%d scale %.17g, e l2 2^%.2f, delta max %.3g\n",
						oid, sB, sB/params.Scale()-1, alt2.Level(), alt2.Scale, r2.E.L2Log2, r2.DeltaMax)
				}
				fmt.Printf("  %s fc1 bias matched: S_a = %.17g (S_a/Delta-1 = %.6e), ct L%d scale %.17g, e l2 2^%.2f, delta max %.3g\n",
					oid, sA, sA/params.Scale()-1, alt.Level(), alt.Scale, r.E.L2Log2, r.DeltaMax)
			}
		}

		metaAlt1, metaAlt2 := csp.FC1BiasAlt, csp.FC2BiasAlt
		for _, q := range qs {
			for _, vx := range expand(variants) {
				vr, xmode := vx.v, vx.x
				accMode, biasMode, bias2Mode := vr[0], vr[1], vr[2]
				if xmode == "exact" {
					csp.FC1BiasAlt, csp.FC2BiasAlt = exAlt1, exAlt2
					cl.DiagExactOutScale = tAll["owner0"]["exact/fc2"]
				} else {
					csp.FC1BiasAlt, csp.FC2BiasAlt = metaAlt1, metaAlt2
					cl.DiagExactOutScale = nil
				}
				csp.UseFC2BiasAlt = bias2Mode == "matched"
				csp.ZeroInitAcc = accMode == "legacy"
				csp.UseFC1BiasAlt = biasMode == "matched"
				for k := range cts {
					if !strings.HasPrefix(k, "enroll/") {
						delete(cts, k)
					}
				}
				t0 := time.Now()
				he, err := cl.RequestInference(q.x)
				if err != nil {
					return err
				}
				fmt.Printf("  client logits %.4g\n  plain  logits %.4g\n", he[:10], plainScores(models, q.x))
				X := inputVec(q.x)
				Xf := toF(X)
				rIn := stageRec{KeySet: ks, Index: q.index, Stage: "input"}
				dX := M.measure(cts["input"], X, nil, &rIn)
				out := []stageRec{rIn}
				var sumIdeal vec
				var sumDelta fv
				var sumScale float64
				for i, mp := range models {
					oid := fmt.Sprintf("owner%d", i)
					st := stagesBig(mp, X)
					wd := wDelta[i]
					if biasMode == "matched" {
						wd.b1, wd.sb1 = wAlt[i].b1, wAlt[i].sb1
					}
					if bias2Mode == "matched" {
						wd.b2, wd.sb2 = wAlt[i].b2, wAlt[i].sb2
					}
					var Wf [8]fv
					for g := range Wf {
						Wf[g] = toF(st.w1[g])
					}
					rec := func(stage string) stageRec {
						r := stageRec{KeySet: ks, Index: q.index, Stage: stage, Owner: oid}
						r.AddsTotal = addsTotal[oid+"/"+stage]
						r.Adds = adds[oid+"/"+stage]
						return r
					}
					// fc1_lin: bilinear in (W, X)
					p := fadd(fadd(fL1(wd.w1, Xf), fL1(Wf, dX)), fL1(wd.w1, dX))
					r1 := rec("fc1_lin")
					d1 := M.measure(cts[oid+"/fc1_lin"], st.fc1lin, p, &r1)
					// fc1 = fc1_lin + b1 (addition without scale alignment)
					c1 := cts[oid+"/fc1_lin"]
					p2, mm := addPred(toF(st.fc1lin), d1, c1.Scale, toF(st.b1), wd.b1, wd.sb1)
					r2 := rec("fc1")
					r2.ScaleMismatch = pf(maxAbs(mm))
					d2 := M.measure(cts[oid+"/fc1"], st.fc1, p2, &r2)
					// square: (y+d)^2 - y^2
					y := toF(st.fc1)
					p3 := fz()
					for t := range p3 {
						p3[t] = 2*y[t]*d2[t] + d2[t]*d2[t]
					}
					r3 := rec("square")
					d3 := M.measure(cts[oid+"/square"], st.sq, p3, &r3)
					// fc2_lin: bilinear in (W2, H)
					W2 := toF(st.w2)
					H := toF(st.sq)
					p4 := fadd(fadd(fL2(wd.w2, H), fL2(W2, d3)), fL2(wd.w2, d3))
					r4 := rec("fc2_lin")
					d4 := M.measure(cts[oid+"/fc2_lin"], st.fc2lin, p4, &r4)
					c4 := cts[oid+"/fc2_lin"]
					p5, mm5 := addPred(toF(st.fc2lin), d4, c4.Scale, toF(st.b2), wd.b2, wd.sb2)
					r5 := rec("fc2")
					r5.ScaleMismatch = pf(maxAbs(mm5))
					d5 := M.measure(cts[oid+"/fc2"], st.fc2, p5, &r5)
					if tm := tAll[oid]; tm != nil && tm["meta/fc2"] != nil {
						M.measureAt(cts[oid+"/fc1_lin"], st.fc1lin, tm["fc1_lin"], &r1)
						M.measureAt(cts[oid+"/fc1"], st.fc1, tm[xmode+"/fc1"], &r2)
						M.measureAt(cts[oid+"/square"], st.sq, tm[xmode+"/square"], &r3)
						M.measureAt(cts[oid+"/fc2_lin"], st.fc2lin, tm[xmode+"/fc2_lin"], &r4)
						M.measureAt(cts[oid+"/fc2"], st.fc2, tm[xmode+"/fc2"], &r5)
					}
					out = append(out, r1, r2, r3, r4, r5)
					c5 := cts[oid+"/fc2"]
					if sumIdeal == nil {
						sumIdeal, sumDelta, sumScale = st.fc2, d5, c5.Scale
					} else {
						pp, _ := addPred(toF(sumIdeal), sumDelta, sumScale, toF(st.fc2), d5, c5.Scale)
						sumIdeal, sumDelta, sumScale = add(sumIdeal, st.fc2), pp, math.Max(sumScale, c5.Scale)
					}
				}
				rE := stageRec{KeySet: ks, Index: q.index, Stage: "eval", AddsTotal: addsTotal["eval"], Adds: adds["eval"]}
				M.measure(cts["eval"], sumIdeal, sumDelta, &rE)
				plain := plainScores(models, q.x)
				mx, se := 0.0, 0.0
				for c := 0; c < 10; c++ {
					mx = math.Max(mx, math.Abs(he[c]-plain[c]))
					se += (he[c] - plain[c]) * (he[c] - plain[c])
				}
				rE.Extra = map[string]float64{"final_logit_max_abs_err_after_protocol": mx,
					"final_logit_rmse_after_protocol": math.Sqrt(se / 10),
					"argmax_agree":                    map[bool]float64{true: 1, false: 0}[argmax(plain) == argmax(he[:10])]}
				// output scale along the decryption path: owner sum (eval) -> encrypted-share aggregation -> client
				if ag := cts["aggregated"]; ag != nil {
					rE.Extra["aggregated_scale_exact"] = ag.Scale
					rE.Extra["aggregated_level"] = float64(ag.Level())
					// flooding part actually received by the client: phase(aggregated; client key) -
					// phase(eval; all keys) = sum_i (flooding_i + share encryption noise_i), per coefficient
					if ev := cts["eval"]; ev != nil && ev.Level() == ag.Level() {
						l := ag.Level()
						fl := sub(centered(ringQ, l, M.dc.DecryptToPtxt(ag, onlyC)), centered(ringQ, l, M.dc.DecryptToPtxt(ev, all)))
						fn := normsOf(fl, gap)
						var sum, sq float64
						var over1, over3 int
						sig := fcfg.Sigma
						tot := sig * math.Sqrt(float64(len(models)))
						for _, x := range fl {
							v, _ := new(big.Float).SetInt(x).Float64()
							sum += v
							sq += v * v
							if math.Abs(v) > tot {
								over1++
							}
							if math.Abs(v) > 3*tot {
								over3++
							}
						}
						nc := float64(len(fl))
						rE.Extra["flood_part_l2_log2"] = fn.L2Log2
						rE.Extra["flood_part_linf_log2"] = fn.LinfLog2
						rE.Extra["flood_part_mean_over_sigma_total"] = sum / nc / tot
						rE.Extra["flood_part_var_over_n_owners_sigma2"] = sq / nc / (tot * tot)
						rE.Extra["flood_part_frac_abs_gt_sigma_total"] = float64(over1) / nc  // ideal 0.3173
						rE.Extra["flood_part_frac_abs_gt_3sigma_total"] = float64(over3) / nc // ideal 0.0027
						rE.Extra["flood_sigma_per_owner_log2"] = math.Log2(sig)
					}
				}
				// plaintext ensemble top-1 / top-2 logit gap of the same ensemble output
				{
					b1, b2 := math.Inf(-1), math.Inf(-1)
					for _, v := range plain[:10] {
						if v > b1 {
							b1, b2 = v, b1
						} else if v > b2 {
							b2 = v
						}
					}
					rE.Extra["plain_top1_minus_top2"] = b1 - b2
					rE.Extra["plain_argmax"] = float64(argmax(plain))
					rE.Extra["he_argmax"] = float64(argmax(he[:10]))
				}
				ctr := cl.LastTrace()
				rE.Extra["client_received_log2_scale"] = ctr.OutLogScale
				rE.Extra["client_received_level"] = float64(ctr.OutLevel)
				for c := 0; c < 10; c++ {
					rE.Extra[fmt.Sprintf("he_logit_%d", c)] = he[c]
					rE.Extra[fmt.Sprintf("plain_logit_%d", c)] = plain[c]
				}
				if tm := tAll["owner0"]; tm != nil && tm["meta/fc2"] != nil {
					tOut := tm[xmode+"/fc2"]
					M.measureAt(cts["eval"], sumIdeal, tOut, &rE)
					// actual protocol output: the aggregated ciphertext the client receives, decrypted with the client
					// key only and decoded in 256-bit at the scale the client uses (exact T in exact mode, the float64
					// metadata otherwise), against the same plaintext circuit output y* (256-bit)
					if ag := cts["aggregated"]; ag != nil {
						dScale := tOut
						if xmode != "exact" {
							dScale = new(big.Float).SetPrec(prec).SetFloat64(ag.Scale)
						}
						got := common.DecodeExactBig(params, M.dc.DecryptToPtxt(ag, onlyC), ag.Level(), ag.Scale, dScale)
						var mx10, mxAll float64
						for t := range got {
							d, _ := new(big.Float).SetPrec(prec).Sub(got[t], sumIdeal[t]).Float64()
							mxAll = math.Max(mxAll, math.Abs(d))
							if t < 10 {
								mx10 = math.Max(mx10, math.Abs(d))
							}
						}
						rE.Extra["client_output_vs_ystar_256_logit_max_abs"] = mx10
						rE.Extra["client_output_vs_ystar_256_allslots_max_abs"] = mxAll
						rE.Extra["client_decode_scale_over_meta_minus1"] = func() float64 {
							q := new(big.Float).SetPrec(prec).Quo(dScale, new(big.Float).SetPrec(prec).SetFloat64(ag.Scale))
							f, _ := q.Sub(q, big.NewFloat(1)).Float64()
							return f
						}()
					}
				}
				out = append(out, rE)
				for i := range out {
					out[i].AccInit = accMode
					out[i].FC1Bias = biasMode
					out[i].FC2Bias = bias2Mode
					out[i].ScaleMode = xmode
				}
				for _, r := range out {
					if err := jenc.Encode(r); err != nil {
						return err
					}
				}
				fmt.Printf("  ks%d idx %5d acc=%s fc1bias=%s fc2bias=%s (%.0fs incl. diagnostics)\n", ks, q.index, accMode, biasMode, bias2Mode, time.Since(t0).Seconds())
				for _, r := range out {
					fr := ""
					if r.FreshMax != nil {
						fr = fmt.Sprintf(" pred %.3g fresh %.3g freshcoeff linf 2^%.2f", *r.PredMax, *r.FreshMax, r.FreshCoeff.LinfLog2)
					}
					fmt.Printf("    %-7s %-8s L%d S=2^%.4f e linf 2^%.2f l2 2^%.2f | delta max %.3g%s adds %d/%d\n", r.Owner, r.Stage,
						r.Level, r.ScaleLog2, r.E.LinfLog2, r.E.L2Log2, r.DeltaMax, fr, len(r.Adds), r.AddsTotal)
				}
			}
		}
		csp.Close()
		for _, c := range cleanups {
			c()
		}
		time.Sleep(300 * time.Millisecond)
	}
	meta := map[string]interface{}{
		"what": "NN1 stage-wise pre-flooding error: phase(stage ct) - Encode256(exact stage output) at the stage's " +
			"actual level and scale; delta = 256-bit decode of that error / scale; pred = propagation of the " +
			"operands' observed errors through the exact operation (incl. unaligned-scale additions); fresh = delta - pred",
		"profile": profile, "params": measure.DescribeParams(profile, params, nil), "flooding": fcfg.String(),
		"plaintext_encoder": map[bool]string{false: "float64 (Lattigo v2.3 Encoder)", true: "big256 (Lattigo v2.3 EncoderBigComplex, 256-bit)"}[common.HighPrecEncode],
		"eval_only":         evalOnly, "release_eval_keys": releaseEvalKeys, "scale_modes": exactModes, "gomemlimit_env": os.Getenv("GOMEMLIMIT"),
		"flooding_spec": floodSpec, "ckpt_dir": ckptDir, "ckpt_sha256": ckptSHA, "queries": queriesPath,
		"queries_sha256": fileSHA(queriesPath), "inputs": len(qs), "keysets": keysets, "N": params.N(), "gap": gap,
		"secret_keys": "in-process only (reflection); never written", "created": time.Now().Format(time.RFC3339),
		"peak_rss_mib":         measure.PeakRSSMB(),
		"acc_init_modes":       accModes,
		"fc1_bias_modes":       biasModes,
		"fc1_bias_matched_S_a": saLog,
		"fc2_bias_modes":       bias2Modes,
		"fc2_bias_matched_S_b": sbLog,
		"fc1_bias_note": "delta: owner's enrolled fc1 bias (encoded+encrypted at Delta); matched: same bias values encoded at " +
			"S_a (EncodeMsgNewScale) and encrypted by the same owner key at enrollment time, used by the CSP instead of the " +
			"enrolled one; everything else (keys, input ciphertext, weight ciphertexts, fc2 bias, AddNew) is shared",
		"acc_init_note": "legacy: fc1Layer/vecRotsOpt1/vecRotsOpt2 accumulators start from a fresh Enc(0) (pre-fix code); " +
			"first: they start from their first term. With both modes, each query's input ciphertext is encrypted once and " +
			"sent for both; the enrolled model ciphertexts are shared within a key set; flooding noise is sampled per request.",
	}
	b, _ := json.MarshalIndent(meta, "", " ")
	return os.WriteFile(filepath.Join(outDir, "layers_meta.json"), b, 0o644)
}

type variantX struct {
	v [3]string
	x string
}

func expand(vs [][3]string) []variantX {
	var o []variantX
	for _, v := range vs {
		for _, x := range exactModes {
			o = append(o, variantX{v, x})
		}
	}
	return o
}
