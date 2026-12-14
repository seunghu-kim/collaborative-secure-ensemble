// Command nn3diag: minimal pre-flooding error diagnostic of the CIFAR-10 NN3 CSP circuit for ONE
// validation input and ONE fresh key set (parameter pilots only; the protocol is unchanged).
//
//	go run ./cmd/nn3diag --queries Q.csv --row 0 --ckpt-dir data/n2/balanced --n 2 --out OUT
//
// The real protocol runs in-process (owners enrol with fresh keys, the client sends one query, owner
// shares use the default flooding configuration). The CSP's DiagHook hands over the ciphertexts at
// every stage; for each one, at that ciphertext's ACTUAL level and scale:
//
//	e     = phase(ct; all test secret keys) - Encode256(ideal stage value over ALL 32768 slots)
//	delta = 256-bit decode of e / scale (slot error in message units, used and unused slots)
//
// "ideal" is the same circuit (same packing, rotations, masks, Enc(0) accumulators = 0) replayed
// in 256-bit arithmetic on the exact messages the owners and the client encode. Secret keys are read
// in-process only and never written. Observations, not bounds.
package main

import (
	"crypto/sha256"
	"encoding/csv"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"math/big"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"strconv"
	"strings"
	"time"
	"unsafe"

	"cnn/cifar10/go_inference/client"
	"cnn/cifar10/go_inference/common"
	"cnn/cifar10/go_inference/dataowner"
	nn3 "cnn/cifar10/go_inference/experiment"
	"cnn/cifar10/go_inference/server"
	"secure-ensemble/pkg/measure"
	ser "secure-ensemble/pkg/serialization"

	"github.com/ldsec/lattigo/v2/ckks"
	"github.com/ldsec/lattigo/v2/ring"
	"github.com/seunghu-kim/snu-mghe/mkckks"
	"github.com/seunghu-kim/snu-mghe/mkrlwe"
)

const slots = 32768
const prec = 256

// ------------------------------------------------------------ 256-bit slot vectors
type vec []big.Float

func newVec() vec {
	v := make(vec, slots)
	for i := range v {
		v[i].SetPrec(prec)
	}
	return v
}
func fromC(x []complex128) vec {
	if len(x) != slots {
		panic(fmt.Sprintf("message length %d", len(x)))
	}
	v := newVec()
	for i := range x {
		if imag(x[i]) != 0 {
			panic("complex message")
		}
		v[i].SetFloat64(real(x[i]))
	}
	return v
}
func fromF(x []float64) vec {
	v := newVec()
	for i := range x {
		v[i].SetFloat64(x[i])
	}
	return v
}
func rot(a vec, k int) vec { // CKKS left rotation: out[i] = a[(i+k) mod slots]
	o := newVec()
	k = ((k % slots) + slots) % slots
	for i := range o {
		o[i].Set(&a[(i+k)%slots])
	}
	return o
}
func add(a, b vec) vec {
	o := newVec()
	for i := range o {
		o[i].Add(&a[i], &b[i])
	}
	return o
}
func mul(a, b vec) vec {
	o := newVec()
	for i := range o {
		o[i].Mul(&a[i], &b[i])
	}
	return o
}
func addMulInPlace(acc, a, b vec) {
	t := new(big.Float).SetPrec(prec)
	for i := range acc {
		t.Mul(&a[i], &b[i])
		acc[i].Add(&acc[i], t)
	}
}
func toF(v vec) []float64 {
	o := make([]float64, slots)
	for i := range v {
		o[i], _ = v[i].Float64()
	}
	return o
}

// same masks as server/csp.go
func maskVec(idx func(i int) bool) vec {
	v := newVec()
	for i := 0; i < slots; i++ {
		if idx(i) {
			v[i].SetInt64(1)
		}
	}
	return v
}

var (
	maskConv2 = maskVec(func(t int) bool { return t/256 < 128 && t%256 < 64 })
	maskFC1   = maskVec(func(t int) bool { return t%64 == 0 && t/64 < 512 })
	maskFC2   = maskVec(func(t int) bool { return t%4096 < 2 && t/4096 < 5 })
)

// reference: the CSP circuit of server/csp.go (performInferenceWithKeys) for one owner, every stage.
func reference(pm *dataowner.PlainModel, X [6]vec) map[string]vec {
	st := map[string]vec{}
	// conv1
	r := newVec()
	for i := 0; i < 6; i++ {
		addMulInPlace(r, X[i], fromC(pm.Conv1W[i]))
	}
	r = add(r, rot(r, 16384))
	st["conv1_lin"] = r
	st["conv1"] = add(r, fromC(pm.Conv1B))
	st["square1"] = mul(st["conv1"], st["conv1"])
	// conv2
	in := st["square1"]
	var rIn [8]vec
	for j := 0; j < 8; j++ {
		rIn[j] = rot(in, 256*j)
	}
	res := newVec()
	for i := 0; i < 8; i++ {
		inter := newVec()
		for j := 0; j < 8; j++ {
			addMulInPlace(inter, rIn[j], fromC(pm.Conv2W[8*i+j]))
		}
		res = add(res, rot(inter, 256*8*i))
	}
	res = add(res, rot(res, 128))
	res = add(res, rot(res, 64))
	st["conv2_lin"] = res
	res = add(res, fromC(pm.Conv2B))
	st["conv2_bias"] = res
	res = mul(res, maskConv2)
	res = add(res, rot(res, -64))
	res = add(res, rot(res, -128))
	st["conv2"] = res
	st["square2"] = mul(res, res)
	in = st["square2"]
	if pm.ResW != nil { // NN3Res residual block, as server.resOperation (baby/giant steps, skip x 1)
		h := in
		conv := func(x vec, w [][]complex128, b []complex128) vec {
			var bb [8]vec
			for j := 0; j < 8; j++ {
				bb[j] = rot(x, 256*j)
			}
			var halves [2]vec
			for half := 0; half < 2; half++ {
				acc := newVec()
				for g8 := 0; g8 < 8; g8++ {
					g := 8*half + g8
					inner := newVec()
					for j := 0; j < 8; j++ {
						addMulInPlace(inner, bb[j], fromC(w[8*g+j]))
					}
					acc = add(acc, rot(inner, 2048*g8))
				}
				halves[half] = acc
			}
			return add(add(halves[0], rot(halves[1], 16384)), fromC(b))
		}
		st["res_a"] = conv(h, pm.ResW[:128], pm.ResAB)
		st["res_sq"] = mul(st["res_a"], st["res_a"])
		st["res_b"] = conv(st["res_sq"], pm.ResW[128:], pm.ResBB)
		st["res"] = add(st["res_b"], h)
		in = st["res"]
	}
	// fc1
	var fIn [4]vec
	for j := 0; j < 4; j++ {
		fIn[j] = rot(in, 256*j)
	}
	res = newVec()
	for i := 0; i < 4; i++ {
		inter := newVec()
		for j := 0; j < 4; j++ {
			addMulInPlace(inter, fIn[j], fromC(pm.FC1W[i*4+j]))
		}
		res = add(res, rot(inter, 256*4*i))
	}
	for _, s := range []int{16384, 8192, 4096, 32, 16, 8, 4, 2, 1} {
		res = add(res, rot(res, s))
	}
	st["fc1_lin"] = res
	res = add(res, fromC(pm.FC1B))
	st["fc1_bias"] = res
	res = mul(res, maskFC1)
	res = add(res, rot(res, -1))
	st["fc1"] = res
	st["square3"] = mul(res, res)
	// fc2
	res = mul(st["square3"], fromC(pm.FC2W))
	for s := 64 * 32; s >= 64; s /= 2 {
		res = add(res, rot(res, s))
	}
	st["fc2_lin"] = res
	res = mul(res, maskFC2)
	st["fc2_masked"] = res
	st["fc2"] = add(res, fromC(pm.FC2B))
	return st
}

// predictB: stage scales of mode B from public arithmetic (mkckks: Mul/MulPtxt set s0*s1, Rescale divides
// by float64(q_level)); input, weights and masks are at Delta at the top level. Returns the expected scale of
// every hooked stage and the scales at which the conv1, conv2, fc1, fc2 biases are encoded.
func predictB(params mkckks.Parameters) (map[string]float64, [4]float64) {
	q := params.RingQ().Modulus
	L, D := params.MaxLevel(), params.Scale()
	r := func(s float64, l int) float64 { return s / float64(q[l]) }
	s1 := r(D*D, L)     // conv1 products, L-1
	s2 := r(s1*s1, L-1) // square1, L-2
	s3 := r(s2*D, L-2)  // conv2 products, L-3
	s4 := r(s3*D, L-3)  // conv2 mask, L-4
	s5 := r(s4*s4, L-4) // square2, L-5
	s6 := r(s5*D, L-5)  // fc1 products, L-6
	s7 := r(s6*D, L-6)  // fc1 mask, L-7
	s8 := r(s7*s7, L-7) // square3, L-8
	s9 := r(s8*D, L-8)  // fc2 product, L-9
	s10 := r(s9*D, L-9) // fc2 mask, L-10
	return map[string]float64{"conv1_lin": s1, "conv1": s1, "square1": s2, "conv2_lin": s3, "conv2_bias": s3, "conv2": s4,
		"square2": s5, "fc1_lin": s6, "fc1_bias": s6, "fc1": s7, "square3": s8, "fc2_lin": s9, "fc2_masked": s10,
		"fc2": s10, "eval": s10, "aggregated": s10}, [4]float64{s1, s3, s6, s10}
}

var biasSeg = map[string]int{"conv1": 0, "conv2_bias": 1, "fc1_bias": 2, "fc2": 3}

// checkB compares every hooked scale with predictB, and the operands of each bias addition (the only add of
// the segment that ends at conv1 / conv2_bias / fc1_bias / fc2) with (predicted linear-sum scale, bias scale).
func checkB(recs map[string]*stageRec, order []string, pred map[string]float64, bias [4]float64, D float64) map[string]interface{} {
	stageOK, stageN, unequal := 0, 0, 0
	var biasAdds []map[string]interface{}
	for _, k := range order {
		r := recs[k]
		for _, a := range r.Adds {
			if a.ScaleA != a.ScaleB {
				unequal += a.Count
			}
		}
		p, ok := pred[r.Stage]
		if !ok {
			continue
		}
		stageN++
		if r.ScaleExact == p {
			stageOK++
		} else {
			fmt.Printf("  B scale MISMATCH at %s: actual %.17g predicted %.17g\n", k, r.ScaleExact, p)
		}
		if bi, ok := biasSeg[r.Stage]; ok && r.Owner != "" {
			e := map[string]interface{}{"stage": k, "adds_in_segment": len(r.Adds)}
			if len(r.Adds) == 1 {
				a := r.Adds[0]
				lin := pred[map[int]string{0: "conv1_lin", 1: "conv2_lin", 2: "fc1_lin", 3: "fc2_masked"}[bi]]
				e["lin_operand_scale"], e["lin_operand_level"] = a.ScaleA, a.LevelA
				e["bias_operand_scale"], e["bias_operand_level"] = a.ScaleB, a.LevelB
				e["predicted_scale"], e["bias_encoded_scale"] = lin, bias[bi]
				e["lin_equals_predicted"], e["bias_equals_predicted"] = a.ScaleA == lin, a.ScaleB == lin && bias[bi] == lin
				e["scale_over_Delta_minus_1"] = lin/D - 1
				fmt.Printf("  B bias add %-18s lin (L%d, %.17g) + bias (L%d, %.17g); predicted %.17g; equal %v/%v\n", k,
					a.LevelA, a.ScaleA, a.LevelB, a.ScaleB, lin, a.ScaleA == lin, a.ScaleB == lin)
			}
			biasAdds = append(biasAdds, e)
		}
	}
	fmt.Printf("  B: hooked stage scales equal to the prediction: %d/%d; additions with unequal operand scales: %d\n", stageOK, stageN, unequal)
	return map[string]interface{}{"stage_scale_equal_to_prediction": stageOK, "stages_checked": stageN,
		"adds_with_unequal_operand_scales": unequal, "bias_adds": biasAdds}
}

// compareModes writes ab_compare.csv (per hooked stage: scale and log2||e||_2 in each mode) and prints the summary.
func compareModes(out string, modes []string, res map[string]map[string]*stageRec, order map[string][]string, sum map[string]map[string]interface{}) {
	f, err := os.Create(filepath.Join(out, "ab_compare.csv"))
	if err != nil {
		panic(err)
	}
	defer f.Close()
	fmt.Fprintln(f, "stage,level_A,level_B,scale_over_Delta_minus1_A,scale_over_Delta_minus1_B,log2_e_l2_A,log2_e_l2_B,diff_A_minus_B,delta_max_A,delta_max_B,identical_e")
	fmt.Println("\nA/B per stage (log2||e||_2):")
	for _, k := range order["A"] {
		a, b := res["A"][k], res["B"][k]
		if b == nil || !a.Measured || !b.Measured {
			continue
		}
		same := a.E.Linf == b.E.Linf && a.E.L2Log2 == b.E.L2Log2
		fmt.Fprintf(f, "%s,%d,%d,%.6e,%.6e,%.4f,%.4f,%.4f,%.4g,%.4g,%v\n", k, a.Level, b.Level, a.ScaleOverDm1, b.ScaleOverDm1,
			a.E.L2Log2, b.E.L2Log2, a.E.L2Log2-b.E.L2Log2, a.DeltaMax, b.DeltaMax, same)
		fmt.Printf("  %-22s A %.3f  B %.3f  (A-B %+.3f)%s\n", k, a.E.L2Log2, b.E.L2Log2, a.E.L2Log2-b.E.L2Log2,
			map[bool]string{true: "  identical", false: ""}[same])
	}
	for _, m := range modes {
		s := sum[m]
		fmt.Printf("mode %s: eval log2||e||_2 %.3f, pre-flooding logit max err %.3g, post-protocol %.3g, argmax he/ref %v/%v, client log2 scale %.15f (L%v)\n",
			m, s["eval_e_l2_log2"], s["pre_flooding_logit_max_abs_err"], s["post_protocol_logit_max_abs_err_vs_reference"],
			s["argmax_he"], s["argmax_reference"], s["client_received_log2_scale"], s["client_received_level"])
	}
}

var stageOrder = []string{"conv1_lin", "conv1", "square1", "conv2_lin", "conv2_bias", "conv2", "square2",
	"fc1_lin", "fc1_bias", "fc1", "square3", "fc2_lin", "fc2_masked", "fc2"}

func logitSlot(c int) int { return (c/2)*4096 + c%2 }

// independent float64 forward of NN3 (PyTorch semantics: conv k2 s2, x^2, flatten CHW, fc, x^2, fc)
func plainForward(m *common.ModelParams, x []float64) []float64 {
	img := func(c, h, w int) float64 { return x[c*1024+h*32+w] }
	c1 := make([]float64, 64*16*16)
	W1, B1 := m.ConvParams.Conv1.Weight, m.ConvParams.Conv1.Bias
	for o := 0; o < 64; o++ {
		for y := 0; y < 16; y++ {
			for z := 0; z < 16; z++ {
				s := B1[o]
				for c := 0; c < 3; c++ {
					for a := 0; a < 2; a++ {
						for b := 0; b < 2; b++ {
							s += W1[o][c][a][b] * img(c, 2*y+a, 2*z+b)
						}
					}
				}
				c1[o*256+y*16+z] = s * s
			}
		}
	}
	c2 := make([]float64, 128*8*8)
	W2, B2 := m.ConvParams.Conv2.Weight, m.ConvParams.Conv2.Bias
	for o := 0; o < 128; o++ {
		for y := 0; y < 8; y++ {
			for z := 0; z < 8; z++ {
				s := B2[o]
				for c := 0; c < 64; c++ {
					for a := 0; a < 2; a++ {
						for b := 0; b < 2; b++ {
							s += W2[o][c][a][b] * c1[c*256+(2*y+a)*16+2*z+b]
						}
					}
				}
				c2[o*64+y*8+z] = s * s
			}
		}
	}
	if rp := m.ResParams; rp != nil { // NN3Res: c2 + conv_b(x^2(conv_a(c2))), 1x1 convolutions
		u := make([]float64, 128*64)
		for o := 0; o < 128; o++ {
			for p := 0; p < 64; p++ {
				s := rp.ConvA.Bias[o]
				for c := 0; c < 128; c++ {
					s += rp.ConvA.Weight[o][c][0][0] * c2[c*64+p]
				}
				u[o*64+p] = s * s
			}
		}
		r := make([]float64, 128*64)
		for o := 0; o < 128; o++ {
			for p := 0; p < 64; p++ {
				s := rp.ConvB.Bias[o]
				for c := 0; c < 128; c++ {
					s += rp.ConvB.Weight[o][c][0][0] * u[c*64+p]
				}
				r[o*64+p] = c2[o*64+p] + s
			}
		}
		c2 = r
	}
	F1, FB1 := m.ClassifierParams.FC1.Weight, m.ClassifierParams.FC1.Bias
	h := make([]float64, 64)
	for j := range h {
		s := FB1[j]
		for k, v := range c2 {
			s += F1[j][k] * v
		}
		h[j] = s * s
	}
	F2, FB2 := m.ClassifierParams.FC2.Weight, m.ClassifierParams.FC2.Bias
	out := make([]float64, 10)
	for c := range out {
		s := FB2[c]
		for j, v := range h {
			s += F2[c][j] * v
		}
		out[c] = s
	}
	return out
}

// ------------------------------------------------------------ coefficient-domain measurement
func centered(ringQ *ring.Ring, level int, p *ring.Poly) []*big.Int {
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
	out := make([]*big.Int, ringQ.N)
	term := new(big.Int)
	for j := range out {
		acc := new(big.Int)
		for i := 0; i <= level; i++ {
			term.SetUint64(p.Coeffs[i][j] % ringQ.Modulus[i])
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

type norms struct {
	LinfLog2 float64 `json:"linf_log2"`
	L2Log2   float64 `json:"l2_log2"`
	Linf     string  `json:"linf"`
	Coeffs   int     `json:"coefficients"`
}

func lg(x float64) float64 {
	if x <= 0 {
		return math.Inf(-1)
	}
	return math.Log2(x)
}

func normsOf(v []*big.Int) norms {
	mx := new(big.Int)
	ss := new(big.Float).SetPrec(prec)
	for _, x := range v {
		a := new(big.Int).Abs(x)
		if a.Cmp(mx) > 0 {
			mx = a
		}
		f := new(big.Float).SetPrec(prec).SetInt(a)
		ss.Add(ss, new(big.Float).Mul(f, f))
	}
	l2, _ := new(big.Float).Sqrt(ss).Float64()
	mf, _ := new(big.Float).SetInt(mx).Float64()
	return norms{LinfLog2: lg(mf), L2Log2: lg(l2), Linf: mx.String(), Coeffs: len(v)}
}

type measurer struct {
	params mkckks.Parameters
	cp     ckks.Parameters
	ringQ  *ring.Ring
	all    *mkrlwe.SecretKeySet
	dc     *mkckks.Decryptor
	enc    ckks.EncoderBigComplex
}

func (m *measurer) encodeRef(y vec, level int, scale float64) *ring.Poly {
	pt := ckks.NewPlaintext(m.cp, level, scale)
	vals := make([]*ring.Complex, slots)
	for i := range vals {
		vals[i] = ring.NewComplex(new(big.Float).SetPrec(prec).Set(&y[i]), new(big.Float).SetPrec(prec))
	}
	m.enc.Encode(pt, vals, m.cp.LogSlots())
	return pt.Value
}

// decode256 returns Decode256(poly)/scale (real and imaginary parts), poly given as centered big ints.
func (m *measurer) decode256(level int, scale float64, e []*big.Int) ([]float64, []float64) {
	p := m.ringQ.NewPolyLvl(level)
	m.ringQ.SetCoefficientsBigintLvl(level, e, p)
	m.ringQ.NTTLvl(level, p, p)
	pt := ckks.NewPlaintext(m.cp, level, scale)
	ring.CopyValuesLvl(level, p, pt.Value)
	vals := m.enc.Decode(pt, m.cp.LogSlots())
	re, im := make([]float64, slots), make([]float64, slots)
	for i := range re {
		re[i], _ = vals[i].Real().Float64()
		im[i], _ = vals[i].Imag().Float64()
	}
	return re, im
}

type addEvent struct {
	ScaleA, ScaleB float64
	LevelA, LevelB int
	ResultScale    float64 // AddNew: max(ScaleA, ScaleB), no alignment when the ratio is below 2
	RatioMinus1    float64 // min/max - 1
	Count          int
}

type stageRec struct {
	Stage          string     `json:"stage"`
	Owner          string     `json:"owner,omitempty"`
	Level          int        `json:"level"`
	ScaleExact     float64    `json:"scale_exact"`
	ScaleLog2      float64    `json:"scale_log2"`
	ScaleOverDm1   float64    `json:"scale_over_Delta_minus_1"`
	LogQl          float64    `json:"log2_Q_level"`
	KeyComponents  int        `json:"key_components"`
	Adds           []addEvent `json:"adds_in_segment,omitempty"` // additions since the previous hook
	Measured       bool       `json:"measured"`
	E              *norms     `json:"e_coeff,omitempty"`
	IdealMaxAbs    float64    `json:"ideal_max_abs_all_slots,omitempty"`
	IdealNonzero   int        `json:"ideal_nonzero_slots,omitempty"`
	DeltaMax       float64    `json:"delta_slot_max_abs,omitempty"`
	DeltaRMS       float64    `json:"delta_slot_rms,omitempty"`
	DeltaImagMax   float64    `json:"delta_slot_imag_max_abs,omitempty"`
	DeltaMaxUsed   *float64   `json:"delta_max_abs_logit_slots,omitempty"`
	DeltaMaxUnused *float64   `json:"delta_max_abs_other_slots,omitempty"`
	DeltaFitRel    *float64   `json:"delta_fit_relative_scale_c,omitempty"`
	MeasureSec     float64    `json:"measure_seconds,omitempty"`
}

func pf(x float64) *float64 { return &x }

func fitRel(v, y []float64) float64 {
	var vy, yy float64
	for i := range v {
		vy += v[i] * y[i]
		yy += y[i] * y[i]
	}
	if yy == 0 {
		return 0
	}
	return vy / yy
}

func (m *measurer) measure(ct *mkckks.Ciphertext, ideal vec, r *stageRec, logits bool) []float64 {
	t := time.Now()
	l := ct.Level()
	ph := centered(m.ringQ, l, m.dc.DecryptToPtxt(ct, m.all))
	ref := centered(m.ringQ, l, m.encodeRef(ideal, l, ct.Scale))
	e := make([]*big.Int, len(ph))
	for i := range ph {
		e[i] = new(big.Int).Sub(ph[i], ref[i])
	}
	n := normsOf(e)
	d, dIm := m.decode256(l, ct.Scale, e)
	idf := toF(ideal)
	r.Measured, r.E = true, &n
	var s2 float64
	for i := range d {
		r.DeltaMax = math.Max(r.DeltaMax, math.Abs(d[i]))
		r.DeltaImagMax = math.Max(r.DeltaImagMax, math.Abs(dIm[i]))
		s2 += d[i] * d[i]
		r.IdealMaxAbs = math.Max(r.IdealMaxAbs, math.Abs(idf[i]))
		if idf[i] != 0 {
			r.IdealNonzero++
		}
	}
	r.DeltaRMS = math.Sqrt(s2 / slots)
	r.DeltaFitRel = pf(fitRel(d, idf))
	if logits {
		used := map[int]bool{}
		mu, mo := 0.0, 0.0
		for c := 0; c < 10; c++ {
			used[logitSlot(c)] = true
			mu = math.Max(mu, math.Abs(d[logitSlot(c)]))
		}
		for i := range d {
			if !used[i] {
				mo = math.Max(mo, math.Abs(d[i]))
			}
		}
		r.DeltaMaxUsed, r.DeltaMaxUnused = pf(mu), pf(mo)
	}
	r.MeasureSec = time.Since(t).Seconds()
	return d
}

// ------------------------------------------------------------ helpers
func secretKey(obj interface{}) *mkrlwe.SecretKey {
	v := reflect.ValueOf(obj).Elem().FieldByName("sk")
	return reflect.NewAt(v.Type(), unsafe.Pointer(v.UnsafeAddr())).Elem().Interface().(*mkrlwe.SecretKey)
}
func pkHash(obj interface{}) string {
	v := reflect.ValueOf(obj).Elem().FieldByName("pk")
	pk := reflect.NewAt(v.Type(), unsafe.Pointer(v.UnsafeAddr())).Elem().Interface().(*mkrlwe.PublicKey)
	if pk == nil {
		return "cleared"
	}
	b, err := ser.SerializePublicKey(pk)
	if err != nil {
		return "?"
	}
	h := sha256.Sum256(b)
	return hex.EncodeToString(h[:8])
}
func ckksParams(p mkckks.Parameters) ckks.Parameters {
	cp, err := ckks.NewParametersFromLiteral(ckks.ParametersLiteral{LogN: p.LogN(), LogSlots: p.LogSlots(),
		Q: p.RingQ().Modulus, P: p.RingP().Modulus, Scale: p.Scale(), Sigma: p.Sigma()})
	if err != nil {
		panic(err)
	}
	return cp
}
func fileSHA(p string) string {
	b, err := os.ReadFile(p)
	if err != nil {
		return ""
	}
	h := sha256.Sum256(b)
	return hex.EncodeToString(h[:])
}
func argmax(v []float64) int {
	b := 0
	for i := range v {
		if v[i] > v[b] {
			b = i
		}
	}
	return b
}

type query struct {
	index, label int
	x            []float64
}

func readRow(path string, row int) (query, error) {
	f, err := os.Open(path)
	if err != nil {
		return query{}, err
	}
	defer f.Close()
	r := csv.NewReader(f)
	hdr, err := r.Read()
	if err != nil {
		return query{}, err
	}
	dim := (len(hdr) - 2) / 2
	for i := 0; ; i++ {
		rec, err := r.Read()
		if err == io.EOF {
			return query{}, fmt.Errorf("row %d not found", row)
		}
		if err != nil {
			return query{}, err
		}
		if i < row {
			continue
		}
		q := query{x: make([]float64, dim)}
		q.index, _ = strconv.Atoi(rec[0])
		q.label, _ = strconv.Atoi(rec[1])
		for j := 0; j < dim; j++ {
			if q.x[j], err = strconv.ParseFloat(rec[2+dim+j], 64); err != nil {
				return query{}, err
			}
		}
		return q, nil
	}
}

// ------------------------------------------------------------ main
func main() {
	queries := flag.String("queries", "", "query CSV (index,label,raw*,x*)")
	row := flag.Int("row", 0, "row of the query CSV (0 = first)")
	ckpt := flag.String("ckpt-dir", "", "dir with model_params<i>.json")
	n := flag.Int("n", 2, "owners")
	out := flag.String("out", "", "output dir")
	stages := flag.Bool("stages", true, "also measure every intermediate stage (else only owner outputs and eval)")
	modesF := flag.String("modes", "A", "A (runner path) | A,B (A then the scale-matched diagnostic B on the same keys, "+
		"input ciphertext, weight ciphertexts and reference)")
	profile := flag.String("profile", "runner", "CKKS profile (runner | N16-D80)")
	encodeF := flag.String("encode", "float64", "plaintext encoder for input, weights, biases and masks: float64 | big256")
	floodF := flag.String("flooding", "legacy", "owner flooding (pkg/measure.ParseFlooding), e.g. exact-sigma2:<sigma^2>")
	flag.Parse()
	common.InitMemProbe()
	common.Probe("process_start")
	if *queries == "" || *ckpt == "" || *out == "" {
		flag.Usage()
		os.Exit(2)
	}
	must := func(err error) {
		if err != nil {
			fmt.Fprintln(os.Stderr, "error:", err)
			os.Exit(1)
		}
	}
	tAll := time.Now()
	modes := strings.Split(*modesF, ",")
	for _, m := range modes {
		if m != "A" && m != "B" && m != "E" {
			must(fmt.Errorf("--modes: unknown mode %q", m))
		}
	}
	must(os.MkdirAll(*out, 0o755))
	params, err := nn3.ProfileParameters(*profile)
	must(err)
	fcfg, err := measure.ParseFlooding(*floodF)
	must(err)
	hp := *encodeF == "big256"
	exactMode := false
	for _, m := range modes {
		exactMode = exactMode || m == "E"
	}
	if exactMode && (len(modes) > 1 || !hp) {
		must(fmt.Errorf("mode E (exact scales) runs alone and needs --encode big256"))
	}
	q, err := readRow(*queries, *row)
	_ = q
	must(err)
	var models []*common.ModelParams
	var ckptSHA []string
	for i := 1; i <= *n; i++ {
		p := filepath.Join(*ckpt, fmt.Sprintf("model_params%d.json", i))
		b, err := os.ReadFile(p)
		must(err)
		var m common.ModelParams
		must(json.Unmarshal(b, &m))
		models = append(models, &m)
		ckptSHA = append(ckptSHA, fileSHA(p))
	}
	res := models[0].ResParams != nil // NN3Res checkpoints
	if res {
		if err := nn3.CheckModelProfile(nn3.ModelNN3Res, *profile); err != nil {
			must(err)
		}
		for _, m := range models {
			if m.ResParams == nil {
				must(fmt.Errorf("mixed NN3 / NN3Res checkpoints"))
			}
		}
	}
	fmt.Printf("NN3 n=%d, input index %d (label %d), LogN %d, slots %d, Delta 2^%.0f, max level %d\n",
		*n, q.index, q.label, params.LogN(), params.Slots(), math.Log2(params.Scale()), params.MaxLevel())

	// ---------------- plaintext reference (independent of keys)
	tRef := time.Now()
	enc, err := client.EncodeInput(q.x)
	must(err)
	var X [6]vec
	for i := 0; i < 6; i++ {
		X[i] = fromF(enc[i*slots : (i+1)*slots])
	}
	refs := make([]map[string]vec, *n)
	var plain []float64
	sumRef := newVec()
	for i, m := range models {
		refs[i] = reference(dataowner.PlainEncodings(m), X)
		sumRef = add(sumRef, refs[i]["fc2"])
		pf := plainForward(m, q.x)
		if plain == nil {
			plain = make([]float64, 10)
		}
		for c := range plain {
			plain[c] += pf[c]
		}
	}
	refLogits := make([]float64, 10)
	refVsPlain := 0.0
	for c := 0; c < 10; c++ {
		refLogits[c], _ = sumRef[logitSlot(c)].Float64()
		refVsPlain = math.Max(refVsPlain, math.Abs(refLogits[c]-plain[c]))
	}
	refNonzeroOther := 0
	for i := range sumRef {
		isLogit := i%4096 < 2 && i/4096 < 5
		if !isLogit && sumRef[i].Sign() != 0 {
			refNonzeroOther++
		}
	}
	refSec := time.Since(tRef).Seconds()
	fmt.Printf("reference: %.1fs; reference logits vs independent float64 forward: max |diff| %.3g; nonzero non-logit slots of the ideal output: %d\n",
		refSec, refVsPlain, refNonzeroOther)

	// ---------------- protocol with hooks (fresh keys, default flooding)
	tSetup := time.Now()
	server.StorageDir = filepath.Join(*out, fmt.Sprintf("csp_disk_%d", os.Getpid())) // encrypted model + public keys only
	defer os.RemoveAll(server.StorageDir)
	csp := server.NewCSPServer(params)
	if res {
		csp.Model = nn3.ModelNN3Res
	}
	csp.OwnerTimeout = 10 * time.Minute
	recs := map[string]*stageRec{}
	cts := map[string]*mkckks.Ciphertext{}
	var order []string
	var seg []addEvent
	csp.SetAddLog(func(sa, sb float64, la, lb int) {
		for i := range seg {
			if seg[i].ScaleA == sa && seg[i].ScaleB == sb && seg[i].LevelA == la && seg[i].LevelB == lb {
				seg[i].Count++
				return
			}
		}
		seg = append(seg, addEvent{ScaleA: sa, ScaleB: sb, LevelA: la, LevelB: lb, ResultScale: math.Max(sa, sb),
			RatioMinus1: math.Min(sa, sb)/math.Max(sa, sb) - 1, Count: 1})
	})
	Q := func(l int) float64 {
		s := 0.0
		for i := 0; i <= l; i++ {
			s += math.Log2(float64(params.RingQ().Modulus[i]))
		}
		return s
	}
	csp.DiagHook = func(stage string, ct *mkckks.Ciphertext) {
		owner, name := "", stage
		for i := range stage {
			if stage[i] == '/' {
				owner, name = stage[:i], stage[i+1:]
			}
		}
		r := &stageRec{Stage: name, Owner: owner, Level: ct.Level(), ScaleExact: ct.Scale, ScaleLog2: math.Log2(ct.Scale),
			ScaleOverDm1: ct.Scale/params.Scale() - 1, LogQl: Q(ct.Level()), KeyComponents: len(ct.Value) - 1, Adds: seg}
		seg = nil
		recs[stage] = r
		order = append(order, stage)
		if *stages || name == "fc2" || stage == "eval" || stage == "input0" {
			cts[stage] = ct.CopyNew()
		}
	}
	pred, biasScales := predictB(params)
	csp.DiagBiasAlt = map[string][4]*mkckks.Ciphertext{}
	addr, err := common.GetAvailableAddress()
	must(err)
	must(csp.Start(addr))
	var owners []*dataowner.DataOwner
	var cleanups []func()
	ids := map[string]string{}
	all := mkrlwe.NewSecretKeySet()
	for i, m := range models {
		id := fmt.Sprintf("owner%d", i)
		o, err := dataowner.NewDataOwner(id, params, addr)
		must(err)
		must(o.GenerateKeys())
		must(o.SetFloodingConfig(fcfg))
		o.HighPrecEncode, o.ExactBiasScales = hp, exactMode
		oaddr, err := common.GetAvailableAddress()
		must(err)
		c, err := o.StartServer(oaddr)
		must(err)
		cleanups = append(cleanups, c)
		must(csp.ConnectToDataOwner(id, oaddr))
		must(o.EnrollModel(m))
		ids[id] = pkHash(o)
		for _, md := range modes {
			if md == "B" { // biases at the B scales, encrypted with the owner key before it is cleared
				csp.DiagBiasAlt[id] = o.DiagEncryptBiasesAtScales(m, biasScales)
			}
		}
		o.ClearKeys() // as infer: the owner keeps only its secret key
		all.AddSecretKey(secretKey(o))
		owners = append(owners, o)
	}
	csp.HighPrecEncode, csp.AccFirst = hp, exactMode
	csp.SkipGlobalKeyCopies = exactMode // memory only: inference loads each owner's keys from disk
	cl, err := client.NewClient("client", params, addr)
	must(err)
	cl.HighPrecEncode, cl.ExactOutScale, cl.Res = hp, exactMode, res
	must(cl.GenerateKeys())
	ids["client"] = pkHash(cl)
	all.AddSecretKey(secretKey(cl))
	if exactMode { // as the formal runner: client keys registered once, then dropped by the client
		cl.ReleaseEvalKeys = true
		_, err = cl.RegisterKeys()
		must(err)
	}
	cl.ReuseEncryptedInput = len(modes) > 1 // every mode gets the same input ciphertexts
	setupSec := time.Since(tSetup).Seconds()
	fmt.Printf("setup (keygen + enrolment): %.1fs; public-key hashes %v; owner flooding: %s\n", setupSec, ids, owners[0].FloodingConfig().String())

	M := &measurer{params: params, cp: ckksParams(params), ringQ: params.RingQ(), all: all, dc: mkckks.NewDecryptor(params)}
	M.enc = ckks.NewEncoderBigComplex(M.cp, prec)
	modeNote := map[string]string{
		"A": "runner path: Enc(0) accumulators in conv2/fc1, enrolled biases encoded at Delta",
		"B": "diagnostic: conv2/fc1 inner and outer accumulators start from the first term; the four biases are " +
			"encoded at the public-arithmetic scale of their linear sum (EncodeMsgNewScale) and encrypted by the owner",
		"E": "exact scales (measurement runner option): first-term accumulators; owners encode the four biases at the exact " +
			"rational scales of their linear sums (common.ComputeExactScales, 256-bit); client decodes at the exact output " +
			"scale; eval is measured against Encode256(y*) at the exact output scale T (only the owner sum is measured)"}
	results := map[string]map[string]*stageRec{}
	resultOrder := map[string][]string{}
	summaries := map[string]map[string]interface{}{}
	for _, mode := range modes {
		suffix := ""
		if len(modes) > 1 {
			suffix = "_" + mode
		}
		recs, cts, order, seg = map[string]*stageRec{}, map[string]*mkckks.Ciphertext{}, nil, nil
		tq := time.Now()
		csp.DiagAccFirst, csp.DiagUseBiasAlt = mode == "B", mode == "B"
		he, err := cl.RequestInference(enc)
		must(err)
		querySec := time.Since(tq).Seconds()
		cspTr, clTr := csp.LastTrace(), cl.LastTrace()
		fmt.Printf("query: %.1fs wall (CSP inference %.1fs incl. model loading; hook copies included)\n", querySec, cspTr.InferenceTotalMs/1000)

		// ---------------- measurements
		tMeas := time.Now()
		if ct := cts["input0"]; ct != nil {
			M.measure(ct, X[0], recs["input0"], false)
		}
		for i := range models {
			if mode == "E" {
				break
			}
			oid := fmt.Sprintf("owner%d", i)
			for _, s := range stageOrder {
				if ct := cts[oid+"/"+s]; ct != nil {
					M.measure(ct, refs[i][s], recs[oid+"/"+s], s == "fc2")
					r := recs[oid+"/"+s]
					fmt.Printf("  %s %-10s L%-2d S=2^%.6f e l2 2^%.2f linf 2^%.2f | delta max %.3g (%.0fs)\n", oid, s, r.Level, r.ScaleLog2,
						r.E.L2Log2, r.E.LinfLog2, r.DeltaMax, r.MeasureSec)
				}
			}
		}
		evalRef := sumRef
		exactOverMeta := 0.0
		if mode == "E" {
			es := common.ComputeExactScales(params, res)
			f := new(big.Float).SetPrec(prec).Quo(es.T[3], new(big.Float).SetPrec(prec).SetFloat64(cts["eval"].Scale))
			evalRef = newVec()
			for i := range sumRef {
				evalRef[i].SetPrec(prec).Mul(&sumRef[i], f)
			}
			g, _ := new(big.Float).Sub(f, big.NewFloat(1)).Float64()
			exactOverMeta = g
			if cts["eval"].Scale != es.Meta[3] || cts["eval"].Level() != es.OutLevel {
				must(fmt.Errorf("eval scale/level %.17g/%d differ from the public computation %.17g/%d", cts["eval"].Scale, cts["eval"].Level(), es.Meta[3], es.OutLevel))
			}
		}
		dEval := M.measure(cts["eval"], evalRef, recs["eval"], true)
		measSec := time.Since(tMeas).Seconds()

		// ---------------- logits
		re := recs["eval"]
		pre := make([]float64, 10)
		postMax, postVsPlainMax, se := 0.0, 0.0, 0.0
		preMax := 0.0
		for c := 0; c < 10; c++ {
			pre[c] = dEval[logitSlot(c)]
			preMax = math.Max(preMax, math.Abs(pre[c]))
			d := he[c] - refLogits[c]
			postMax = math.Max(postMax, math.Abs(d))
			postVsPlainMax = math.Max(postVsPlainMax, math.Abs(he[c]-plain[c]))
			se += d * d
		}
		agg := recs["aggregated"]
		summary := map[string]interface{}{
			"mode": mode, "mode_note": modeNote[mode],
			"what": "NN3 pre-flooding error at the CSP output (eval = owner sum before decryption): e = phase - " +
				"Encode256(ideal circuit output over all 32768 slots) at the eval ciphertext's own level/scale. Observations, not bounds.",
			"dataset": "cifar10", "model": map[bool]string{false: "NN3", true: "NN3Res"}[res], "n": *n, "ckpt_dir": *ckpt, "ckpt_sha256": ckptSHA,
			"queries": *queries, "queries_sha256": fileSHA(*queries), "row": *row, "index": q.index, "label": q.label,
			"params":                     measure.DescribeParams(*profile, params, nn3.RunnerRotations()),
			"csp_skip_global_key_copies": exactMode, "encoding": *encodeF, "flooding_spec": *floodF, "exact_output_scale_over_meta_minus_1": exactOverMeta,
			"owner_flooding": owners[0].FloodingConfig().String(), "client_key_mode": "per query (client default)",
			"public_key_hashes": ids, "secret_keys": "in-process only (reflection); never written",
			"eval_level": re.Level, "eval_scale_exact": re.ScaleExact, "eval_scale_over_Delta_minus_1": re.ScaleOverDm1,
			"eval_key_components": re.KeyComponents,
			"eval_e_l2_log2":      re.E.L2Log2, "eval_e_linf_log2": re.E.LinfLog2,
			"eval_delta_max_all_slots": re.DeltaMax, "eval_delta_max_logit_slots": *re.DeltaMaxUsed,
			"eval_delta_max_other_slots": *re.DeltaMaxUnused, "eval_delta_imag_max": re.DeltaImagMax,
			"eval_delta_fit_relative_scale_c":      *re.DeltaFitRel,
			"ideal_output_nonzero_non_logit_slots": refNonzeroOther,
			"reference_vs_float64_forward_max_abs": refVsPlain,
			"pre_flooding_logit_err":               pre, "pre_flooding_logit_max_abs_err": preMax,
			"post_protocol_logit_max_abs_err_vs_reference": postMax, "post_protocol_logit_rmse_vs_reference": math.Sqrt(se / 10),
			"post_protocol_logit_max_abs_err_vs_float64_forward": postVsPlainMax,
			"he_logits": he, "reference_logits": refLogits, "float64_forward_logits": plain,
			"argmax_he": argmax(he), "argmax_reference": argmax(refLogits), "argmax_float64": argmax(plain),
			"aggregated_level": agg.Level, "aggregated_scale_exact": agg.ScaleExact,
			"client_received_level": clTr.OutLevel, "client_received_log2_scale": clTr.OutLogScale,
			"seconds": map[string]float64{"reference": refSec, "setup_keygen_enrol": setupSec, "query_wall": querySec,
				"csp_inference_total": cspTr.InferenceTotalMs / 1000, "measurement": measSec, "total": time.Since(tAll).Seconds()},
			"csp_trace":    cspTr,
			"client_trace": clTr,
			"peak_rss_mib": measure.PeakRSSMB(),
			"created":      time.Now().Format(time.RFC3339),
		}
		if mode == "B" {
			summary["scale_check"] = checkB(recs, order, pred, biasScales, params.Scale())
		}
		f, err := os.Create(filepath.Join(*out, "stages"+suffix+".jsonl"))
		must(err)
		enc2 := json.NewEncoder(f)
		for _, s := range order {
			must(enc2.Encode(recs[s]))
		}
		f.Close()
		b, _ := json.MarshalIndent(summary, "", " ")
		must(os.WriteFile(filepath.Join(*out, "summary"+suffix+".json"), b, 0o644))

		fmt.Printf("\n[mode %s] stage table (level, scale, additions in the segment ending here):\n", mode)
		for _, s := range order {
			r := recs[s]
			e := ""
			if r.Measured {
				e = fmt.Sprintf(" e l2 2^%.2f delta max %.3g", r.E.L2Log2, r.DeltaMax)
			}
			fmt.Printf("  %-22s L%-2d S/D-1 %+.6e comps %d%s\n", s, r.Level, r.ScaleOverDm1, r.KeyComponents, e)
			for _, a := range r.Adds {
				if a.ScaleA != a.ScaleB || a.LevelA != a.LevelB {
					fmt.Printf("      add x%d: (L%d, S/D-1 %+.6e) + (L%d, S/D-1 %+.6e) -> S/D-1 %+.6e\n", a.Count, a.LevelA,
						a.ScaleA/params.Scale()-1, a.LevelB, a.ScaleB/params.Scale()-1, a.ResultScale/params.Scale()-1)
				}
			}
		}
		fmt.Printf("\neval: L%d, scale/Delta-1 %+.6e, log2||e||_2 = %.3f, log2||e||_inf = %.3f; delta max logit slots %.3g, other slots %.3g\n",
			re.Level, re.ScaleOverDm1, re.E.L2Log2, re.E.LinfLog2, *re.DeltaMaxUsed, *re.DeltaMaxUnused)
		fmt.Printf("pre-flooding logit max err %.3g; post-protocol logit max err %.3g vs reference (%.3g vs float64 forward); argmax he/ref/plain %d/%d/%d\n",
			preMax, postMax, postVsPlainMax, argmax(he), argmax(refLogits), argmax(plain))
		fmt.Printf("aggregated: L%d scale %.17g; client received L%d log2 scale %.15f\n", agg.Level, agg.ScaleExact, clTr.OutLevel, clTr.OutLogScale)
		fmt.Printf("time: total %.0fs; peak RSS %.0f MiB\n", time.Since(tAll).Seconds(), measure.PeakRSSMB())

		results[mode], resultOrder[mode], summaries[mode] = recs, order, summary
		cts = nil
		runtime.GC()
	}
	if len(modes) > 1 {
		compareModes(*out, modes, results, resultOrder, summaries)
	}
	csp.Close()
	for _, c := range cleanups {
		c()
	}
}
