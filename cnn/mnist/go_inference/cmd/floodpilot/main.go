// Command floodpilot is the R1-3 parameter pilot for MNIST (NN1). For every
// independent test key set and every input it runs the REAL encrypted-share
// protocol once and measures, on the SAME evaluated ciphertext:
//
//	(a) before flooding: e_eval = phase(ct; all test secret keys) - Encode(y*)
//	    where y* is the HE-friendly plaintext model replayed slot-wise over all
//	    8192 slots of the CSP circuit (exact big-float arithmetic), encoded with a
//	    256-bit encoder at the ciphertext's level and exact scale (same rounding
//	    rule as the scheme). Reported: centered integer coefficient vector, l2 and
//	    l_inf (all N coefficients and the gap-sublattice that carries the slots).
//	(b) after the protocol: the client's decrypted scores vs the plaintext model
//	    (max error, RMSE, argmax), plus the client-phase error and the
//	    flooding part (client phase - full phase = sum phi_i + sum eps_i).
//
// Secret keys are read by reflection (ground-truth harness only); they are never
// written. Key sets are identified by sha256 of the public keys.
//
//	go run ./cmd/floodpilot --queries Q.csv --k 8 --keysets 3 --ckpt-dir data/n2/balanced --n 2 \
//	    --profile N15-D60 --flooding exact-pow2:49 --out OUT
package main

import (
	"bufio"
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

	"cnn/mnist/go_inference/client"
	"cnn/mnist/go_inference/common"
	"cnn/mnist/go_inference/dataowner"
	mnist "cnn/mnist/go_inference/experiment"
	"cnn/mnist/go_inference/server"
	"secure-ensemble/pkg/revexp"
	ser "secure-ensemble/pkg/serialization"

	"github.com/ldsec/lattigo/v2/ckks"
	"github.com/ldsec/lattigo/v2/ring"
	"github.com/seunghu-kim/snu-mghe/mkckks"
	"github.com/seunghu-kim/snu-mghe/mkrlwe"
)

const slots = 8192
const prec = 256

type modelParams struct {
	FC1Weights [][]float64 `json:"fc1.weight"`
	FC1Bias    []float64   `json:"fc1.bias"`
	FC2Weights [][]float64 `json:"fc2.weight"`
	FC2Bias    []float64   `json:"fc2.bias"`
}

// ------------------------------------------------------------ exact slot-wise replay of the CSP circuit
type vec []*big.Float

func newVec() vec {
	v := make(vec, slots)
	for i := range v {
		v[i] = new(big.Float).SetPrec(prec)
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
func fromC(x []complex128) vec {
	v := newVec()
	for i := range x {
		v[i].SetFloat64(real(x[i]))
	}
	return v
}
func rot(a vec, k int) vec { // CKKS left rotation: out[i] = a[(i+k) mod slots]
	o := make(vec, slots)
	k = ((k % slots) + slots) % slots
	for i := range o {
		o[i] = new(big.Float).SetPrec(prec).Set(a[(i+k)%slots])
	}
	return o
}
func add(a, b vec) vec {
	o := newVec()
	for i := range o {
		o[i].Add(a[i], b[i])
	}
	return o
}
func mul(a, b vec) vec {
	o := newVec()
	for i := range o {
		o[i].Mul(a[i], b[i])
	}
	return o
}

// same layout code as server/csp.go (masks) and dataowner/dataowner.go (weights)
func maskVec(k, N int) []complex128 {
	r := make([]complex128, slots)
	for i := k * N; i < (k+1)*N; i++ {
		r[i] = 1
	}
	return r
}
func repeatedMask(sub, N, k int) []complex128 {
	r := make([]complex128, slots)
	m := make([]complex128, sub)
	for i := k * N; i < (k+1)*N; i++ {
		m[i] = 1
	}
	for i := 0; i < slots; i += sub {
		copy(r[i:i+sub], m)
	}
	return r
}
func vrot(v []complex128, r int) []complex128 {
	n := len(v)
	r = ((r % n) + n) % n
	o := make([]complex128, n)
	for i := range o {
		o[i] = v[(i+r)%n]
	}
	return o
}

func vecRots(pre []vec, is, np, stride int, repeated bool) vec {
	res := newVec()
	for j := 0; j < stride/np; j++ {
		T := newVec()
		for i := 0; i < np; i++ {
			var m []complex128
			if repeated {
				m = repeatedMask(1024, 64, np*j+i)
			} else {
				m = maskVec(np*j+i, 1024)
			}
			m = vrot(m, -is*stride-j*np)
			T = add(T, mul(pre[i], fromC(m)))
		}
		res = add(res, rot(T, is*stride+j*np))
	}
	return res
}

func ownerVectors(m modelParams) (w1 [8]vec, b1, w2, b2 vec) {
	flat := make([]float64, 64*1024)
	for i := range m.FC1Weights {
		copy(flat[i*1024:], m.FC1Weights[i])
	}
	for g := 0; g < 8; g++ {
		v := make([]float64, slots)
		idx := 0
		for d := g * 8; d < (g+1)*8; d++ {
			for i := 0; i < 1024; i++ {
				row := i % 64
				p := row*1024 + (i+d)%1024
				v[idx] = flat[p]
				idx++
			}
		}
		w1[g] = fromF(v)
	}
	bb := make([]float64, slots)
	for i := range bb {
		bb[i] = m.FC1Bias[i%64]
	}
	b1 = fromF(bb)
	pad := make([][]float64, 16)
	for i := range pad {
		pad[i] = make([]float64, 64)
		if i < len(m.FC2Weights) {
			copy(pad[i], m.FC2Weights[i])
		}
	}
	diag := make([]float64, 16*64)
	for d := 0; d < 16; d++ {
		for i := 0; i < 64; i++ {
			diag[d*64+i] = pad[i%16][(i+d)%64]
		}
	}
	w := make([]float64, slots)
	for i := 0; i < 8; i++ {
		copy(w[i*1024:], diag)
	}
	w2 = fromF(w)
	pb := make([]float64, 16)
	copy(pb, m.FC2Bias)
	bv := make([]float64, slots)
	for i := 0; i < 512; i++ {
		for j := 0; j < 16; j++ {
			bv[i*16+j] = pb[j]
		}
	}
	b2 = fromF(bv)
	return
}

func inputVec(x []float64) vec {
	v := make([]float64, slots)
	for r := 0; r < 8; r++ {
		for j := 0; j < 784; j++ {
			v[r*1024+j] = x[j]
		}
	}
	return fromF(v)
}

// replay returns y* over all slots: sum over owners of fc2(square(fc1(x))).
func replay(models []modelParams, x []float64) vec {
	X := inputVec(x)
	total := newVec()
	for _, m := range models {
		w1, b1, w2, b2 := ownerVectors(m)
		bs := []vec{rot(X, 0), rot(X, 1)}
		r := newVec()
		for i := 0; i < 8; i++ {
			r = add(r, mul(w1[i], vecRots(bs, i, 2, 8, false)))
		}
		for i := 1; i <= 7; i++ {
			r = add(r, rot(r, slots/(1<<i)))
		}
		r = add(r, b1)
		h := mul(r, r)
		bs2 := []vec{rot(h, 0), rot(h, 1), rot(h, 2), rot(h, 3)}
		o := mul(w2, vecRots(bs2, 0, 4, 16, true))
		for i := 1; i <= 6; i++ {
			o = add(o, rot(o, 1024/(1<<i)))
		}
		o = add(o, b2)
		total = add(total, o)
	}
	return total
}

// plain float64 forward of the HE-friendly model (x^2 activation), summed over owners
func plainScores(models []modelParams, x []float64) []float64 {
	out := make([]float64, 10)
	for _, m := range models {
		h := make([]float64, len(m.FC1Bias))
		for j := range h {
			z := m.FC1Bias[j]
			for k, v := range x {
				z += m.FC1Weights[j][k] * v
			}
			h[j] = z * z
		}
		for c := 0; c < 10; c++ {
			z := m.FC2Bias[c]
			for j, v := range h {
				z += m.FC2Weights[c][j] * v
			}
			out[c] += z
		}
	}
	return out
}

// ------------------------------------------------------------ coefficient-domain helpers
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

func sub(a, b []*big.Int) []*big.Int {
	o := make([]*big.Int, len(a))
	for i := range a {
		o[i] = new(big.Int).Sub(a[i], b[i])
	}
	return o
}

type norms struct {
	LinfLog2    float64 `json:"linf_log2"`
	L2Log2      float64 `json:"l2_log2"`
	Linf        string  `json:"linf"` // exact integer
	L2          float64 `json:"l2"`
	SubLinfLog2 float64 `json:"sublattice_linf_log2"`
	SubL2Log2   float64 `json:"sublattice_l2_log2"`
	Coeffs      int     `json:"coefficients"`
}

func lg(x float64) float64 {
	if x <= 0 {
		return math.Inf(-1)
	}
	return math.Log2(x)
}

func normsOf(v []*big.Int, gap int) norms {
	mx := new(big.Int)
	ss := new(big.Float).SetPrec(prec)
	sss := new(big.Float).SetPrec(prec)
	var mxs float64
	for j, x := range v {
		a := new(big.Int).Abs(x)
		if a.Cmp(mx) > 0 {
			mx = a
		}
		f := new(big.Float).SetPrec(prec).SetInt(a)
		ss.Add(ss, new(big.Float).Mul(f, f))
		if j%gap == 0 {
			ff, _ := f.Float64()
			mxs = math.Max(mxs, ff)
			sss.Add(sss, new(big.Float).Mul(f, f))
		}
	}
	l2, _ := new(big.Float).Sqrt(ss).Float64()
	l2s, _ := new(big.Float).Sqrt(sss).Float64()
	mf, _ := new(big.Float).SetInt(mx).Float64()
	return norms{LinfLog2: lg(mf), L2Log2: lg(l2), Linf: mx.String(), L2: l2, SubLinfLog2: lg(mxs), SubL2Log2: lg(l2s),
		Coeffs: len(v)}
}

// ground-truth harness only: secret keys of the in-process parties (never written out)
func secretKey(obj interface{}) *mkrlwe.SecretKey {
	v := reflect.ValueOf(obj).Elem().FieldByName("sk")
	return reflect.NewAt(v.Type(), unsafe.Pointer(v.UnsafeAddr())).Elem().Interface().(*mkrlwe.SecretKey)
}
func publicKeyHash(obj interface{}) string {
	v := reflect.ValueOf(obj).Elem().FieldByName("pk")
	pk := reflect.NewAt(v.Type(), unsafe.Pointer(v.UnsafeAddr())).Elem().Interface().(*mkrlwe.PublicKey)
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

func encodeRef(cp ckks.Parameters, y vec, level int, scale float64) *ring.Poly {
	enc := ckks.NewEncoderBigComplex(cp, prec)
	pt := ckks.NewPlaintext(cp, level, scale)
	vals := make([]*ring.Complex, slots)
	for i := range vals {
		vals[i] = ring.NewComplex(new(big.Float).SetPrec(prec).Set(y[i]), new(big.Float).SetPrec(prec))
	}
	enc.Encode(pt, vals, cp.LogSlots())
	return pt.Value
}

// ------------------------------------------------------------ IO
type query struct {
	index, label int
	x            []float64
}

func readQueries(path string, k int) ([]query, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	r := csv.NewReader(bufio.NewReaderSize(f, 1<<20))
	hdr, err := r.Read()
	if err != nil {
		return nil, err
	}
	dim := (len(hdr) - 2) / 2
	var out []query
	for len(out) < k {
		rec, err := r.Read()
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, err
		}
		q := query{x: make([]float64, dim)}
		q.index, _ = strconv.Atoi(rec[0])
		q.label, _ = strconv.Atoi(rec[1])
		for j := 0; j < dim; j++ {
			if q.x[j], err = strconv.ParseFloat(rec[2+dim+j], 64); err != nil {
				return nil, err
			}
		}
		out = append(out, q)
	}
	return out, nil
}

func sha256Floats(v []float64) string {
	b := make([]byte, 8*len(v))
	for i, x := range v {
		u := math.Float64bits(x)
		for j := 0; j < 8; j++ {
			b[8*i+j] = byte(u >> (8 * j))
		}
	}
	h := sha256.Sum256(b)
	return hex.EncodeToString(h[:])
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

type record struct {
	KeySet          int                `json:"keyset"`
	KeySetID        map[string]string  `json:"keyset_id_pk_sha256_8"`
	Index           int                `json:"index"`
	Split           string             `json:"split"`
	Label           int                `json:"label"`
	InputSHA256     string             `json:"input_sha256"`
	QueryNoInKeySet int                `json:"query_number_under_this_keyset"`
	EvalLevel       int                `json:"eval_level"`
	EvalScaleLog2   float64            `json:"eval_scale_log2"`
	EvalScaleExact  float64            `json:"eval_scale_exact"`
	LogQl           float64            `json:"log2_Q_level"`
	EvalParties     int                `json:"eval_key_components"`
	PhaseLinfLog2   float64            `json:"phase_linf_log2"`
	EEval           norms              `json:"a_e_eval_coeff"`
	EEvalDecodedMax float64            `json:"a_e_eval_decoded_max_abs_all_slots"`
	EEvalDecoded10  float64            `json:"a_e_eval_decoded_max_abs_scores"`
	ReplayVsPlain   float64            `json:"replay_slots0_9_vs_float64_forward_max_abs"`
	RefMaxAllSlots  float64            `json:"ystar_max_abs_all_slots"`
	RefMaxScores    float64            `json:"ystar_max_abs_scores"`
	InputMin        float64            `json:"input_min"`
	InputMax        float64            `json:"input_max"`
	EClient         norms              `json:"b_client_phase_minus_ref_coeff"`
	EFlood          norms              `json:"b_flooding_part_coeff_sum_phi_plus_eps"`
	Plain           []float64          `json:"plain_scores"`
	HE              []float64          `json:"he_scores"`
	MaxErr          float64            `json:"b_logit_max_abs_err"`
	RMSE            float64            `json:"b_logit_rmse"`
	PlainArgmax     int                `json:"plain_argmax"`
	HEArgmax        int                `json:"he_argmax"`
	ArgmaxAgree     bool               `json:"argmax_agree"`
	Top2MarginPlain float64            `json:"plain_top2_margin"`
	QueryMs         float64            `json:"query_ms"`
	Extra           map[string]float64 `json:"extra,omitempty"`
}

func main() {
	queries := flag.String("queries", "", "query CSV (index,label,raw*,x*)")
	split := flag.String("split", "train/validation", "label of the input split for the records")
	k := flag.Int("k", 8, "inputs")
	keysets := flag.Int("keysets", 3, "independent test key sets (fresh owner + client keys each)")
	ckpt := flag.String("ckpt-dir", "", "dir with model_params<i>.json")
	n := flag.Int("n", 2, "owners")
	profile := flag.String("profile", "N15-D60", "CKKS profile")
	flood := flag.String("flooding", "exact-pow2:49", "flooding spec (pkg/revexp.ParseFlooding)")
	out := flag.String("out", "", "output dir")
	mode := flag.String("mode", "final", "final: pre/post-flooding totals (records.jsonl); layers: stage-wise errors (layers.jsonl)")
	fc1bias := flag.String("fc1bias", "delta", "layers mode: fc1 bias encoding, delta | matched (encoded at the fc1 linear-sum scale S_a; diagnostics) | both (delta then matched, same input ciphertext)")
	fc2bias := flag.String("fc2bias", "delta", "layers mode: fc2 bias encoding, delta | matched (encoded at the fc2 linear-sum scale S_b; needs --fc1bias matched; diagnostics) | both (delta then matched)")
	onlyIndex := flag.Int("only-index", -1, "use only the query with this dataset index (from the first --k rows)")
	flag.BoolVar(&evalOnly, "eval-only", false, "layers mode: measure only the final owner-sum ciphertext (minimal diagnostic)")
	flag.BoolVar(&releaseEvalKeys, "release-eval-keys", false, "layers mode: owners and client drop their own evaluation keys after sending them (memory)")
	exactScale := flag.String("exact-scale", "off", "layers mode, needs --fc1bias matched --fc2bias matched --encode big256: off (biases at the float64 metadata scales) | on (biases encoded at the exact rational scales of the linear sums, computed from the actual primes; client decodes at the exact output scale) | both (off then on, same keys, input and weight ciphertexts)")
	acc := flag.String("acc", "first", "layers mode: CSP accumulator start, first | legacy (Enc(0), diagnostics) | both (same input ciphertext, legacy then first)")
	encode := flag.String("encode", "float64", "plaintext encoder of client input, owner weights/biases and CSP masks: float64 (Lattigo Encoder, default) | big256 (Lattigo EncoderBigComplex, 256-bit; diagnostics)")
	flag.Parse()
	switch *encode {
	case "float64":
	case "big256":
		common.HighPrecEncode = true
		if v := os.Getenv("HPENC_PARTS"); v != "" { // diagnostics: subset of input,owner,mask
			common.HighPrecParts = map[string]bool{}
			for _, p := range strings.Split(v, ",") {
				common.HighPrecParts[p] = true
			}
		}
	default:
		fmt.Fprintln(os.Stderr, "--encode: float64 | big256")
		os.Exit(2)
	}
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
	must(os.MkdirAll(*out, 0o755))
	params, err := mnist.ProfileParameters(*profile)
	must(err)
	fcfg, err := revexp.ParseFlooding(*flood)
	must(err)
	cp := ckksParams(params)
	ringQ := params.RingQ()
	gap := params.N() / 2 / params.Slots()

	var models []modelParams
	var ckptSHA []string
	for i := 1; i <= *n; i++ {
		p := filepath.Join(*ckpt, fmt.Sprintf("model_params%d.json", i))
		b, err := os.ReadFile(p)
		must(err)
		var m modelParams
		must(json.Unmarshal(b, &m))
		models = append(models, m)
		ckptSHA = append(ckptSHA, fileSHA(p))
	}
	qs, err := readQueries(*queries, *k)
	must(err)
	if *mode == "layers" {
		accModes := []string{*acc}
		if *acc == "both" {
			accModes = []string{"legacy", "first"}
		}
		biasModes := []string{*fc1bias}
		if *fc1bias == "both" {
			biasModes = []string{"delta", "matched"}
		}
		bias2Modes := []string{*fc2bias}
		if *fc2bias == "both" {
			bias2Modes = []string{"delta", "matched"}
		}
		if *onlyIndex >= 0 {
			var sel []query
			for _, q := range qs {
				if q.index == *onlyIndex {
					sel = append(sel, q)
				}
			}
			if len(sel) == 0 {
				must(fmt.Errorf("--only-index %d not among the first %d queries", *onlyIndex, len(qs)))
			}
			qs = sel
		}
		switch *exactScale {
		case "off":
			exactModes = []string{"meta"}
		case "on":
			exactModes = []string{"exact"}
		case "both":
			exactModes = []string{"meta", "exact"}
		default:
			must(fmt.Errorf("--exact-scale: off | on | both"))
		}
		if *exactScale != "off" && (*fc1bias != "matched" || *fc2bias != "matched" || !common.HighPrecEncode) {
			must(fmt.Errorf("--exact-scale needs --fc1bias matched --fc2bias matched --encode big256"))
		}
		must(runLayers(params, models, qs, *keysets, *out, fcfg, *profile, *flood, *ckpt, ckptSHA, *queries, accModes, biasModes, bias2Modes))
		return
	}

	// reference outputs (independent of keys)
	refs := make([]vec, len(qs))
	plains := make([][]float64, len(qs))
	replayErr := make([]float64, len(qs))
	t0 := time.Now()
	for i, q := range qs {
		refs[i] = replay(models, q.x)
		plains[i] = plainScores(models, q.x)
		for c := 0; c < 10; c++ {
			f, _ := refs[i][c].Float64()
			replayErr[i] = math.Max(replayErr[i], math.Abs(f-plains[i][c]))
		}
	}
	fmt.Printf("replay of %d inputs: %.1fs, max |replay slots 0..9 - float64 forward| = %.3g\n", len(qs),
		time.Since(t0).Seconds(), maxOf(replayErr))

	recPath := filepath.Join(*out, "records.jsonl")
	rf, err := os.Create(recPath)
	must(err)
	defer rf.Close()
	enc := json.NewEncoder(rf)

	for ks := 0; ks < *keysets; ks++ {
		var evalCt, aggCt *mkckks.Ciphertext
		csp := server.NewCSPServer(params)
		csp.OwnerTimeout = 10 * time.Minute
		csp.DiagHook = func(stage string, ct *mkckks.Ciphertext) {
			if stage == "eval" {
				evalCt = ct
			} else {
				aggCt = ct
			}
		}
		addr, err := common.GetAvailableAddress()
		must(err)
		must(csp.Start(addr))
		var owners []*dataowner.DataOwner
		var cleanups []func()
		ids := map[string]string{}
		for i, m := range models {
			id := fmt.Sprintf("owner%d", i)
			o, err := dataowner.NewDataOwner(id, params, addr)
			must(err)
			must(o.GenerateKeys())
			must(o.SetFloodingConfig(fcfg))
			oaddr, err := common.GetAvailableAddress()
			must(err)
			c, err := o.StartServer(oaddr)
			must(err)
			cleanups = append(cleanups, c)
			must(csp.ConnectToDataOwner(id, oaddr))
			must(o.EnrollModel(m.FC1Weights, m.FC1Bias, m.FC2Weights, m.FC2Bias))
			owners = append(owners, o)
			ids[id] = publicKeyHash(o)
		}
		cl, err := client.NewClient("client", params, addr)
		must(err)
		must(cl.GenerateKeys())
		_, err = cl.RegisterKeys()
		must(err)
		ids["client"] = publicKeyHash(cl)
		all := mkrlwe.NewSecretKeySet()
		skC := secretKey(cl)
		all.AddSecretKey(skC)
		for _, o := range owners {
			all.AddSecretKey(secretKey(o))
		}
		onlyC := mkrlwe.NewSecretKeySet()
		onlyC.AddSecretKey(skC)
		dc := mkckks.NewDecryptor(params)
		fmt.Printf("key set %d: %v\n", ks, ids)

		for qi, q := range qs {
			tq := time.Now()
			he, err := cl.RequestInference(q.x)
			must(err)
			qms := float64(time.Since(tq).Microseconds()) / 1000
			l := evalCt.Level()
			ph := centered(ringQ, l, dc.DecryptToPtxt(evalCt, all))
			ref := centered(ringQ, l, encodeRef(cp, refs[qi], l, evalCt.Scale))
			eEval := sub(ph, ref)
			dec := dc.Decrypt(evalCt, all).Value
			var dAll, d10 float64
			for s := 0; s < slots; s++ {
				f, _ := refs[qi][s].Float64()
				e := math.Abs(real(dec[s]) - f)
				dAll = math.Max(dAll, e)
				if s < 10 {
					d10 = math.Max(d10, e)
				}
			}
			phC := centered(ringQ, aggCt.Level(), dc.DecryptToPtxt(aggCt, onlyC))
			eCl := sub(phC, ref)
			eFl := sub(phC, ph)
			var mx, ss float64
			for c := 0; c < 10; c++ {
				e := math.Abs(he[c] - plains[qi][c])
				mx = math.Max(mx, e)
				ss += e * e
			}
			pa, ha := argmax(plains[qi]), argmax(he[:10])
			srt := append([]float64(nil), plains[qi]...)
			best, second := math.Inf(-1), math.Inf(-1)
			for _, v := range srt {
				if v > best {
					best, second = v, best
				} else if v > second {
					second = v
				}
			}
			Q := 0.0
			for i := 0; i <= l; i++ {
				Q += math.Log2(float64(ringQ.Modulus[i]))
			}
			phN := normsOf(ph, gap)
			var rAll, r10 float64
			for s := 0; s < slots; s++ {
				f, _ := refs[qi][s].Float64()
				rAll = math.Max(rAll, math.Abs(f))
				if s < 10 {
					r10 = math.Max(r10, math.Abs(f))
				}
			}
			xmin, xmax := math.Inf(1), math.Inf(-1)
			for _, v := range q.x {
				xmin, xmax = math.Min(xmin, v), math.Max(xmax, v)
			}
			r := record{KeySet: ks, KeySetID: ids, Index: q.index, Split: *split, Label: q.label,
				InputSHA256: sha256Floats(q.x), QueryNoInKeySet: qi + 1, EvalLevel: l,
				EvalScaleLog2: math.Log2(evalCt.Scale), EvalScaleExact: evalCt.Scale, LogQl: Q,
				EvalParties: len(evalCt.Value) - 1, PhaseLinfLog2: phN.LinfLog2,
				EEval: normsOf(eEval, gap), EEvalDecodedMax: dAll, EEvalDecoded10: d10, ReplayVsPlain: replayErr[qi],
				RefMaxAllSlots: rAll, RefMaxScores: r10, InputMin: xmin, InputMax: xmax,
				EClient: normsOf(eCl, gap), EFlood: normsOf(eFl, gap),
				Plain: plains[qi], HE: he[:10], MaxErr: mx, RMSE: math.Sqrt(ss / 10), PlainArgmax: pa, HEArgmax: ha,
				ArgmaxAgree: pa == ha, Top2MarginPlain: best - second, QueryMs: qms}
			must(enc.Encode(r))
			fmt.Printf("  ks%d idx %5d: e_eval linf 2^%.2f l2 2^%.2f | flood linf 2^%.2f l2 2^%.2f | client linf 2^%.2f | "+
				"decoded(all slots) %.2e | logit max %.3e rmse %.3e argmax %v (margin %.2f) %.0fms\n",
				ks, q.index, r.EEval.LinfLog2, r.EEval.L2Log2, r.EFlood.LinfLog2, r.EFlood.L2Log2, r.EClient.LinfLog2,
				dAll, mx, r.RMSE, r.ArgmaxAgree, r.Top2MarginPlain, qms)
		}
		csp.Close()
		for _, c := range cleanups {
			c()
		}
		time.Sleep(300 * time.Millisecond)
		runtime.GC()
	}

	wr := map[string][2]float64{}
	upd := func(name string, v float64) {
		r, ok := wr[name]
		if !ok {
			r = [2]float64{math.Inf(1), math.Inf(-1)}
		}
		wr[name] = [2]float64{math.Min(r[0], v), math.Max(r[1], v)}
	}
	for _, m := range models {
		for _, row := range m.FC1Weights {
			for _, v := range row {
				upd("fc1.weight", v)
			}
		}
		for _, v := range m.FC1Bias {
			upd("fc1.bias", v)
		}
		for _, row := range m.FC2Weights {
			for _, v := range row {
				upd("fc2.weight", v)
			}
		}
		for _, v := range m.FC2Bias {
			upd("fc2.bias", v)
		}
	}
	desc := revexp.DescribeParams(*profile, params, mnist.RunnerRotations())
	meta := map[string]interface{}{
		"what": "R1-3 MNIST flooding pilot: (a) pre-flooding coefficient error of the evaluated ciphertext vs " +
			"Encode(y*), (b) end-to-end encrypted-share result vs the plaintext model, paired on the same ciphertext",
		"profile": *profile, "params": desc, "flooding": fcfg.String(), "flooding_spec": *flood,
		"sampler": fcfg.Distribution.String(), "n_owners": *n, "ckpt_dir": *ckpt, "ckpt_sha256": ckptSHA,
		"queries": *queries, "queries_sha256": fileSHA(*queries), "k": len(qs), "keysets": *keysets,
		"executions": len(qs) * *keysets, "weight_ranges_min_max_over_owners": wr, "gap": gap, "slots": slots, "N": params.N(),
		"reference": "y*: exact (256-bit) slot-wise replay of server/csp.go fc1 -> x^2 -> fc2 with the owners' " +
			"slot layouts (dataowner.EnrollModel) and the client input layout, summed over owners; encoded with " +
			"ckks.EncoderBigComplex(256) at the evaluated ciphertext's level and exact scale",
		"norms": "centered representatives in (-Q_l/2, Q_l/2]; l2 and l_inf over all N coefficients; sublattice = " +
			"coefficients j with j % gap == 0 (the ones the sparse encoding uses)",
		"secret_keys": "read in-process by reflection to compute phases; never written",
		"q_per_key": "every query of one key set is one evaluated ciphertext partially decrypted once by every owner " +
			"under that owner's key: q(owner key) = number of queries answered with the key set",
		"created": time.Now().Format(time.RFC3339), "peak_rss_mib": revexp.PeakRSSMB(),
	}
	b, _ := json.MarshalIndent(meta, "", " ")
	must(os.WriteFile(filepath.Join(*out, "meta.json"), b, 0o644))
	fmt.Println("records:", recPath)
}

func maxOf(v []float64) float64 {
	m := 0.0
	for _, x := range v {
		m = math.Max(m, x)
	}
	return m
}
