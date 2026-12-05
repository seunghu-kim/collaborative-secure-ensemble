// Command nn2diag (diagnostics, revision flooding pilot): Fashion-MNIST NN2, ONE validation input, fresh keys.
// Runs the real encrypted-share protocol in-process and measures only the final owner-sum ciphertext before
// flooding: e_eval = phase(eval; all test secret keys) - Encode256(y*) where y* is the 256-bit slot-wise replay of
// the CSP circuit (conv -> square -> fc1 -> square -> fc2, summed over owners) over all 8192 slots, encoded at the
// eval ciphertext's level and at its scale (float64 metadata), or at the exact rational output scale with --exact.
// Secret keys are read by reflection in-process only and never written.
//
//	go run ./cmd/nn2diag --queries Q.csv --row 0 --ckpt-dir DIR --n 2 --profile N15-D76 --encode big256 --exact \
//	    --flooding exact-sigma2:<s2> --out OUT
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
	"strconv"
	"strings"
	"time"
	"unsafe"

	"cnn/fmnist/go_inference/client"
	"cnn/fmnist/go_inference/common"
	"cnn/fmnist/go_inference/dataowner"
	fmnist "cnn/fmnist/go_inference/experiement"
	"cnn/fmnist/go_inference/server"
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
	Conv struct {
		Kernels [][]float64 `json:"kernels"`
		Bias    []float64   `json:"bias"`
	} `json:"conv_params"`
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

// replay: y* over all slots = sum over owners of fc2(square(fc1(square(conv(x))))) (CSP circuit order and layouts).
func replay(models []modelParams, x []float64) (vec, []float64) {
	X := fromC(client.EncodeImage(x))
	total := newVec()
	for _, m := range models {
		c := mul(X, fromC(dataowner.EncodeKernel(m.Conv.Kernels)))
		c = add(c, rot(c, 1024))
		c = add(c, rot(c, 2048))
		c = add(c, fromC(dataowner.EncodeConvBias(m.Conv.Bias)))
		sq := mul(c, c)
		w1, b1, w2, b2 := ownerVectors(modelParams{FC1Weights: m.FC1Weights, FC1Bias: m.FC1Bias, FC2Weights: m.FC2Weights, FC2Bias: m.FC2Bias})
		bs := []vec{rot(sq, 0), rot(sq, 1)}
		r := newVec()
		for i := 0; i < 8; i++ {
			r = add(r, mul(w1[i], vecRots(bs, i, 2, 8, false)))
		}
		for i := 1; i <= 7; i++ {
			r = add(r, rot(r, slots/(1<<i)))
		}
		f1 := add(r, b1)
		s2 := mul(f1, f1)
		bs2 := []vec{rot(s2, 0), rot(s2, 1), rot(s2, 2), rot(s2, 3)}
		o := mul(w2, vecRots(bs2, 0, 4, 16, true))
		for i := 1; i <= 6; i++ {
			o = add(o, rot(o, 1024/(1<<i)))
		}
		total = add(total, add(o, b2))
	}
	lg := make([]float64, 10)
	for c := range lg {
		lg[c], _ = total[c].Float64()
	}
	return total, lg
}

func main() {
	queries := flag.String("queries", "", "validation query CSV (index,label,raw*,x*)")
	row := flag.Int("row", 0, "row of the query CSV (0 = first)")
	rowsF := flag.String("rows", "", "comma-separated rows of the query CSV measured in turn with ONE key set (overrides --row); "+
		"writes summary_<index>.json per row")
	ckpt := flag.String("ckpt-dir", "", "dir with model_params<i>.json")
	n := flag.Int("n", 2, "owners")
	profile := flag.String("profile", "runner", "CKKS profile (runner | N15-D76 | N15-D76-P45 | N15-D78-P45 | N15-D81-P45)")
	encodeF := flag.String("encode", "float64", "float64 | big256")
	exact := flag.Bool("exact", false, "exact scales (biases at T_k, first-term accumulators, client exact decode); needs big256")
	floodF := flag.String("flooding", "legacy", "owner flooding (pkg/revexp.ParseFlooding)")
	out := flag.String("out", "", "output dir")
	flag.Parse()
	must := func(err error) {
		if err != nil {
			fmt.Fprintln(os.Stderr, "error:", err)
			os.Exit(1)
		}
	}
	tAll := time.Now()
	must(os.MkdirAll(*out, 0o755))
	params, err := fmnist.ProfileParameters(*profile)
	must(err)
	fcfg, err := revexp.ParseFlooding(*floodF)
	must(err)
	hp := *encodeF == "big256"
	if *exact && !hp {
		must(fmt.Errorf("--exact needs --encode big256"))
	}
	rows := []int{*row}
	if *rowsF != "" {
		rows = nil
		for _, f := range strings.Split(*rowsF, ",") {
			r, err := strconv.Atoi(strings.TrimSpace(f))
			must(err)
			rows = append(rows, r)
		}
	}
	maxRow := 0
	for _, r := range rows {
		if r > maxRow {
			maxRow = r
		}
	}
	qs, err := readQueries(*queries, maxRow+1)
	must(err)
	if len(qs) <= maxRow {
		must(fmt.Errorf("query CSV has %d rows, need row %d", len(qs), maxRow))
	}
	var models []modelParams
	var shas []string
	for i := 1; i <= *n; i++ {
		p := filepath.Join(*ckpt, fmt.Sprintf("model_params%d.json", i))
		b, err := os.ReadFile(p)
		must(err)
		var m modelParams
		must(json.Unmarshal(b, &m))
		models = append(models, m)
		shas = append(shas, fileSHA(p))
	}
	fmt.Printf("NN2 n=%d rows %v profile %s (LogN %d, Delta 2^%.0f, max level %d); ckpt sha256 %v\n",
		*n, rows, *profile, params.LogN(), math.Log2(params.Scale()), params.MaxLevel(), shas)

	tSetup := time.Now()
	csp := server.NewCSPServer(params)
	csp.OwnerTimeout = 10 * time.Minute
	csp.HighPrecEncode, csp.AccFirst = hp, *exact
	var evalCt *mkckks.Ciphertext
	csp.DiagEvalHook = func(ct *mkckks.Ciphertext) { evalCt = ct }
	addr, err := common.GetAvailableAddress()
	must(err)
	must(csp.Start(addr))
	all := mkrlwe.NewSecretKeySet()
	ids := map[string]string{}
	var cleanups []func()
	for i, m := range models {
		id := fmt.Sprintf("owner%d", i)
		o, err := dataowner.NewDataOwner(id, params, addr)
		must(err)
		must(o.GenerateKeys())
		must(o.SetFloodingConfig(fcfg))
		o.HighPrecEncode, o.ExactBiasScales, o.ReleaseEvalKeys = hp, *exact, true
		oaddr, err := common.GetAvailableAddress()
		must(err)
		c, err := o.StartServer(oaddr)
		must(err)
		cleanups = append(cleanups, c)
		must(csp.ConnectToDataOwner(id, oaddr))
		must(o.EnrollModel(m.Conv.Kernels, m.Conv.Bias, m.FC1Weights, m.FC1Bias, m.FC2Weights, m.FC2Bias))
		all.AddSecretKey(secretKey(o))
		ids[id] = publicKeyHash(o)
	}
	cl, err := client.NewClient("client", params, addr)
	must(err)
	cl.HighPrecEncode, cl.ExactOutScale, cl.ReleaseEvalKeys = hp, *exact, true
	must(cl.GenerateKeys())
	all.AddSecretKey(secretKey(cl))
	ids["client"] = publicKeyHash(cl)
	_, err = cl.RegisterKeys()
	must(err)
	setupSec := time.Since(tSetup).Seconds()
	fmt.Printf("setup (keygen + enrolment + client key registration): %.1fs; public-key hashes %v\n", setupSec, ids)
	for qi, r := range rows {
		q := qs[r]
		ref, refLogits := replay(models, q.x)
		fmt.Printf("-- row %d: index %d label %d; reference logits %.6g\n", r, q.index, q.label, refLogits)
		evalCt = nil
		tq := time.Now()
		he, err := cl.RequestInference(q.x)
		must(err)
		querySec := time.Since(tq).Seconds()

		// measurement: e_eval against Encode256(y*) at the scale the client decodes with
		cp := ckksParams(params)
		ringQ := params.RingQ()
		l := evalCt.Level()
		refScaled := ref
		exactOverMeta := 0.0
		if *exact {
			es := common.ComputeExactScales(params)
			if evalCt.Scale != es.Meta[2] || l != es.OutLevel {
				must(fmt.Errorf("eval scale/level %.17g/%d differ from the public computation %.17g/%d", evalCt.Scale, l, es.Meta[2], es.OutLevel))
			}
			f := new(big.Float).SetPrec(prec).Quo(es.T[2], new(big.Float).SetPrec(prec).SetFloat64(evalCt.Scale))
			refScaled = newVec()
			for i := range ref {
				refScaled[i].Mul(ref[i], f)
			}
			g, _ := new(big.Float).Sub(f, big.NewFloat(1)).Float64()
			exactOverMeta = g
		}
		ph := centered(ringQ, l, mkckks.NewDecryptor(params).DecryptToPtxt(evalCt, all))
		e := sub(ph, centered(ringQ, l, encodeRef(cp, refScaled, l, evalCt.Scale)))
		nm := normsOf(e, params.N()/2/params.Slots())
		// wraparound check: the phase (message * scale + error) must stay well inside (-Q_l/2, Q_l/2)
		phN := normsOf(ph, params.N()/2/params.Slots())
		logQl := 0.0
		for i := 0; i <= l; i++ {
			logQl += math.Log2(float64(ringQ.Modulus[i]))
		}
		tOutLog2 := math.Log2(evalCt.Scale)
		if *exact {
			tf, _ := common.ComputeExactScales(params).T[2].Float64()
			tOutLog2 = math.Log2(tf)
		}
		mx, se := 0.0, 0.0
		for c := 0; c < 10; c++ {
			d := he[c] - refLogits[c]
			mx = math.Max(mx, math.Abs(d))
			se += d * d
		}
		srt := append([]float64(nil), refLogits...)
		b1, b2 := math.Inf(-1), math.Inf(-1)
		for _, v := range srt {
			if v > b1 {
				b1, b2 = v, b1
			} else if v > b2 {
				b2 = v
			}
		}
		ctr := cl.LastTrace()
		sum := map[string]interface{}{
			"what": "NN2 pre-flooding final owner-sum error e_eval = phase(all keys) - Encode256(y*) (all 8192 slots) at the scale the " +
				"client decodes with (exact rational output scale with --exact, float64 metadata otherwise); post-protocol logits " +
				"after the owners' flooding. Observations, not bounds.",
			"dataset": "fmnist", "model": "NN2", "n": *n, "index": q.index, "label": q.label, "queries": *queries,
			"queries_sha256": fileSHA(*queries), "ckpt_dir": *ckpt, "ckpt_sha256": shas, "profile": *profile,
			"params": revexp.DescribeParams(*profile, params, fmnist.RunnerRotations()), "encoding": *encodeF, "exact": *exact,
			"flooding": fcfg.String(), "flooding_sigma2": fcfg.Sigma2, "public_key_hashes": ids,
			"eval_level": l, "eval_scale_meta": evalCt.Scale, "eval_log2_scale_meta": math.Log2(evalCt.Scale),
			"exact_output_scale_over_meta_minus_1": exactOverMeta, "output_log2_scale_used_for_decoding": tOutLog2,
			"phase_linf_log2": phN.LinfLog2, "log2_Q_at_eval_level": logQl, "wrap_headroom_bits": logQl - 1 - phN.LinfLog2,
			"row": r, "key_set_query_number": qi + 1,
			"e_eval_l2_log2": nm.L2Log2, "e_eval_linf_log2": nm.LinfLog2,
			"reference_logits": refLogits, "he_logits": he, "plain_margin": b1 - b2,
			"argmax_reference": argmax(refLogits), "argmax_he": argmax(he[:10]),
			"post_protocol_logit_max_abs_err": mx, "post_protocol_logit_rmse": math.Sqrt(se / 10),
			"client_received_level": ctr.OutLevel, "client_received_log2_scale": ctr.OutLogScale,
			"seconds":      map[string]float64{"setup": setupSec, "query": querySec, "total": time.Since(tAll).Seconds()},
			"peak_rss_mib": revexp.PeakRSSMB(), "secret_keys": "in-process only (reflection); never written",
			"created": time.Now().Format(time.RFC3339),
		}
		b, _ := json.MarshalIndent(sum, "", " ")
		name := "summary.json"
		if *rowsF != "" {
			name = fmt.Sprintf("summary_%d.json", q.index)
		}
		must(os.WriteFile(filepath.Join(*out, name), b, 0o644))
		fmt.Printf("eval L%d log2 scale %.12f (decode at 2^%.9f): log2||e_eval||_2 = %.3f (linf %.3f); exact/meta-1 %.4e; phase linf 2^%.2f vs Q_l/2 2^%.2f\n",
			l, math.Log2(evalCt.Scale), tOutLog2, nm.L2Log2, nm.LinfLog2, exactOverMeta, phN.LinfLog2, logQl-1)
		fmt.Printf("client received L%d log2 scale %.12f; argmax ref/he %d/%d, margin %.5f; post-protocol logit max err %.4g rmse %.4g; setup %.1fs query %.1fs; peak RSS %.0f MiB\n",
			ctr.OutLevel, ctr.OutLogScale, argmax(refLogits), argmax(he[:10]), b1-b2, mx, math.Sqrt(se/10), setupSec, querySec, revexp.PeakRSSMB())
	}
	csp.Close()
	for _, c := range cleanups {
		c()
	}
}

var _ = bufio.NewReader
var _ = csv.NewReader
var _ = io.EOF
var _ = strconv.Itoa
var _ ring.Poly
