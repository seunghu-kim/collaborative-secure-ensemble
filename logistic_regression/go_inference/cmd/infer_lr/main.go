// Command infer_lr measures the encrypted-share logistic-regression ensemble (one packed batch = the whole test set
// of a dataset) stage by stage, and compares its decrypted predictions with the plaintext ones (outside the timed
// region).
//
// Timing (Tables 5 / 6; the representative models of the repository, data/<ds>/balanced/horizontal/...):
//
//	go run ./cmd/infer_lr --profile LR-N15-D90 --flooding exact-sigma2:<S> --dataset wdbc --n 2 --voting soft \
//	    --warmup 2 --repeats 50 --out OUT.json
//
// Accuracy check (one Table 3 Ours ensemble exported by logistic_regression/cse_lr/export.py):
//
//	go run ./cmd/infer_lr --profile LR-N15-D90 --flooding exact-sigma2:<S> --ensemble E.json --voting soft \
//	    --repeats 1 --out OUT.json
//
// --profile runner (default) is the legacy Delta = 2^40 circuit with legacy flooding; LR-N15-D90 is the exact-scale
// circuit of package exactlr. --voting soft | logit evaluates and decrypts only that voting (one output ciphertext per
// request); both (default) keeps the legacy two-result request. Every request uses fresh encryption randomness and
// fresh owner masks / flooding; keys are generated once in setup. --max-decryptions bounds the output ciphertexts
// decrypted with each key (owners and client; warm-up and retries included; a two-result request counts 2).
//
// Output JSON: profile and parameters (Table 2: N, log2 Delta, Q / P prime bits, log2 QP), flooding, setup stages,
// every timed repeat (raw), medians, decryption counts per key, and the prediction comparison per voting:
// original plaintext rule (sigmoid), the 256-bit plaintext replay of the same polynomial circuit, and the decrypted
// result (> 0.5), with all mismatching rows; the first formal repeat and later repeats are reported separately.
// --csv writes the raw timings as CSV.
package main

import (
	"encoding/csv"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"math/big"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"time"

	"logistic_regression/go_inference/client"
	"logistic_regression/go_inference/dataowner"
	"logistic_regression/go_inference/exactlr"
	exp "logistic_regression/go_inference/experiments"
	pb "logistic_regression/go_inference/proto"
	"logistic_regression/go_inference/server"
	"secure-ensemble/pkg/logistic"
	"secure-ensemble/pkg/measure"

	"github.com/seunghu-kim/snu-mghe/mkckks"
	"google.golang.org/grpc"
)

type repeatRec struct {
	Repeat    int                                  `json:"repeat"`
	Client    measure.ClientTrace                  `json:"client"`
	CSP       measure.CSPTrace                     `json:"csp"`
	OwnerSide map[string][]measure.OwnerShareTrace `json:"owner_side"`
	Acc       map[string]float64                   `json:"acc"`
	// CSP batch time per voting (Table 5): linear scores (shared, counted once, with the first voting of the
	// request) + that voting's circuit
	CSPBatchMs  map[string]float64 `json:"csp_batch_ms"`
	PerSampleMs float64            `json:"amortised_end_to_end_ms_per_sample"`
}

type ensembleFile struct {
	Dataset string `json:"dataset"`
	Split   string `json:"split"`
	Part    string `json:"partition"`
	N       int    `json:"n"`
	Seed    int    `json:"seed"`
	Owners  []struct {
		Features  []int     `json:"features"`
		Weights   []float64 `json:"weights"`
		Intercept float64   `json:"intercept"`
	} `json:"owners"`
	Test struct {
		CSV    string `json:"csv"`
		SHA256 string `json:"sha256"`
		Rows   []int  `json:"rows"`
		Labels []int  `json:"labels"`
	} `json:"test"`
}

func freeAddr() string {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		panic(err)
	}
	defer l.Close()
	return l.Addr().String()
}

func preds(m *mkckks.Message, n int) ([]float64, []int) {
	v, p := make([]float64, n), make([]int, n)
	for i := 0; i < n; i++ {
		v[i] = real(m.Value[i])
		if v[i] > 0.5 {
			p[i] = 1
		}
	}
	return v, p
}

func accOf(p, labels []int) float64 {
	c := 0
	for i := range p {
		if p[i] == labels[i] {
			c++
		}
	}
	return 100 * float64(c) / float64(len(p))
}

type mismatch struct {
	Repeat    int     `json:"repeat"`
	Row       int     `json:"row"` // position in the test batch
	Label     int     `json:"label"`
	Decrypted float64 `json:"decrypted"`
	DecPred   int     `json:"decrypted_pred"`
	PolyRef   float64 `json:"poly_reference"`
	PolyPred  int     `json:"poly_reference_pred"`
	Original  float64 `json:"original_score"`
	OrigPred  int     `json:"original_pred"`
}

type ref struct {
	poly     []float64
	polyPred []int
	orig     []float64
	origPred []int
}

func main() {
	ds := flag.String("dataset", "wdbc", "wdbc | heart_disease | pima")
	split := flag.String("split", "horizontal", "horizontal | vertical | ideal")
	imb := flag.String("imbalance", "balanced", "balanced | dirichlet_0.1 | dirichlet_0.5 | ideal")
	n := flag.Int("n", 2, "number of owners")
	models := flag.String("models", "", "models JSON (default: <data-dir>/<ds>/<imbalance>/<split>/<ds>_<split>_n<n>_models.json)")
	testCSV := flag.String("test", "", "input CSV (default: <data-dir>/<ds>/<ds>_test.csv)")
	ensemble := flag.String("ensemble", "", "Table 3 ensemble JSON (cse_lr/export.py); replaces --dataset/--n/--models")
	profile := flag.String("profile", "runner", "runner | "+exactlr.Profile)
	voting := flag.String("voting", "both", "both | soft | logit")
	repeats := flag.Int("repeats", 3, "timed requests of the same packed batch")
	warmup := flag.Int("warmup", 0, "untimed requests before the timed ones (counted as decryptions)")
	maxDec := flag.Int("max-decryptions", 200, "output ciphertexts decrypted per key, at most (0 = no limit)")
	keyMode := flag.String("key-mode", "setup", "setup | per-query")
	flood := flag.String("flooding", "legacy", "see pkg/measure.ParseFlooding")
	timeout := flag.Duration("owner-timeout", 10*time.Minute, "")
	dataDir := flag.String("data-dir", "logistic_regression/go_inference/data", "")
	out := flag.String("out", "", "output JSON file")
	csvOut := flag.String("csv", "", "optional raw timing CSV")
	flag.Parse()
	if *out == "" {
		fail(fmt.Errorf("--out is required"))
	}
	exact := *profile == exactlr.Profile
	if !exact && *profile != "runner" {
		fail(fmt.Errorf("unknown profile %s", *profile))
	}
	kinds := []string{"soft", "logit"}
	if *voting == "soft" || *voting == "logit" {
		kinds = []string{*voting}
	} else if *voting != "both" {
		fail(fmt.Errorf("unknown voting %s", *voting))
	}

	// ---------------- models and inputs (two separate loaders)
	var ms []exactlr.Model
	var ens *ensembleFile
	modelSrc := ""
	if *ensemble != "" {
		b, err := os.ReadFile(*ensemble)
		check(err)
		ens = new(ensembleFile)
		check(json.Unmarshal(b, ens))
		*ds, *split, *imb, *n = ens.Dataset, ens.Split, ens.Part, ens.N
		for _, o := range ens.Owners {
			ms = append(ms, exactlr.Model{Weights: o.Weights, Intercept: []float64{o.Intercept}})
		}
		if len(ms) != ens.N {
			fail(fmt.Errorf("%s: %d owners, n = %d", *ensemble, len(ms), ens.N))
		}
		if *testCSV == "" {
			*testCSV = ens.Test.CSV // relative to the repository root
		}
		modelSrc = *ensemble
	} else {
		if *split == "ideal" {
			*imb, *n = "ideal", 1
		}
		if *models == "" {
			*models = filepath.Join(*dataDir, *ds, *imb, *split, fmt.Sprintf("%s_%s_n%d_models.json", *ds, *split, *n))
		}
		b, err := os.ReadFile(*models)
		check(err)
		check(json.Unmarshal(b, &ms))
		if len(ms) < *n {
			fail(fmt.Errorf("%s has %d models, need %d", *models, len(ms), *n))
		}
		ms = ms[:*n]
		modelSrc = *models
	}
	cfg, ok := exp.DatasetBatchConfig(*ds)
	if !ok {
		fail(fmt.Errorf("unknown dataset %s", *ds))
	}
	if *testCSV == "" {
		*testCSV = filepath.Join(*dataDir, *ds, *ds+"_test.csv")
	}
	testData, labels, err := logistic.LoadTestData(*testCSV, cfg.FeatureDim, cfg.SampleCount)
	check(err)
	if ens != nil {
		if len(ens.Test.Labels) != cfg.SampleCount {
			fail(fmt.Errorf("%s: %d labels, batch %d", *ensemble, len(ens.Test.Labels), cfg.SampleCount))
		}
		for i, l := range ens.Test.Labels {
			if labels[i] != l {
				fail(fmt.Errorf("%s: label of row %d differs from the ensemble file", *testCSV, i))
			}
		}
	}
	for i, m := range ms {
		if len(m.Weights) != cfg.FeatureDim || len(m.Intercept) != 1 {
			fail(fmt.Errorf("model %d: %d weights (feature dim %d)", i, len(m.Weights), cfg.FeatureDim))
		}
	}
	fcfg, err := measure.ParseFlooding(*flood)
	check(err)
	rots := exp.Rotations(cfg)
	params := exp.CryptoParams(*ds)
	if exact {
		params, err = exactlr.Params(cfg, rots)
		check(err)
	}
	sSoft, sLogit, _ := server.Scaling(*ds)

	// plaintext references (outside timing)
	refs := map[string]ref{}
	for _, k := range kinds {
		s := sSoft
		if k == "logit" {
			s = sLogit
		}
		var r ref
		pr := exactlr.Reference(cfg, params.Slots(), testData, ms, k, s)
		half := big.NewFloat(0.5)
		for i := 0; i < cfg.SampleCount; i++ {
			f, _ := pr[i].Float64()
			r.poly = append(r.poly, f)
			p := 0
			if pr[i].Cmp(half) > 0 {
				p = 1
			}
			r.polyPred = append(r.polyPred, p)
		}
		r.orig, r.origPred = exactlr.PlainOriginal(testData, ms, k, cfg.SampleCount)
		refs[k] = r
	}

	// ---------------- setup (not online)
	t0 := time.Now()
	var st measure.SetupTrace
	cspAddr := freeAddr()
	lis, err := net.Listen("tcp", cspAddr)
	check(err)
	gs := grpc.NewServer(grpc.MaxRecvMsgSize(1<<32-1), grpc.MaxSendMsgSize(1<<32-1))
	csp := server.NewCSPServer(params, cfg, *ds)
	csp.OwnerTimeout = *timeout
	csp.Exact = exact
	csp.Voting = *voting
	pb.RegisterCSPServiceServer(gs, csp)
	go gs.Serve(lis)
	defer gs.Stop()
	owners := map[string]*dataowner.DataOwner{}
	var ids []string
	for i := 0; i < len(ms); i++ {
		id := fmt.Sprintf("owner%02d", i) // zero-padded: the CSP evaluates owners in sorted ID order
		o, err := dataowner.NewDataOwner(id, *ds, params, cfg, cspAddr)
		check(err)
		o.Exact = exact
		o.MaxDecryptions = *maxDec
		check(o.GenerateKeys())
		check(o.SetFloodingConfig(fcfg))
		oa := freeAddr()
		cleanup, err := o.StartServer(oa)
		check(err)
		defer cleanup()
		check(csp.ConnectToDataOwner(id, oa))
		check(o.EnrollModel(ms[i].Weights, ms[i].Intercept))
		owners[id] = o
		ids = append(ids, id)
		st.Owners = append(st.Owners, o.EnrollTrace())
	}
	cl, err := client.NewClient("client", *ds, params, cfg, ids, cspAddr)
	check(err)
	cl.Exact = exact
	cl.MaxDecryptions = *maxDec
	check(cl.GenerateKeys())
	st.Client.KeyGenMs = measure.Ms(cl.GetTiming().KeyGeneration)
	st.Client.KeyMode = *keyMode
	if *keyMode == "setup" {
		cs, err := cl.RegisterKeys()
		check(err)
		cs.KeyGenMs = st.Client.KeyGenMs
		st.Client = cs
	}
	st.WallMs = measure.Ms(time.Since(t0))

	// ---------------- online: warm-up (untimed) then timed repeats; comparisons after each request, outside timing
	var recs []repeatRec
	mism := map[string][]mismatch{}
	firstAgree := map[string]map[string]int{}
	laterMismatchRepeats := map[string]int{}
	for r := -*warmup; r < *repeats; r++ {
		for _, id := range ids {
			owners[id].DrainShares()
		}
		soft, logit, err := cl.RequestInference(testData)
		check(err)
		if r < 0 {
			continue
		}
		rec := repeatRec{Repeat: r, Client: cl.LastTrace(), CSP: csp.LastTrace(), OwnerSide: map[string][]measure.OwnerShareTrace{},
			Acc: map[string]float64{}, CSPBatchMs: map[string]float64{}}
		for _, id := range ids {
			rec.OwnerSide[id] = owners[id].DrainShares()
		}
		rec.PerSampleMs = rec.Client.TotalMs / float64(cfg.SampleCount)
		lin := rec.CSP.Extra["linear_scores_ms"]
		for i, k := range kinds {
			rec.CSPBatchMs[k] = rec.CSP.Extra[k+"_voting_compute_ms"]
			if i == 0 {
				rec.CSPBatchMs[k] += lin
			}
			m := soft
			if k == "logit" {
				m = logit
			}
			v, p := preds(m, cfg.SampleCount)
			rec.Acc[k] = accOf(p, labels)
			rf := refs[k]
			agreePoly, agreeOrig, bad := 0, 0, false
			for j := range p {
				if p[j] == rf.polyPred[j] {
					agreePoly++
				}
				if p[j] == rf.origPred[j] {
					agreeOrig++
				}
				if p[j] != rf.polyPred[j] || p[j] != rf.origPred[j] {
					bad = true
					mism[k] = append(mism[k], mismatch{Repeat: r, Row: j, Label: labels[j], Decrypted: v[j], DecPred: p[j],
						PolyRef: rf.poly[j], PolyPred: rf.polyPred[j], Original: rf.orig[j], OrigPred: rf.origPred[j]})
				}
			}
			if r == 0 {
				firstAgree[k] = map[string]int{"agree_poly_reference": agreePoly, "agree_original": agreeOrig, "total": len(p)}
			} else if bad {
				laterMismatchRepeats[k]++
			}
		}
		recs = append(recs, rec)
		fmt.Printf("[lr %s %s %s n=%d %s] repeat %d: end-to-end %.1f ms, acc %v\n", *ds, *split, *imb, len(ms), *voting, r,
			rec.Client.TotalMs, rec.Acc)
	}

	// ---------------- summary: raw series and medians
	series := map[string][]float64{}
	add := func(k string, v float64) { series[k] = append(series[k], v) }
	for _, r := range recs {
		add("client_end_to_end_ms", r.Client.TotalMs)
		add("client_input_encode_encrypt_ms", r.Client.EncodeEncryptMs)
		add("client_input_transfer_ms", r.Client.SerializeMs+r.CSP.InputDeserializeMs)
		add("client_final_decrypt_ms", r.Client.DecryptMs)
		add("total_decryption_ms", r.Client.TotalDecryptionMs)
		for _, k := range kinds {
			add("csp_batch_"+k+"_ms", r.CSPBatchMs[k])
			add("csp_batch_"+k+"_s_per_sample", r.CSPBatchMs[k]/1000/float64(cfg.SampleCount))
		}
		add("owner_stage_wall_ms", r.CSP.OwnerStageWallMs)
		add("csp_aggregate_ms", r.CSP.AggregateMs)
		for _, id := range ids {
			for _, sh := range r.OwnerSide[id] {
				add("owner_partial_decrypt_mask_ms", sh.ShareMs+sh.ZeroEncMs)
				add("owner_share_handler_ms", sh.HandlerMs)
			}
		}
		add("amortised_ms_per_sample", r.PerSampleMs)
	}
	for _, o := range st.Owners {
		add("setup_owner_keygen_ms", o.KeyGenMs)
		add("setup_owner_model_encrypt_ms", o.ModelEncryptMs)
		add("setup_owner_model_transfer_ms", o.SerializeMs+o.EnrollRPCMs)
	}
	add("setup_client_keygen_ms", st.Client.KeyGenMs)
	sum := map[string]map[string]float64{}
	for k, v := range series {
		sum[k] = map[string]float64{"median": median(v), "n": float64(len(v))}
	}
	dec := map[string]int{"client": cl.Decryptions}
	for _, id := range ids {
		dec[id] = owners[id].Decryptions
	}
	comparison := map[string]interface{}{}
	for _, k := range kinds {
		comparison[k] = map[string]interface{}{
			"first_formal_repeat":             firstAgree[k],
			"later_repeats_with_mismatch":     laterMismatchRepeats[k],
			"mismatching_rows":                mism[k],
			"plaintext_original_accuracy":     accOf(refs[k].origPred, labels),
			"plaintext_poly_circuit_accuracy": accOf(refs[k].polyPred, labels),
		}
	}
	commit, _ := exec.Command("git", "rev-parse", "HEAD").Output()
	cpu, _ := exec.Command("sysctl", "-n", "machdep.cpu.brand_string").Output()
	res := map[string]interface{}{
		"dataset": *ds, "split": *split, "imbalance": *imb, "n_owners": len(ms), "model_source": modelSrc,
		"test_csv": *testCSV, "voting": *voting, "batch_size_samples": cfg.SampleCount, "packing": cfg, "key_mode": *keyMode,
		"profile": *profile, "flooding": fcfg.String(), "ckks": measure.DescribeParams(*profile, params, rots),
		"setup": st, "warmup": *warmup, "repeats_timed": len(recs), "records": recs, "summary": sum,
		"decryptions_per_key": dec, "max_decryptions_per_key": *maxDec, "comparison": comparison,
		"rules": map[string]string{
			"decrypted_and_poly_reference": "value > 0.5",
			"original":                     "soft: mean sigmoid(z_i) >= 0.5; logit: sigmoid(sum z_i) >= 0.5 (Table 3)",
			"total_decryption":             "CSP encrypted predictions ready -> client final results, measured directly",
			"csp_batch":                    "linear scores (shared by both votings, counted once with the first voting) + voting circuit"},
		"hardware": map[string]interface{}{"goos": runtime.GOOS, "goarch": runtime.GOARCH, "num_cpu": runtime.NumCPU(),
			"gomaxprocs": runtime.GOMAXPROCS(0), "cpu": strings.TrimSpace(string(cpu)),
			"parallelism": "owners' models evaluated sequentially by the CSP; owner share RPCs in parallel"},
		"git_commit": strings.TrimSpace(string(commit)), "go": runtime.Version(), "created": time.Now().Format(time.RFC3339)}
	check(os.MkdirAll(filepath.Dir(*out), 0o755))
	j, _ := json.MarshalIndent(res, "", " ")
	check(os.WriteFile(*out, j, 0o644))
	if *csvOut != "" {
		f, err := os.Create(*csvOut)
		check(err)
		w := csv.NewWriter(f)
		keys := make([]string, 0, len(series))
		for k := range series {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		check(w.Write([]string{"dataset", "n", "voting", "profile", "quantity", "index", "value"}))
		for _, k := range keys {
			for i, v := range series[k] {
				check(w.Write([]string{*ds, strconv.Itoa(len(ms)), *voting, *profile, k, strconv.Itoa(i), strconv.FormatFloat(v, 'g', -1, 64)}))
			}
		}
		w.Flush()
		check(f.Close())
	}
	fmt.Println("decryptions per key:", dec)
	fmt.Println("written", *out)
}

func median(v []float64) float64 {
	if len(v) == 0 {
		return math.NaN()
	}
	s := append([]float64(nil), v...)
	sort.Float64s(s)
	if len(s)%2 == 1 {
		return s[len(s)/2]
	}
	return (s[len(s)/2-1] + s[len(s)/2]) / 2
}

func check(err error) {
	if err != nil {
		fail(err)
	}
}

func fail(err error) {
	fmt.Fprintln(os.Stderr, "error:", err)
	os.Exit(1)
}
