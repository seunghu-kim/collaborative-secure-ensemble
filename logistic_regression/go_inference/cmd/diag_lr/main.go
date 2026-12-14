// Command diag_lr is the validation diagnostic of the LR-N15-D90 profile (secret keys, in one process, no gRPC):
// for fresh keys per trial it encrypts the given models and input batch exactly as the protocol does, evaluates
// soft voting and logit soft voting with the exact circuit (exactlr), and reports against the 256-bit plaintext
// replay of the same circuit:
//
//	e_eval, eps_i (client-key Enc(0) masks), e_out = e_eval + sum eps_i (measured directly; identity checked),
//	levels, log2 Q_l, message size, and B_obs = max over trials and votings of ||e_out||_2.
//
// From B_obs: b = ceil(log2 B_obs) + 1, sigma^2 = 200 * 2^(80 + 2b). With --flooding, every trial also runs the real
// owner response (encshare.OwnerRespond: exact discrete Gaussian share + Enc(pk_C, 0)) and reports the decoded error
// and decision agreement on the used slots. Use validation rows, never the test set (inputs: --inputs CSV).
//
//	go run ./cmd/diag_lr --dataset heart_disease --n 2 --inputs VAL.csv --trials 2 --out diag.json [--flooding exact-sigma2:S]
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"math/big"
	"os"
	"path/filepath"
	"runtime"
	"time"

	"logistic_regression/go_inference/exactlr"
	exp "logistic_regression/go_inference/experiments"
	"logistic_regression/go_inference/server"
	"secure-ensemble/pkg/encshare"
	"secure-ensemble/pkg/logistic"
	"secure-ensemble/pkg/measure"
	"secure-ensemble/pkg/serialization"

	"github.com/seunghu-kim/snu-mghe/mkckks"
	"github.com/seunghu-kim/snu-mghe/mkrlwe"
)

type voteRec struct {
	Voting string              `json:"voting"`
	Trial  int                 `json:"trial"`
	Err    exactlr.ErrorReport `json:"errors"`
	EvalMs float64             `json:"eval_ms"`
	Flood  *floodRec           `json:"flooded,omitempty"`
}

type floodRec struct {
	Flooding      string  `json:"flooding"`
	MaxAbsErr     float64 `json:"max_used_slot_abs_err"`
	DecisionFlips int     `json:"decision_flips_vs_reference"`
	MinRefMargin  float64 `json:"min_reference_margin"`
	HeadroomBits  float64 `json:"headroom_bits"`
}

func main() {
	ds := flag.String("dataset", "heart_disease", "wdbc | heart_disease | pima")
	n := flag.Int("n", 2, "owners")
	models := flag.String("models", "", "models JSON (default: data/<ds>/balanced/horizontal/<ds>_horizontal_n<n>_models.json)")
	inputs := flag.String("inputs", "", "validation input CSV (features..., label); required")
	voting := flag.String("voting", "both", "soft | logit | both")
	trials := flag.Int("trials", 1, "independent key generations")
	flood := flag.String("flooding", "", "optional owner flooding to check (pkg/measure.ParseFlooding)")
	dataDir := flag.String("data-dir", "logistic_regression/go_inference/data", "")
	out := flag.String("out", "", "output JSON")
	flag.Parse()
	if *inputs == "" || *out == "" {
		fmt.Fprintln(os.Stderr, "--inputs and --out are required")
		os.Exit(2)
	}
	cfg, ok := exp.DatasetBatchConfig(*ds)
	if !ok {
		check(fmt.Errorf("unknown dataset %s", *ds))
	}
	sSoft, sLogit, _ := server.Scaling(*ds)
	if *models == "" {
		*models = filepath.Join(*dataDir, *ds, "balanced", "horizontal", fmt.Sprintf("%s_horizontal_n%d_models.json", *ds, *n))
	}
	var ms []exactlr.Model
	b, err := os.ReadFile(*models)
	check(err)
	check(json.Unmarshal(b, &ms))
	if len(ms) < *n {
		check(fmt.Errorf("%s: %d models < n=%d", *models, len(ms), *n))
	}
	ms = ms[:*n]
	x, _, err := logistic.LoadTestData(*inputs, cfg.FeatureDim, cfg.SampleCount)
	check(err)
	rots := exp.Rotations(cfg)
	p, err := exactlr.Params(cfg, rots)
	check(err)
	var fcfg mkrlwe.FloodingConfig
	if *flood != "" {
		fcfg, err = measure.ParseFlooding(*flood)
		check(err)
	}
	votings := []string{"soft", "logit"}
	if *voting != "both" {
		votings = []string{*voting}
	}
	used := make([]int, cfg.SampleCount)
	for i := range used {
		used[i] = i
	}
	refs := map[string][]*big.Float{}
	for _, v := range votings {
		s := sSoft
		if v == "logit" {
			s = sLogit
		}
		refs[v] = exactlr.Reference(cfg, p.Slots(), x, ms, v, s)
	}
	var recs []voteRec
	maxB := math.Inf(-1)
	for tr := 0; tr < *trials; tr++ {
		kg := mkckks.NewKeyGenerator(p)
		enc := mkckks.NewEncryptor(p)
		rlk := mkrlwe.NewRelinearizationKeySet(p.Parameters)
		rtk := mkrlwe.NewRotationKeySet()
		gen := func(id string) (*mkrlwe.SecretKey, *mkrlwe.PublicKey) {
			sk, pk := kg.GenKeyPair(id)
			rlk.AddRelinearizationKey(kg.GenRelinearizationKey(sk))
			for _, r := range rots {
				rtk.AddRotationKey(kg.GenRotationKey(r, sk))
			}
			return sk, pk
		}
		skC, pkC := gen("client")
		xb := logistic.CreateBatchedMatrix(x, cfg)
		ctX := exactlr.EncryptBig(p, enc, xb, exactlr.LogInScale, pkC)
		ev := exactlr.NewEvaluator(p, mkckks.NewEvaluator(p), rlk, rtk, cfg)
		var sks []*mkrlwe.SecretKey
		var zs []*mkckks.Ciphertext
		for i, m := range ms {
			sk, pk := gen(fmt.Sprintf("owner%d", i))
			sks = append(sks, sk)
			wv, bv := exactlr.ModelSlots(cfg, m.Weights, m.Intercept[0])
			zs = append(zs, ev.Linear(exactlr.EncryptBig(p, enc, wv, exactlr.LogInScale, pk),
				exactlr.EncryptBig(p, enc, bv, 2*exactlr.LogInScale, pk), ctX))
		}
		pkBytes, err := serialization.SerializePublicKey(pkC)
		check(err)
		for _, v := range votings {
			t0 := time.Now()
			var ct *mkckks.Ciphertext
			if v == "soft" {
				ct, err = ev.Soft(zs, sSoft)
			} else {
				ct, err = ev.Logit(zs, sLogit)
			}
			check(err)
			rec := voteRec{Voting: v, Trial: tr, EvalMs: measure.Ms(time.Since(t0))}
			rec.Err, err = exactlr.Measure(p, ct, refs[v], sks, skC, pkC, used)
			check(err)
			maxB = math.Max(maxB, rec.Err.EOutL2Log2)
			if *flood != "" {
				rec.Flood = floodCheck(p, fcfg, ct, sks, skC, pkBytes, refs[v], used, *flood)
			}
			recs = append(recs, rec)
			fmt.Printf("[diag %s n=%d %s trial %d] level %d e_eval l2 2^%.3f, e_out l2 2^%.3f (identity %v), slot err %.3g\n",
				*ds, *n, v, tr, rec.Err.Level, rec.Err.EEvalL2Log2, rec.Err.EOutL2Log2, rec.Err.IdentityOK, rec.Err.MaxSlotErrEval)
		}
	}
	bExp, sigma2 := exactlr.FloodingFromBobs(maxB)
	res := map[string]interface{}{
		"dataset": *ds, "n_owners": *n, "models": *models, "inputs": *inputs, "votings": votings, "trials": *trials,
		"profile": exactlr.Profile, "ckks": measure.DescribeParams(exactlr.Profile, p, rots), "out_level": exactlr.OutLevel(p),
		"scales": map[string]int{"log2_input_weight": exactlr.LogInScale, "log2_intercept": 2 * exactlr.LogInScale,
			"log2_output_exact": exactlr.LogOutScale},
		"scalings": map[string]float64{"soft": sSoft, "logit": sLogit}, "records": recs,
		"max_log2_B_obs": maxB, "b_exp": bExp, "q": 200, "kappa": 40, "sigma2": sigma2.String(),
		"flooding": "exact-sigma2:" + sigma2.String(),
		"note": "B_obs = ||e_out||_2 (client-key masks included, flooding excluded) at the exact output scale 2^90; " +
			"validation inputs only; diagnostic (secret keys), not the protocol path",
		"go": runtime.Version(), "created": time.Now().Format(time.RFC3339)}
	check(os.MkdirAll(filepath.Dir(*out), 0o755))
	j, _ := json.MarshalIndent(res, "", " ")
	check(os.WriteFile(*out, j, 0o644))
	fmt.Printf("max log2 B_obs %.4f -> b = %d, sigma2 = %s\nwritten %s\n", maxB, bExp, sigma2, *out)
}

func floodCheck(p mkckks.Parameters, cfg mkrlwe.FloodingConfig, ct *mkckks.Ciphertext, sks []*mkrlwe.SecretKey,
	skC *mkrlwe.SecretKey, pkBytes []byte, ref []*big.Float, used []int, label string) *floodRec {
	ctBytes, err := serialization.SerializeCiphertext(ct)
	check(err)
	cache := encshare.NewPublicKeyCache()
	resp := map[string]encshare.Response{}
	for _, sk := range sks {
		h0, h1, _, err := encshare.OwnerRespond(p, cfg, sk, ctBytes, pkBytes, cache)
		check(err)
		resp[sk.ID] = encshare.Response{H0: h0, H1: h1}
	}
	agg, err := encshare.Aggregate(p, ct, resp, skC.ID)
	check(err)
	set := mkrlwe.NewSecretKeySet()
	set.AddSecretKey(skC)
	v := mkckks.NewDecryptor(p).Decrypt(agg, set).Value
	r := &floodRec{Flooding: label, MinRefMargin: math.Inf(1)}
	for _, s := range used {
		f, _ := ref[s].Float64()
		r.MaxAbsErr = math.Max(r.MaxAbsErr, math.Abs(real(v[s])-f))
		r.MinRefMargin = math.Min(r.MinRefMargin, math.Abs(f-0.5))
		if (real(v[s]) > 0.5) != (f > 0.5) {
			r.DecisionFlips++
		}
	}
	// headroom at the output level: log2(Q_l / 2) - log2(2^90 max|m| + 12 sigma sqrt(n)) (12-sigma tail per owner sum)
	logQ, maxRef := 0.0, 0.0
	for i := 0; i <= ct.Level(); i++ {
		logQ += math.Log2(float64(p.RingQ().Modulus[i]))
	}
	for _, x := range ref {
		f, _ := x.Float64()
		maxRef = math.Max(maxRef, math.Abs(f))
	}
	r.HeadroomBits = (logQ - 1) - math.Log2(math.Exp2(exactlr.LogOutScale)*maxRef+12*cfg.Sigma*math.Sqrt(float64(len(sks))))
	return r
}

func check(err error) {
	if err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
}
