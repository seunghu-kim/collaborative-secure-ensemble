package experiments

// R1-3 (final): exact discrete Gaussian flooding (CKS20) on the REAL LR path,
// test-only profile LR-D60 (Delta = 2^60), heart_disease, n = 2 and n = 5.
//
//	EXACT_DG=1 go test -run TestLRExactGaussianFlooding -v -timeout 0
//
// (1) real gRPC runs (owners configured through SetFloodingConfig, encrypted-
//     share response): legacy baseline, exact sigma = 2^45, exact sigma = 2^46;
// (2) replay on the legacy run's evaluated ciphertexts: fresh exact flooding
//     shares + fresh Enc_pkC(0) per trial, CSP aggregation (encshare.Aggregate),
//     client decryption; wrap-around is checked exactly as the integer identity
//     centered(phase_C) == centered(full) + sum phi_i + sum eps_i (no reduction).
// Reference: the HE-friendly plaintext model (degree-15 logistic polynomial).
// Implementation-correctness / accuracy measurements only.

import (
	"encoding/json"
	"fmt"
	"math"
	"math/big"
	"os"
	"path/filepath"
	"testing"
	"time"

	"secure-ensemble/pkg/encshare"
	"secure-ensemble/pkg/serialization"

	"github.com/seunghu-kim/snu-mghe/mkckks"
	"github.com/seunghu-kim/snu-mghe/mkrlwe"
)

type outStats struct {
	errMax, errRms float64 // vs plaintext reference (output units)
	flips          int     // decision (> 0.5) disagreements with the reference
	minRefMargin   float64 // min |ref - 0.5|
	minGotMargin   float64 // min |got - 0.5|
	errAtMinMargin float64 // |got - ref| at the sample with the smallest reference margin
	risky          int     // samples with |got - ref| >= |ref - 0.5|
}

func lrOutStats(got []float64, ref []float64) outStats {
	s := outStats{minRefMargin: math.Inf(1), minGotMargin: math.Inf(1)}
	ss := 0.0
	for i, r := range ref {
		e := math.Abs(got[i] - r)
		s.errMax = math.Max(s.errMax, e)
		ss += e * e
		if (got[i] > 0.5) != (r > 0.5) {
			s.flips++
		}
		m := math.Abs(r - 0.5)
		if m < s.minRefMargin {
			s.minRefMargin, s.errAtMinMargin = m, e
		}
		s.minGotMargin = math.Min(s.minGotMargin, math.Abs(got[i]-0.5))
		if e >= m {
			s.risky++
		}
	}
	s.errRms = math.Sqrt(ss / float64(len(ref)))
	return s
}

type exactReplay struct {
	got                  []float64
	wraps                int
	maxPhaseBits         int
	logHalfQ             float64
	sumPhiRms, sumEpsRms float64 // log2
	tShareMs, tZeroMs    float64 // per owner
	tAggMs               float64
	errVsFull            float64 // max |client - full-key decryption| over used slots
}

func lrExactReplay(t *testing.T, p mkckks.Parameters, ct *mkckks.Ciphertext, sks []*mkrlwe.SecretKey,
	skC *mkrlwe.SecretKey, pkC *mkrlwe.PublicKey, cfg mkrlwe.FloodingConfig, S int) exactReplay {
	var r exactReplay
	ringQ := p.RingQ()
	l := ct.Level()
	all := mkrlwe.NewSecretKeySet()
	all.AddSecretKey(skC)
	for _, sk := range sks {
		all.AddSecretKey(sk)
	}
	dc := mkckks.NewDecryptor(p)
	full := paCentered(ringQ, l, dc.DecryptToPtxt(ct, all))
	fullVal := dc.Decrypt(ct, all).Value
	sum := make([]*big.Int, len(full))
	for j := range sum {
		sum[j] = new(big.Int).Set(full[j])
	}
	sumPhi, sumEps := make([]*big.Int, len(full)), make([]*big.Int, len(full))
	for j := range sumPhi {
		sumPhi[j], sumEps[j] = new(big.Int), new(big.Int)
	}
	resp := map[string]encshare.Response{}
	for _, sk := range sks {
		// timing of the owner-side steps on a separate decryptor (same cost as in paShareErrors)
		dec, err := mkckks.NewDecryptorWithFlooding(p, cfg)
		if err != nil {
			t.Fatal(err)
		}
		t0 := time.Now()
		d := dec.GenShare(ct, sk)
		r.tShareMs += ms(time.Since(t0))
		t1 := time.Now()
		if _, err := dec.EncryptShareForClient(ct, d, pkC); err != nil {
			t.Fatal(err)
		}
		r.tZeroMs += ms(time.Since(t1))
		// the share actually aggregated, with its exact phi_i and eps_i
		phi, eps, sh := paShareErrors(t, p, ct, sk, skC, pkC, cfg)
		sumPhi, sumEps = paAdd(sumPhi, phi), paAdd(sumEps, eps)
		b0, _ := serialization.SerializePoly(sh.H0)
		b1, _ := serialization.SerializePoly(sh.H1)
		resp[sk.ID] = encshare.Response{H0: b0, H1: b1}
	}
	r.tShareMs /= float64(len(sks))
	r.tZeroMs /= float64(len(sks))
	t2 := time.Now()
	agg, err := encshare.Aggregate(p, ct, resp, skC.ID)
	if err != nil {
		t.Fatal(err)
	}
	r.tAggMs = ms(time.Since(t2))
	sC := mkrlwe.NewSecretKeySet()
	sC.AddSecretKey(skC)
	phC := paCentered(ringQ, l, dc.DecryptToPtxt(agg, sC))
	for j := range sum {
		sum[j].Add(sum[j], sumPhi[j])
		sum[j].Add(sum[j], sumEps[j])
		if phC[j].Cmp(sum[j]) != 0 {
			r.wraps++
		}
		if b := new(big.Int).Abs(sum[j]).BitLen(); b > r.maxPhaseBits {
			r.maxPhaseBits = b
		}
	}
	for i := 0; i <= l; i++ {
		r.logHalfQ += math.Log2(float64(ringQ.Modulus[i]))
	}
	r.logHalfQ--
	gap := p.N() / 2 / p.Slots()
	r.sumPhiRms, r.sumEpsRms = paStats(sumPhi, gap).rms, paStats(sumEps, gap).rms
	v := dc.Decrypt(agg, sC).Value
	r.got = make([]float64, S)
	for i := 0; i < S; i++ {
		r.got[i] = real(v[i])
		r.errVsFull = math.Max(r.errVsFull, math.Abs(real(v[i])-real(fullVal[i])))
	}
	return r
}

func TestLRExactGaussianFlooding(t *testing.T) {
	if os.Getenv("EXACT_DG") != "1" {
		t.Skip("set EXACT_DG=1")
	}
	dataset := "heart_disease"
	trials := 5
	exact45 := mkrlwe.ExactDiscreteGaussianFloodingConfigPow2(45)
	exact46 := mkrlwe.ExactDiscreteGaussianFloodingConfigPow2(46)
	// EXACT_DG_SMOKE=1: minimal post-optimization smoke test (n=2; legacy,
	// exact 2^45 with the default worker count, exact 2^45 with one worker;
	// one replay trial at 2^45).
	smoke := os.Getenv("EXACT_DG_SMOKE") == "1"
	ns := []int{2, 5}
	realRuns := []exactRun{{mkrlwe.LegacyFloodingConfig(), 0}, {exact45, 0}, {exact46, 0}}
	replayCfgs := []mkrlwe.FloodingConfig{exact45, exact46}
	if smoke {
		trials, ns = 1, []int{2}
		realRuns = []exactRun{{mkrlwe.LegacyFloodingConfig(), 0}, {exact45, 0}, {exact45, 1}}
		replayCfgs = []mkrlwe.FloodingConfig{exact45}
	}
	t.Logf("CSV,app,profile,n,output,stage,flooding,trial,out_level,out_logscale,err_max,err_rms,err_max_log2,err_rms_log2,flips,samples,min_ref_margin,min_got_margin,err_at_min_margin,risky," +
		"wraps,max_phase_bits,log2_halfQ,headroom_bits,sum_phi_rms_log2,sum_eps_rms_log2,err_vs_fullkey_max_log2,t_owner_share_ms,t_owner_zeroenc_ms,t_owner_handler_ms,t_csp_agg_ms,runtime_s,peak_rss_mib")
	for _, n := range ns {
		config := ExperimentConfig{DataSet: dataset, PartyCount: n, Split: "horizontal", Imbalance: "balanced",
			BatchConfig: datasetConfigs[dataset], CSPAddress: "localhost:50051"}
		path := filepath.Join("data", dataset, config.Imbalance, config.Split, fmt.Sprintf("%s_%s_n%d_models.json", dataset, config.Split, n))
		raw, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		var models []ModelParams
		if err := json.Unmarshal(raw, &models); err != nil {
			t.Fatal(err)
		}
		x, _, err := loadTestData(config)
		if err != nil {
			t.Fatal(err)
		}
		S := config.BatchConfig.SampleCount
		sc := smokeScaling[dataset]
		pSoft, pLogit := make([]float64, S), make([]float64, S)
		for s := 0; s < S; s++ {
			sum := 0.0
			for _, m := range models {
				z := m.Intercept[0]
				for f := 0; f < config.BatchConfig.FeatureDim; f++ {
					z += m.Weights[f] * x[f][s]
				}
				pSoft[s] += evalPoly(logisticPolyCoefs, z/sc[0]) / float64(n)
				sum += z
			}
			pLogit[s] = evalPoly(logisticPolyCoefs, sum/sc[1])
		}
		refs := map[string][]float64{"soft": pSoft, "logit": pLogit}
		mkParams := lrCandidateParams(t, "LR-D60", config)
		t.Logf("PARAMS LR-D60 n=%d: %s", n, describeParams(mkParams))

		var sks []*mkrlwe.SecretKey
		var skC *mkrlwe.SecretKey
		var pkC *mkrlwe.PublicKey
		var evalByKind map[string]*mkckks.Ciphertext
		for ri, rr := range realRuns {
			cfg := rr.cfg
			prevW := mkrlwe.ExactGaussianWorkers
			mkrlwe.ExactGaussianWorkers = rr.workers
			r := runLREncrypted(t, config, mkParams, cfg)
			mkrlwe.ExactGaussianWorkers = prevW
			rsks := make([]*mkrlwe.SecretKey, n)
			for i, o := range r.owners {
				rsks[i] = clientSecretKey(o)
			}
			rskC := clientSecretKey(r.cl)
			all := mkrlwe.NewSecretKeySet()
			all.AddSecretKey(rskC)
			for _, sk := range rsks {
				all.AddSecretKey(sk)
			}
			byKind := map[string]*mkckks.Ciphertext{}
			for _, ct := range r.evalCts {
				v := mkckks.NewDecryptor(mkParams).Decrypt(ct, all).Value
				es, _ := slotStats(v, pSoft)
				el, _ := slotStats(v, pLogit)
				if es < el {
					byKind["soft"] = ct
				} else {
					byKind["logit"] = ct
				}
			}
			if len(byKind) != 2 || len(r.evalCts) != 2 {
				t.Fatalf("could not separate soft/logit evaluated ciphertexts (%d captured)", len(r.evalCts))
			}
			if ri == 0 {
				sks, skC, evalByKind = rsks, rskC, byKind
				if pkC, err = serialization.DeserializePublicKey(r.pkBytes, mkParams.Parameters); err != nil {
					t.Fatal(err)
				}
			}
			for _, out := range []string{"soft", "logit"} {
				got := r.soft
				if out == "logit" {
					got = r.logit
				}
				st := lrOutStats(got, refs[out])
				t.Logf("CSV,LR,LR-D60,%d,%s,real-grpc,%s,0,%d,%.6f,%.4g,%.4g,%.2f,%.2f,%d,%d,%.4g,%.4g,%.4g,%d,,,,,,,,,,%.1f,,%.1f,%.0f",
					n, out, rr.label(), byKind[out].Level(), math.Log2(byKind[out].Scale), st.errMax, st.errRms, lg2(st.errMax), lg2(st.errRms),
					st.flips, S, st.minRefMargin, st.minGotMargin, st.errAtMinMargin, st.risky, meanMs(r.tap.handlers), r.runtime.Seconds(), vmHWM())
			}
		}
		for _, cfg := range replayCfgs {
			for _, out := range []string{"soft", "logit"} {
				ct := evalByKind[out]
				for tr := 0; tr < trials; tr++ {
					rp := lrExactReplay(t, mkParams, ct, sks, skC, pkC, cfg, S)
					st := lrOutStats(rp.got, refs[out])
					t.Logf("CSV,LR,LR-D60,%d,%s,replay,%s,%d,%d,%.6f,%.4g,%.4g,%.2f,%.2f,%d,%d,%.4g,%.4g,%.4g,%d,%d,%d,%.1f,%.1f,%.2f,%.2f,%.2f,%.1f,%.1f,,%.1f,,%.0f",
						n, out, fcfg(cfg), tr, ct.Level(), math.Log2(ct.Scale), st.errMax, st.errRms, lg2(st.errMax), lg2(st.errRms),
						st.flips, S, st.minRefMargin, st.minGotMargin, st.errAtMinMargin, st.risky,
						rp.wraps, rp.maxPhaseBits, rp.logHalfQ, rp.logHalfQ-float64(rp.maxPhaseBits), rp.sumPhiRms, rp.sumEpsRms, lg2(rp.errVsFull),
						rp.tShareMs, rp.tZeroMs, rp.tAggMs, vmHWM())
					if rp.wraps != 0 {
						t.Errorf("n=%d %s %v trial %d: %d coefficients wrapped", n, out, cfg, tr, rp.wraps)
					}
				}
			}
		}
	}
}

// exactRun is one real gRPC run: flooding configuration and the exact
// sampler's worker count (0 = package default).
type exactRun struct {
	cfg     mkrlwe.FloodingConfig
	workers int
}

func (r exactRun) label() string {
	if r.cfg.Distribution != mkrlwe.FloodingDiscreteGaussianExact {
		return fcfg(r.cfg)
	}
	w := "default-workers"
	if r.workers > 0 {
		w = fmt.Sprintf("%d-worker", r.workers)
	}
	return fcfg(r.cfg) + "[" + w + "]"
}
