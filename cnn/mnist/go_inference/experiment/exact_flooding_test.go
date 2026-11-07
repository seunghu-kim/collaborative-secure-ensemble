package mnist_ensemble

// R1-3 (final): exact discrete Gaussian flooding (CKS20) on the REAL MNIST
// path, test-only profile MNIST-N15-D60 (Delta = 2^60), n = 2 owners, the
// first 8 test inputs.
//
//	EXACT_DG=1 go test -run TestMNISTExactGaussianFlooding -v -timeout 0
//
// (1) real gRPC runs (owners configured through SetFloodingConfig, encrypted-
//     share response): legacy baseline, exact sigma = 2^49, exact sigma = 2^50;
// (2) replay on the legacy run's evaluated ciphertexts with fresh exact
//     flooding shares and fresh Enc_pkC(0); wrap-around is checked exactly as
//     centered(phase_C) == centered(full) + sum phi_i + sum eps_i.
// Reference: plainScores (HE-friendly plaintext model, square activation).
// Implementation-correctness / accuracy measurements only.

import (
	"math"
	"math/big"
	"os"
	"testing"
	"time"

	"cnn/mnist/go_inference/client"
	"secure-ensemble/pkg/encshare"
	ser "secure-ensemble/pkg/serialization"

	"github.com/seunghu-kim/snu-mghe/mkckks"
	"github.com/seunghu-kim/snu-mghe/mkrlwe"
)

type mScoreStats struct {
	errMax, errRms float64
	agree          bool
	refMargin      float64 // top1 - top2 of the reference
	gotMargin      float64 // top1 - top2 of the decrypted scores (by the decrypted ranking)
}

func top2(v []float64) (int, float64) {
	b, s, bi := math.Inf(-1), math.Inf(-1), -1
	for i, x := range v {
		if x > b {
			b, s, bi = x, b, i
		} else if x > s {
			s = x
		}
	}
	return bi, b - s
}

func mScore(got []float64, ref []float64) mScoreStats {
	var st mScoreStats
	ss := 0.0
	for c := 0; c < 10; c++ {
		e := math.Abs(got[c] - ref[c])
		st.errMax = math.Max(st.errMax, e)
		ss += e * e
	}
	st.errRms = math.Sqrt(ss / 10)
	gi, gm := top2(got[:10])
	ri, rm := top2(ref[:10])
	st.agree, st.refMargin, st.gotMargin = gi == ri, rm, gm
	return st
}

type mExact struct {
	got                  []float64
	wraps, maxPhaseBits  int
	logHalfQ             float64
	sumPhiRms, sumEpsRms float64
	tShareMs, tZeroMs    float64
	errVsFull            float64
}

func mnistExactReplay(t *testing.T, p mkckks.Parameters, ct *mkckks.Ciphertext, sks []*mkrlwe.SecretKey,
	skC *mkrlwe.SecretKey, pkC *mkrlwe.PublicKey, cfg mkrlwe.FloodingConfig) mExact {
	var r mExact
	ringQ := p.RingQ()
	l := ct.Level()
	all := mkrlwe.NewSecretKeySet()
	all.AddSecretKey(skC)
	for _, sk := range sks {
		all.AddSecretKey(sk)
	}
	dc := mkckks.NewDecryptor(p)
	full := maCentered(ringQ, l, dc.DecryptToPtxt(ct, all))
	fullVal := dc.Decrypt(ct, all).Value
	sumPhi, sumEps := make([]*big.Int, len(full)), make([]*big.Int, len(full))
	for j := range sumPhi {
		sumPhi[j], sumEps[j] = new(big.Int), new(big.Int)
	}
	resp := map[string]encshare.Response{}
	for _, sk := range sks {
		dec, err := mkckks.NewDecryptorWithFlooding(p, cfg)
		if err != nil {
			t.Fatal(err)
		}
		t0 := time.Now()
		d := dec.GenShare(ct, sk)
		r.tShareMs += mMs(time.Since(t0))
		t1 := time.Now()
		if _, err := dec.EncryptShareForClient(ct, d, pkC); err != nil {
			t.Fatal(err)
		}
		r.tZeroMs += mMs(time.Since(t1))
		phi, eps, sh := maShareErrors(t, p, ct, sk, skC, pkC, cfg)
		sumPhi, sumEps = maAdd(sumPhi, phi), maAdd(sumEps, eps)
		b0, _ := ser.SerializePoly(sh.H0)
		b1, _ := ser.SerializePoly(sh.H1)
		resp[sk.ID] = encshare.Response{H0: b0, H1: b1}
	}
	r.tShareMs /= float64(len(sks))
	r.tZeroMs /= float64(len(sks))
	agg, err := encshare.Aggregate(p, ct, resp, skC.ID)
	if err != nil {
		t.Fatal(err)
	}
	sC := mkrlwe.NewSecretKeySet()
	sC.AddSecretKey(skC)
	phC := maCentered(ringQ, l, dc.DecryptToPtxt(agg, sC))
	for j := range full {
		s := new(big.Int).Add(full[j], sumPhi[j])
		s.Add(s, sumEps[j])
		if phC[j].Cmp(s) != 0 {
			r.wraps++
		}
		if b := new(big.Int).Abs(s).BitLen(); b > r.maxPhaseBits {
			r.maxPhaseBits = b
		}
	}
	for i := 0; i <= l; i++ {
		r.logHalfQ += math.Log2(float64(ringQ.Modulus[i]))
	}
	r.logHalfQ--
	gap := p.N() / 2 / p.Slots()
	r.sumPhiRms, r.sumEpsRms = maStats(sumPhi, gap).rms, maStats(sumEps, gap).rms
	v := dc.Decrypt(agg, sC).Value
	r.got = make([]float64, 10)
	for c := 0; c < 10; c++ {
		r.got[c] = real(v[c])
		r.errVsFull = math.Max(r.errVsFull, math.Abs(real(v[c])-real(fullVal[c])))
	}
	return r
}

func TestMNISTExactGaussianFlooding(t *testing.T) {
	if os.Getenv("EXACT_DG") != "1" {
		t.Skip("set EXACT_DG=1")
	}
	const nIn = 8
	trials := 3
	config := ExperimentConfig{NumDataOwners: 2, NumTestSamples: nIn, Distribution: "balanced"}
	var models []mnistModel
	for i := 0; i < config.NumDataOwners; i++ {
		w1, b1, w2, b2, err := loadModelParams(config, i)
		if err != nil {
			t.Fatal(err)
		}
		models = append(models, mnistModel{w1, w2, b1, b2})
	}
	loader, _ := client.NewClient("loader", setupParameters(), "127.0.0.1:1")
	var inputs [][]float64
	var labels []int
	var plain [][]float64
	for i := 0; i < nIn; i++ {
		x, y, err := loader.LoadTestData(i)
		if err != nil {
			t.Fatal(err)
		}
		inputs, labels = append(inputs, x), append(labels, y)
		plain = append(plain, plainScores(models, x))
	}
	mkParams := mnistCandidateParams(t, "MNIST-N15-D60")
	t.Logf("PARAMS MNIST-N15-D60: %s", describeMNISTParams(mkParams))
	exact49 := mkrlwe.ExactDiscreteGaussianFloodingConfigPow2(49)
	exact50 := mkrlwe.ExactDiscreteGaussianFloodingConfigPow2(50)
	// EXACT_DG_SMOKE=1: minimal post-optimization smoke test (legacy, exact
	// 2^49 with the default worker count, exact 2^49 with one worker; one
	// replay trial at 2^49).
	type exactRun struct {
		cfg     mkrlwe.FloodingConfig
		workers int
	}
	realRuns := []exactRun{{mkrlwe.LegacyFloodingConfig(), 0}, {exact49, 0}, {exact50, 0}}
	replayCfgs := []mkrlwe.FloodingConfig{exact49, exact50}
	if os.Getenv("EXACT_DG_SMOKE") == "1" {
		trials = 1
		realRuns = []exactRun{{mkrlwe.LegacyFloodingConfig(), 0}, {exact49, 0}, {exact49, 1}}
		replayCfgs = []mkrlwe.FloodingConfig{exact49}
	}
	label := func(r exactRun) string {
		if r.cfg.Distribution != mkrlwe.FloodingDiscreteGaussianExact {
			return mcfg(r.cfg)
		}
		if r.workers > 0 {
			return mcfg(r.cfg) + "[1-worker]"
		}
		return mcfg(r.cfg) + "[default-workers]"
	}
	t.Logf("CSV,app,profile,n,input,stage,flooding,trial,label,ref_pred,got_pred,agree,ref_margin,got_margin,err_max,err_rms,err_max_log2,err_rms_log2," +
		"out_level,out_logscale,wraps,max_phase_bits,log2_halfQ,headroom_bits,sum_phi_rms_log2,sum_eps_rms_log2,err_vs_fullkey_max_log2,t_owner_share_ms,t_owner_zeroenc_ms,t_owner_handler_ms,runtime_s,peak_rss_mib")

	var base mnistEncRun
	var sks []*mkrlwe.SecretKey
	var skC *mkrlwe.SecretKey
	var pkC *mkrlwe.PublicKey
	for ri, rr := range realRuns {
		cfg := rr.cfg
		prevW := mkrlwe.ExactGaussianWorkers
		mkrlwe.ExactGaussianWorkers = rr.workers
		r := runMNISTEncrypted(t, config, mkParams, cfg, inputs)
		mkrlwe.ExactGaussianWorkers = prevW
		if len(r.evalCts) != nIn || len(r.scores) != nIn {
			t.Fatalf("captured %d evaluated ciphertexts, %d results", len(r.evalCts), len(r.scores))
		}
		if ri == 0 {
			base = r
			sks = make([]*mkrlwe.SecretKey, len(r.owners))
			for i, o := range r.owners {
				sks[i] = mnistClientSK(o)
			}
			skC = mnistClientSK(r.cl)
			var err error
			if pkC, err = ser.DeserializePublicKey(r.pkBytes, mkParams.Parameters); err != nil {
				t.Fatal(err)
			}
		}
		agree := 0
		for in := 0; in < nIn; in++ {
			st := mScore(r.scores[in], plain[in])
			if st.agree {
				agree++
			}
			gp, _ := top2(r.scores[in][:10])
			rp, _ := top2(plain[in])
			ct := r.evalCts[in]
			t.Logf("CSV,MNIST,MNIST-N15-D60,2,%d,real-grpc,%s,0,%d,%d,%d,%v,%.4g,%.4g,%.4g,%.4g,%.2f,%.2f,%d,%.6f,,,,,,,,,,%.1f,%.1f,%.0f",
				in, label(rr), labels[in], rp, gp, st.agree, st.refMargin, st.gotMargin, st.errMax, st.errRms, mlg(st.errMax), mlg(st.errRms),
				ct.Level(), math.Log2(ct.Scale), mMeanMs(r.tap.handlers), r.runtime.Seconds(), mPeakRSS())
		}
		t.Logf("real-grpc %s: prediction agreement with plaintext %d/%d", label(rr), agree, nIn)
	}
	for _, cfg := range replayCfgs {
		for tr := 0; tr < trials; tr++ {
			agree := 0
			for in := 0; in < nIn; in++ {
				ct := base.evalCts[in]
				rp := mnistExactReplay(t, mkParams, ct, sks, skC, pkC, cfg)
				st := mScore(rp.got, plain[in])
				if st.agree {
					agree++
				}
				gp, _ := top2(rp.got)
				rpred, _ := top2(plain[in])
				t.Logf("CSV,MNIST,MNIST-N15-D60,2,%d,replay,%s,%d,%d,%d,%d,%v,%.4g,%.4g,%.4g,%.4g,%.2f,%.2f,%d,%.6f,%d,%d,%.1f,%.1f,%.2f,%.2f,%.2f,%.1f,%.1f,,,%.0f",
					in, mcfg(cfg), tr, labels[in], rpred, gp, st.agree, st.refMargin, st.gotMargin, st.errMax, st.errRms, mlg(st.errMax), mlg(st.errRms),
					ct.Level(), math.Log2(ct.Scale), rp.wraps, rp.maxPhaseBits, rp.logHalfQ, rp.logHalfQ-float64(rp.maxPhaseBits),
					rp.sumPhiRms, rp.sumEpsRms, mlg(rp.errVsFull), rp.tShareMs, rp.tZeroMs, mPeakRSS())
				if rp.wraps != 0 {
					t.Errorf("%v trial %d input %d: %d coefficients wrapped", cfg, tr, in, rp.wraps)
				}
			}
			t.Logf("replay %s trial %d: prediction agreement with plaintext %d/%d", mcfg(cfg), tr, agree, nIn)
		}
	}
}
