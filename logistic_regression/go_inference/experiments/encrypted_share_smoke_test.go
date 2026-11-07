package experiments

// R1-3 v4, Section 5.B/6: encrypted-share response on the REAL LR pipeline.
//
// Run with: ENC_SHARE=1 go test -run TestLREncryptedShareSmoke -v -timeout 0
//
// (1) real gRPC run: CSP, owners and client exchange (h_i0, h_i1) through
//     PerformEncryptedPartialDecryptionShare; owner servers carry a TEST-ONLY
//     interceptor that records the evaluated ciphertext, payload sizes and
//     handler time. The protocol code itself logs nothing.
// (2) paired replay on the SAME evaluated ciphertext: for each flooding
//     configuration the same d_i = c_i*s_i + phi_i is aggregated
//     (a) raw (internal diagnostic control, AggregateSharesAndDrop) and
//     (b) re-encrypted (EncryptShareForClient + encshare.Aggregate),
//     so phase(b) - phase(a) = sum_i eps_zero_i exactly, and
//     phase(a) - full-key phase = sum_i phi_i exactly.
// Secret keys are read by reflection for the ground-truth harness only.
// Empirical correctness/cost measurements; not evidence of a security property.

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"math/cmplx"
	"net"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"logistic_regression/go_inference/client"
	"logistic_regression/go_inference/dataowner"
	pb "logistic_regression/go_inference/proto"
	"secure-ensemble/pkg/encshare"
	"secure-ensemble/pkg/serialization"

	"github.com/seunghu-kim/snu-mghe/mkckks"
	"github.com/seunghu-kim/snu-mghe/mkrlwe"
	"github.com/ldsec/lattigo/v2/ring"
	"google.golang.org/grpc"
)

// ---- test-only owner tap ----------------------------------------------------

type ownerTap struct {
	mu       sync.Mutex
	ctBytes  [][]byte // evaluated ciphertexts seen by this owner, arrival order
	pkBytes  []byte
	ctLen    []int
	pkLen    []int
	h0Len    []int
	h1Len    []int
	handlers []time.Duration
}

func startTappedOwner(o *dataowner.DataOwner, addr string, tap *ownerTap) (func(), error) {
	lis, err := net.Listen("tcp", addr)
	if err != nil {
		return nil, err
	}
	icpt := func(ctx context.Context, req interface{}, info *grpc.UnaryServerInfo, h grpc.UnaryHandler) (interface{}, error) {
		start := time.Now()
		resp, err := h(ctx, req)
		el := time.Since(start)
		if r, ok := req.(*pb.PartialDecryptionRequest); ok && tap != nil {
			tap.mu.Lock()
			tap.ctBytes = append(tap.ctBytes, r.EncryptedResult)
			tap.pkBytes = r.ClientPublicKey
			tap.ctLen = append(tap.ctLen, len(r.EncryptedResult))
			tap.pkLen = append(tap.pkLen, len(r.ClientPublicKey))
			if s, ok := resp.(*pb.EncryptedPartialDecryptionShareResponse); ok && err == nil {
				tap.h0Len = append(tap.h0Len, len(s.H0))
				tap.h1Len = append(tap.h1Len, len(s.H1))
			}
			tap.handlers = append(tap.handlers, el)
			tap.mu.Unlock()
		}
		return resp, err
	}
	maxSize := 1024 * 1024 * 1024 * 4
	srv := grpc.NewServer(grpc.MaxRecvMsgSize(maxSize), grpc.MaxSendMsgSize(maxSize), grpc.UnaryInterceptor(icpt))
	pb.RegisterDataOwnerServiceServer(srv, dataowner.NewDataOwnerServer(o))
	go srv.Serve(lis)
	return func() { srv.Stop(); lis.Close() }, nil
}

type lrEncRun struct {
	soft, logit []float64
	finalSoft   *mkckks.Ciphertext // as returned to the client
	evalCts     []*mkckks.Ciphertext
	evalBytes   [][]byte
	pkBytes     []byte
	owners      []*dataowner.DataOwner
	cl          *client.Client
	tap         *ownerTap // owner0
	runtime     time.Duration
}

func runLREncrypted(t *testing.T, config ExperimentConfig, mkParams mkckks.Parameters, cfg mkrlwe.FloodingConfig) lrEncRun {
	start := time.Now()
	var cap capturedResult
	srv, err := startCapturingServer(config, mkParams, &cap)
	if err != nil {
		t.Fatal(err)
	}
	var cleanups []func()
	defer func() {
		for _, c := range cleanups {
			c()
		}
		stopServer(srv)
		time.Sleep(300 * time.Millisecond)
	}()
	r := lrEncRun{tap: &ownerTap{}}
	ids := make([]string, config.PartyCount)
	for i := range ids {
		ids[i] = fmt.Sprintf("owner%d", i)
		addr := fmt.Sprintf("localhost:%d", 50052+i)
		o, err := dataowner.NewDataOwner(ids[i], config.DataSet, mkParams, config.BatchConfig, config.CSPAddress)
		if err != nil {
			t.Fatal(err)
		}
		if err := o.SetFloodingConfig(cfg); err != nil {
			t.Fatalf("SetFloodingConfig(%v): %v", cfg, err)
		}
		if err := o.GenerateKeys(); err != nil {
			t.Fatal(err)
		}
		var tap *ownerTap
		if i == 0 {
			tap = r.tap
		}
		c, err := startTappedOwner(o, addr, tap)
		if err != nil {
			t.Fatal(err)
		}
		cleanups = append(cleanups, c)
		if err := srv.cspServer.ConnectToDataOwner(ids[i], addr); err != nil {
			t.Fatal(err)
		}
		r.owners = append(r.owners, o)
	}
	if err := enrollModels(r.owners, config); err != nil {
		t.Fatal(err)
	}
	cl, err := client.NewClient("client", config.DataSet, mkParams, config.BatchConfig, ids, config.CSPAddress)
	if err != nil {
		t.Fatal(err)
	}
	if err := cl.GenerateKeys(); err != nil {
		t.Fatal(err)
	}
	testData, _, err := loadTestData(config)
	if err != nil {
		t.Fatal(err)
	}
	soft, logit, err := cl.RequestInference(testData)
	if err != nil {
		t.Fatal(err)
	}
	r.runtime = time.Since(start)
	n := config.BatchConfig.SampleCount
	r.soft, r.logit = make([]float64, n), make([]float64, n)
	for i := 0; i < n; i++ {
		r.soft[i], r.logit[i] = real(soft.Value[i]), real(logit.Value[i])
	}
	r.cl, r.finalSoft = cl, cap.soft
	r.pkBytes = r.tap.pkBytes
	for _, b := range r.tap.ctBytes {
		ct, err := serialization.DeserializeCiphertext(b, mkParams)
		if err != nil {
			t.Fatal(err)
		}
		r.evalCts = append(r.evalCts, ct)
		r.evalBytes = append(r.evalBytes, b)
	}
	return r
}

// ---- paired replay ------------------------------------------------------------

type replayStats struct {
	raw, enc, full                 []complex128
	phiMax, phiRms, epsMax, epsRms float64 // log2, coefficient units, centered exact
	identity                       bool
	aggLevel                       int
	tShare, tZero, tAggRaw, tAggEn time.Duration
	bRaw, bH0, bH1                 int
}

func pairedReplay(t *testing.T, p mkckks.Parameters, ct *mkckks.Ciphertext, sks []*mkrlwe.SecretKey,
	skC *mkrlwe.SecretKey, pkC *mkrlwe.PublicKey, cfg mkrlwe.FloodingConfig) replayStats {
	var st replayStats
	level := ct.Level()
	ringQ := p.RingQ()
	rawBytes := map[string][]byte{}
	resp := map[string]encshare.Response{}
	sumR0 := ringQ.NewPolyLvl(level) // sum (h_i0 - d_i) = sum r_i0
	sumR1 := ringQ.NewPolyLvl(level) // sum h_i1 = sum r_i1
	for _, sk := range sks {
		dec, err := mkckks.NewDecryptorWithFlooding(p, cfg)
		if err != nil {
			t.Fatal(err)
		}
		t0 := time.Now()
		d := dec.GenShare(ct, sk)
		b, _ := serialization.SerializePoly(d)
		st.tShare += time.Since(t0)
		rawBytes[sk.ID] = b
		st.bRaw = len(b)
		dCopy := ringQ.NewPolyLvl(level)
		ring.CopyValuesLvl(level, d, dCopy)

		t1 := time.Now()
		sh, err := dec.EncryptShareForClient(ct, d, pkC)
		if err != nil {
			t.Fatal(err)
		}
		b0, _ := serialization.SerializePoly(sh.H0)
		b1, _ := serialization.SerializePoly(sh.H1)
		st.tZero += time.Since(t1)
		st.bH0, st.bH1 = len(b0), len(b1)
		resp[sk.ID] = encshare.Response{H0: b0, H1: b1}
		r0 := ringQ.NewPolyLvl(level)
		ringQ.SubLvl(level, sh.H0, dCopy, r0)
		ringQ.AddLvl(level, sumR0, r0, sumR0)
		ringQ.AddLvl(level, sumR1, sh.H1, sumR1)
	}
	n := len(sks)
	st.tShare /= time.Duration(n)
	st.tZero /= time.Duration(n)

	// CSP: raw control (internal diagnostic only)
	t2 := time.Now()
	shares := map[string]*ring.Poly{}
	for id, b := range rawBytes {
		pol, err := serialization.DeserializePoly(b, ringQ)
		if err != nil {
			t.Fatal(err)
		}
		shares[id] = pol
	}
	aggRaw := ct.CopyNew()
	mkckks.NewDecryptor(p).AggregateSharesAndDrop(aggRaw, shares)
	st.tAggRaw = time.Since(t2)
	// CSP: encrypted shares (protocol path)
	t3 := time.Now()
	aggEnc, err := encshare.Aggregate(p, ct, resp, skC.ID)
	if err != nil {
		t.Fatal(err)
	}
	st.tAggEn = time.Since(t3)
	st.aggLevel = aggEnc.Level()

	skSetC := mkrlwe.NewSecretKeySet()
	skSetC.AddSecretKey(skC)
	all := mkrlwe.NewSecretKeySet()
	all.AddSecretKey(skC)
	for _, sk := range sks {
		all.AddSecretKey(sk)
	}
	dc := mkckks.NewDecryptor(p)
	st.raw = dc.Decrypt(aggRaw, skSetC).Value
	st.enc = dc.Decrypt(aggEnc, skSetC).Value
	st.full = dc.Decrypt(ct, all).Value
	phRaw := dc.DecryptToPtxt(aggRaw, skSetC)
	phEnc := dc.DecryptToPtxt(aggEnc, skSetC)
	phFull := dc.DecryptToPtxt(ct, all)
	st.phiMax, st.phiRms = phaseDiffStats(p, level, phRaw, phFull)
	st.epsMax, st.epsRms = phaseDiffStats(p, level, phEnc, phRaw)

	// exact identity: phase(enc) - phase(raw) == sum r_i0 + (sum r_i1)*sC
	ids := mkrlwe.NewIDSet()
	ids.Add(skC.ID)
	z := mkckks.NewCiphertext(p, ids, level, ct.Scale)
	ring.CopyValuesLvl(level, sumR0, z.Value["0"])
	ring.CopyValuesLvl(level, sumR1, z.Value[skC.ID])
	sumEps := dc.DecryptToPtxt(z, skSetC)
	diff := ringQ.NewPolyLvl(level)
	ringQ.SubLvl(level, phEnc, phRaw, diff)
	st.identity = true
	for i := 0; i <= level && st.identity; i++ {
		for j := 0; j < ringQ.N; j++ {
			if diff.Coeffs[i][j] != sumEps.Coeffs[i][j] {
				st.identity = false
				break
			}
		}
	}
	return st
}

func slotStats(got []complex128, want []float64) (mx, rms float64) {
	for i, w := range want {
		e := math.Abs(real(got[i]) - w)
		if math.IsNaN(e) {
			return math.NaN(), math.NaN()
		}
		mx = math.Max(mx, e)
		rms += e * e
	}
	return mx, math.Sqrt(rms / float64(len(want)))
}

func maxAbsDiff(a, b []complex128, n int) float64 {
	m := 0.0
	for i := 0; i < n; i++ {
		m = math.Max(m, cmplx.Abs(a[i]-b[i]))
	}
	return m
}

func flipsVs(got []complex128, want []float64) int {
	f := 0
	for i, w := range want {
		if (real(got[i]) > 0.5) != (w > 0.5) {
			f++
		}
	}
	return f
}

// vmHWM returns the peak resident set size of this process in MiB (Linux).
func vmHWM() float64 {
	b, err := os.ReadFile("/proc/self/status")
	if err != nil {
		return math.NaN()
	}
	for _, l := range strings.Split(string(b), "\n") {
		if strings.HasPrefix(l, "VmHWM:") {
			f := strings.Fields(l)
			v, _ := strconv.ParseFloat(f[1], 64)
			return v / 1024
		}
	}
	return math.NaN()
}

func meanMs(d []time.Duration) float64 {
	if len(d) == 0 {
		return math.NaN()
	}
	s := 0.0
	for _, x := range d {
		s += float64(x.Microseconds()) / 1000
	}
	return s / float64(len(d))
}

// fcfg renders a flooding configuration without commas (CSV-safe).
func fcfg(c mkrlwe.FloodingConfig) string { return strings.ReplaceAll(c.String(), ", ", ";") }

func ms(d time.Duration) float64 { return float64(d.Microseconds()) / 1000 }

func TestLREncryptedShareSmoke(t *testing.T) {
	if os.Getenv("ENC_SHARE") != "1" {
		t.Skip("set ENC_SHARE=1")
	}
	dataset := "heart_disease"
	trials := 3
	plan := []struct {
		profile string
		real    []mkrlwe.FloodingConfig // configurations run end-to-end over gRPC
		replay  []mkrlwe.FloodingConfig // configurations replayed on the same evaluated ciphertexts
	}{
		{"LR-runner", []mkrlwe.FloodingConfig{mkrlwe.LegacyFloodingConfig()},
			[]mkrlwe.FloodingConfig{mkrlwe.LegacyFloodingConfig(), mkrlwe.WideGaussianFloodingConfig(20, 6),
				mkrlwe.WideGaussianFloodingConfig(25, 6), mkrlwe.WideGaussianFloodingConfig(30, 6), mkrlwe.UniformFloodingConfig(30)}},
		{"LR-D60", []mkrlwe.FloodingConfig{mkrlwe.LegacyFloodingConfig(), mkrlwe.WideGaussianFloodingConfig(45, 6)},
			[]mkrlwe.FloodingConfig{mkrlwe.LegacyFloodingConfig(), mkrlwe.WideGaussianFloodingConfig(40, 6),
				mkrlwe.WideGaussianFloodingConfig(45, 6), mkrlwe.WideGaussianFloodingConfig(47, 6),
				mkrlwe.WideGaussianFloodingConfig(49, 6), mkrlwe.UniformFloodingConfig(50), mkrlwe.UniformFloodingConfig(52)}},
	}
	t.Logf("CSV,app,profile,n,output,stage,flooding,trial,logN,logSlots,in_level,out_level,agg_level,out_logscale,out_logQ," +
		"sum_phi_max_log2,sum_phi_rms_log2,sum_eps_max_log2,sum_eps_rms_log2,identity_ok," +
		"err_full_max_log2,err_raw_max_log2,err_raw_rms_log2,err_enc_max_log2,err_enc_rms_log2,enc_vs_raw_used_max_log2,enc_vs_raw_all_max_log2," +
		"flips_raw,flips_enc,samples,min_margin,t_owner_share_ms,t_owner_zeroenc_ms,t_owner_handler_ms,t_csp_agg_raw_ms,t_csp_agg_enc_ms," +
		"bytes_raw_share,bytes_h0,bytes_h1,bytes_pk_per_request,bytes_ct_per_request,runtime_s,peak_rss_mib")

	for _, n := range []int{2, 5} {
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
		margin := func(v []float64) float64 {
			m := math.Inf(1)
			for _, p := range v {
				m = math.Min(m, math.Abs(p-0.5))
			}
			return m
		}
		refs := map[string][]float64{"soft": pSoft, "logit": pLogit}

		for _, pl := range plan {
			mkParams := lrCandidateParams(t, pl.profile, config)
			t.Logf("PARAMS %s n=%d: %s", pl.profile, n, describeParams(mkParams))
			var base lrEncRun
			var sks []*mkrlwe.SecretKey
			var skC *mkrlwe.SecretKey
			var pkC *mkrlwe.PublicKey
			var evalByKind map[string]*mkckks.Ciphertext
			for ri, cfg := range pl.real {
				r := runLREncrypted(t, config, mkParams, cfg)
				// identify the soft/logit evaluated ciphertexts by full-key decryption (ground truth)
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
					base, sks, skC, evalByKind = r, rsks, rskC, byKind
					var err error
					if pkC, err = serialization.DeserializePublicKey(r.pkBytes, mkParams.Parameters); err != nil {
						t.Fatal(err)
					}
					if pkC.ID != skC.ID {
						t.Fatalf("forwarded client key ID %q, client %q", pkC.ID, skC.ID)
					}
				}
				tp := r.tap
				if r.finalSoft == nil || len(r.finalSoft.Value) != 2 {
					t.Fatal("client did not receive a two-component (c0', cC') ciphertext")
				}
				for _, out := range []string{"soft", "logit"} {
					got := r.soft
					if out == "logit" {
						got = r.logit
					}
					c := make([]complex128, S)
					for i := range got {
						c[i] = complex(got[i], 0)
					}
					mx, rms := slotStats(c, refs[out])
					lvl := byKind[out].Level()
					aggLvl := -1
					if out == "soft" {
						aggLvl = r.finalSoft.Level()
					}
					lq := 0.0
					for i := 0; i <= lvl; i++ {
						lq += math.Log2(float64(mkParams.RingQ().Modulus[i]))
					}
					t.Logf("CSV,LR,%s,%d,%s,real-grpc,%s,0,%d,%d,%d,%d,%d,%.2f,%.1f,,,,,,,,,%.1f,%.1f,,,,%d,%d,%.4g,,,%.1f,,,,%d,%d,%d,%d,%.1f,%.0f",
						pl.profile, n, out, fcfg(cfg), mkParams.LogN(), mkParams.LogSlots(), mkParams.MaxLevel(), lvl, aggLvl, math.Log2(byKind[out].Scale), lq,
						lg2(mx), lg2(rms), flipsVs(c, refs[out]), S, margin(refs[out]), meanMs(tp.handlers),
						tp.h0Len[0], tp.h1Len[0], tp.pkLen[0], tp.ctLen[0], r.runtime.Seconds(), vmHWM())
				}
			}

			for _, out := range []string{"soft", "logit"} {
				ct := evalByKind[out]
				lvl := ct.Level()
				lq := 0.0
				for i := 0; i <= lvl; i++ {
					lq += math.Log2(float64(mkParams.RingQ().Modulus[i]))
				}
				for _, cfg := range pl.replay {
					for tr := 0; tr < trials; tr++ {
						st := pairedReplay(t, mkParams, ct, sks, skC, pkC, cfg)
						fm, _ := slotStats(st.full, refs[out])
						rm, rr := slotStats(st.raw, refs[out])
						em, er := slotStats(st.enc, refs[out])
						t.Logf("CSV,LR,%s,%d,%s,replay,%s,%d,%d,%d,%d,%d,%d,%.2f,%.1f,%.1f,%.1f,%.1f,%.1f,%v,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%d,%d,%d,%.4g,%.1f,%.1f,,%.1f,%.1f,%d,%d,%d,%d,%d,,%.0f",
							pl.profile, n, out, fcfg(cfg), tr, mkParams.LogN(), mkParams.LogSlots(), mkParams.MaxLevel(), lvl, st.aggLevel, math.Log2(ct.Scale), lq,
							st.phiMax, st.phiRms, st.epsMax, st.epsRms, st.identity,
							lg2(fm), lg2(rm), lg2(rr), lg2(em), lg2(er),
							lg2(maxAbsDiff(st.enc, st.raw, S)), lg2(maxAbsDiff(st.enc, st.raw, len(st.enc))),
							flipsVs(st.raw, refs[out]), flipsVs(st.enc, refs[out]), S, margin(refs[out]),
							ms(st.tShare), ms(st.tZero), ms(st.tAggRaw), ms(st.tAggEn),
							st.bRaw, st.bH0, st.bH1, len(base.pkBytes), len(base.evalBytes[0]), vmHWM())
						if !st.identity {
							t.Errorf("%s %s %v: ring identity violated", pl.profile, out, cfg)
						}
						if st.aggLevel != lvl {
							t.Errorf("aggregation changed the level %d -> %d", lvl, st.aggLevel)
						}
					}
				}
			}
		}
	}
}
