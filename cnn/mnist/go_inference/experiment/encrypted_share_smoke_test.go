package mnist_ensemble

// R1-3 v4, Section 5.B/6/7: encrypted-share response on the REAL MNIST pipeline
// (n = 2 owners, balanced). Run with:
//   ENC_SHARE=1 go test -run TestMNISTEncryptedShareSmoke -v -timeout 0
//
// (1) real gRPC runs through PerformEncryptedPartialDecryptionShare (first 2
//     inputs, then the 8 inputs), owner servers with a TEST-ONLY interceptor
//     recording the evaluated ciphertexts, payload sizes and handler time;
// (2) paired replay on the same evaluated ciphertexts: identical d_i (same
//     phi_i) aggregated raw (internal diagnostic control) and re-encrypted, so
//     phase(enc) - phase(raw) = sum eps_zero_i and phase(raw) - full = sum phi_i;
// (3) slot facts: values of the 8192 decoded slots other than the 10 scores
//     (full-key decryption, ground truth), and the change of ALL decoded slots
//     between the raw and the encrypted response.
// Secret keys are read by reflection for the ground-truth harness only.
// Empirical correctness/cost measurements; not evidence of a security property.

import (
	"context"
	"fmt"
	"math"
	"math/cmplx"
	"net"
	"os"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"cnn/mnist/go_inference/client"
	"cnn/mnist/go_inference/dataowner"
	pb "cnn/mnist/go_inference/proto"
	"cnn/mnist/go_inference/server"
	"secure-ensemble/pkg/encshare"
	ser "secure-ensemble/pkg/serialization"

	"github.com/seunghu-kim/snu-mghe/mkckks"
	"github.com/seunghu-kim/snu-mghe/mkrlwe"
	"github.com/ldsec/lattigo/v2/ring"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
)

type mTap struct {
	mu                       sync.Mutex
	ctBytes                  [][]byte
	pkBytes                  []byte
	ctLen, pkLen, h0Len, h1L []int
	handlers                 []time.Duration
}

// ownerProxy forwards the encrypted-share RPC to the real owner server and
// records sizes and the owner's own handler time (test-only).
type ownerProxy struct {
	pb.UnimplementedDataOwnerServiceServer
	up    pb.DataOwnerServiceClient
	tap   *mTap
	owner *dataowner.DataOwner
}

func (p *ownerProxy) PerformEncryptedPartialDecryptionShare(ctx context.Context, r *pb.PartialDecryptionRequest) (*pb.EncryptedPartialDecryptionShareResponse, error) {
	resp, err := p.up.PerformEncryptedPartialDecryptionShare(ctx, r)
	if p.tap != nil {
		p.tap.mu.Lock()
		p.tap.ctBytes = append(p.tap.ctBytes, r.EncryptedResult)
		p.tap.pkBytes = r.ClientPublicKey
		p.tap.ctLen = append(p.tap.ctLen, len(r.EncryptedResult))
		p.tap.pkLen = append(p.tap.pkLen, len(r.ClientPublicKey))
		if err == nil {
			p.tap.h0Len = append(p.tap.h0Len, len(resp.H0))
			p.tap.h1L = append(p.tap.h1L, len(resp.H1))
		}
		p.tap.handlers = append(p.tap.handlers, p.owner.GetTiming().PartialDecryptionTime)
		p.tap.mu.Unlock()
	}
	return resp, err
}

type mnistEncRun struct {
	scores   [][]float64
	final    []*mkckks.Ciphertext
	evalCts  []*mkckks.Ciphertext
	owners   []*dataowner.DataOwner
	cl       *client.Client
	tap      *mTap
	runtime  time.Duration
	pkBytes  []byte
	ctBytes0 int
}

func runMNISTEncrypted(t *testing.T, config ExperimentConfig, mkParams mkckks.Parameters, cfg mkrlwe.FloodingConfig, inputs [][]float64) mnistEncRun {
	start := time.Now()
	run := mnistEncRun{tap: &mTap{}}
	icpt := func(ctx context.Context, req interface{}, info *grpc.UnaryServerInfo, h grpc.UnaryHandler) (interface{}, error) {
		resp, err := h(ctx, req)
		if r, ok := resp.(*pb.InferenceResponse); ok && err == nil {
			if ct, derr := ser.DeserializeCiphertext(r.EncryptedResult, mkParams); derr == nil {
				run.final = append(run.final, ct)
			}
		}
		return resp, err
	}
	csp := server.NewCSPServer(mkParams)
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	maxSize := 1024 * 1024 * 1024 * 4
	gs := grpc.NewServer(grpc.MaxRecvMsgSize(maxSize), grpc.MaxSendMsgSize(maxSize), grpc.UnaryInterceptor(icpt))
	pb.RegisterCSPServiceServer(gs, csp)
	go gs.Serve(lis)
	defer gs.Stop()
	cspAddr := lis.Addr().String()

	for i := 0; i < config.NumDataOwners; i++ {
		id := fmt.Sprintf("owner%d", i)
		o, err := dataowner.NewDataOwner(id, mkParams, cspAddr)
		if err != nil {
			t.Fatal(err)
		}
		if err := o.SetFloodingConfig(cfg); err != nil {
			t.Fatalf("SetFloodingConfig(%v): %v", cfg, err)
		}
		if err := o.GenerateKeys(); err != nil {
			t.Fatal(err)
		}
		// real owner server (production StartServer), reached through a test-only
		// forwarding proxy that records requests/responses
		l2, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatal(err)
		}
		ownerAddr := l2.Addr().String()
		l2.Close()
		cleanup, err := o.StartServer(ownerAddr)
		if err != nil {
			t.Fatal(err)
		}
		defer cleanup()
		conn, err := grpc.Dial(ownerAddr, grpc.WithTransportCredentials(insecure.NewCredentials()),
			grpc.WithDefaultCallOptions(grpc.MaxCallRecvMsgSize(maxSize), grpc.MaxCallSendMsgSize(maxSize)))
		if err != nil {
			t.Fatal(err)
		}
		defer conn.Close()
		var tap *mTap
		if i == 0 {
			tap = run.tap
		}
		ol, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatal(err)
		}
		ps := grpc.NewServer(grpc.MaxRecvMsgSize(maxSize), grpc.MaxSendMsgSize(maxSize))
		pb.RegisterDataOwnerServiceServer(ps, &ownerProxy{up: pb.NewDataOwnerServiceClient(conn), tap: tap, owner: o})
		go ps.Serve(ol)
		defer ps.Stop()
		if err := csp.ConnectToDataOwner(id, ol.Addr().String()); err != nil {
			t.Fatal(err)
		}
		fc1w, fc1b, fc2w, fc2b, err := loadModelParams(config, i)
		if err != nil {
			t.Fatal(err)
		}
		if err := o.EnrollModel(fc1w, fc1b, fc2w, fc2b); err != nil {
			t.Fatal(err)
		}
		run.owners = append(run.owners, o)
	}
	defer csp.DisconnectAllDataOwners()
	cl, err := client.NewClient("client", mkParams, cspAddr)
	if err != nil {
		t.Fatal(err)
	}
	if err := cl.GenerateKeys(); err != nil {
		t.Fatal(err)
	}
	for _, x := range inputs {
		s, err := cl.RequestInference(x)
		if err != nil {
			t.Fatal(err)
		}
		run.scores = append(run.scores, s)
	}
	run.runtime = time.Since(start)
	run.cl = cl
	run.pkBytes = run.tap.pkBytes
	for _, b := range run.tap.ctBytes {
		ct, err := ser.DeserializeCiphertext(b, mkParams)
		if err != nil {
			t.Fatal(err)
		}
		run.evalCts = append(run.evalCts, ct)
	}
	if len(run.tap.ctBytes) > 0 {
		run.ctBytes0 = len(run.tap.ctBytes[0])
	}
	return run
}

type mReplay struct {
	raw, enc, full                 []complex128
	phiMax, phiRms, epsMax, epsRms float64
	identity                       bool
	aggLevel                       int
	tShare, tZero, tAggRaw, tAggEn time.Duration
	bRaw, bH0, bH1                 int
}

func mPairedReplay(t *testing.T, p mkckks.Parameters, ct *mkckks.Ciphertext, sks []*mkrlwe.SecretKey,
	skC *mkrlwe.SecretKey, pkC *mkrlwe.PublicKey, cfg mkrlwe.FloodingConfig) mReplay {
	var st mReplay
	level := ct.Level()
	ringQ := p.RingQ()
	rawBytes := map[string][]byte{}
	resp := map[string]encshare.Response{}
	sumR0, sumR1 := ringQ.NewPolyLvl(level), ringQ.NewPolyLvl(level)
	for _, sk := range sks {
		dec, err := mkckks.NewDecryptorWithFlooding(p, cfg)
		if err != nil {
			t.Fatal(err)
		}
		t0 := time.Now()
		d := dec.GenShare(ct, sk)
		b, _ := ser.SerializePoly(d)
		st.tShare += time.Since(t0)
		rawBytes[sk.ID], st.bRaw = b, len(b)
		dCopy := ringQ.NewPolyLvl(level)
		ring.CopyValuesLvl(level, d, dCopy)
		t1 := time.Now()
		sh, err := dec.EncryptShareForClient(ct, d, pkC)
		if err != nil {
			t.Fatal(err)
		}
		b0, _ := ser.SerializePoly(sh.H0)
		b1, _ := ser.SerializePoly(sh.H1)
		st.tZero += time.Since(t1)
		st.bH0, st.bH1 = len(b0), len(b1)
		resp[sk.ID] = encshare.Response{H0: b0, H1: b1}
		r0 := ringQ.NewPolyLvl(level)
		ringQ.SubLvl(level, sh.H0, dCopy, r0)
		ringQ.AddLvl(level, sumR0, r0, sumR0)
		ringQ.AddLvl(level, sumR1, sh.H1, sumR1)
	}
	st.tShare /= time.Duration(len(sks))
	st.tZero /= time.Duration(len(sks))
	t2 := time.Now()
	shares := map[string]*ring.Poly{}
	for id, b := range rawBytes {
		pol, err := ser.DeserializePoly(b, ringQ)
		if err != nil {
			t.Fatal(err)
		}
		shares[id] = pol
	}
	aggRaw := ct.CopyNew()
	mkckks.NewDecryptor(p).AggregateSharesAndDrop(aggRaw, shares)
	st.tAggRaw = time.Since(t2)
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
	phRaw, phEnc, phFull := dc.DecryptToPtxt(aggRaw, skSetC), dc.DecryptToPtxt(aggEnc, skSetC), dc.DecryptToPtxt(ct, all)
	st.phiMax, st.phiRms = mnistPhaseDiff(p, level, phRaw, phFull)
	st.epsMax, st.epsRms = mnistPhaseDiff(p, level, phEnc, phRaw)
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

func mPeakRSS() float64 {
	b, err := os.ReadFile("/proc/self/status")
	if err != nil {
		return math.NaN()
	}
	for _, l := range strings.Split(string(b), "\n") {
		if strings.HasPrefix(l, "VmHWM:") {
			v, _ := strconv.ParseFloat(strings.Fields(l)[1], 64)
			return v / 1024
		}
	}
	return math.NaN()
}

func mlg(x float64) float64 {
	if x == 0 {
		return math.Inf(-1)
	}
	return math.Log2(x)
}

func mcfg(c mkrlwe.FloodingConfig) string { return strings.ReplaceAll(c.String(), ", ", ";") }

func mMeanMs(d []time.Duration) float64 {
	s := 0.0
	for _, x := range d {
		s += float64(x.Microseconds()) / 1000
	}
	return s / float64(len(d))
}

func mMs(d time.Duration) float64 { return float64(d.Microseconds()) / 1000 }

func TestMNISTEncryptedShareSmoke(t *testing.T) {
	if os.Getenv("ENC_SHARE") != "1" {
		t.Skip("set ENC_SHARE=1")
	}
	const nSamples = 8
	trials := 2
	config := ExperimentConfig{NumDataOwners: 2, NumTestSamples: nSamples, Distribution: "balanced"}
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
	for i := 0; i < nSamples; i++ {
		x, y, err := loader.LoadTestData(i)
		if err != nil {
			t.Fatal(err)
		}
		inputs, labels = append(inputs, x), append(labels, y)
	}
	plain := make([][]float64, nSamples)
	minMargin := math.Inf(1)
	for i, x := range inputs {
		plain[i] = plainScores(models, x)
		best, second := math.Inf(-1), math.Inf(-1)
		for _, v := range plain[i] {
			if v > best {
				best, second = v, best
			} else if v > second {
				second = v
			}
		}
		minMargin = math.Min(minMargin, best-second)
	}
	pc := 0
	for i := range plain {
		if getPredictedClass(plain[i]) == labels[i] {
			pc++
		}
	}
	t.Logf("== MNIST n=2 balanced, %d samples: plaintext acc=%d/%d, min top1-top2 margin=%.3g", nSamples, pc, nSamples, minMargin)
	t.Logf("CSV,app,profile,n,output,stage,flooding,trial,logN,logSlots,in_level,out_level,agg_level,out_logscale,out_logQ," +
		"sum_phi_max_log2,sum_phi_rms_log2,sum_eps_max_log2,sum_eps_rms_log2,identity_ok," +
		"err_full_max_log2,err_raw_max_log2,err_raw_rms_log2,err_enc_max_log2,err_enc_rms_log2,enc_vs_raw_used_max_log2,enc_vs_raw_all_max_log2," +
		"flips_raw,flips_enc,samples,min_margin,t_owner_share_ms,t_owner_zeroenc_ms,t_owner_handler_ms,t_csp_agg_raw_ms,t_csp_agg_enc_ms," +
		"bytes_raw_share,bytes_h0,bytes_h1,bytes_pk_per_request,bytes_ct_per_request,runtime_s,peak_rss_mib")

	scoreErr := func(got []complex128, want []float64) (float64, float64) {
		mx, rms := 0.0, 0.0
		for c := 0; c < 10; c++ {
			e := math.Abs(real(got[c]) - want[c])
			mx = math.Max(mx, e)
			rms += e * e
		}
		return mx, rms
	}
	predOf := func(v []complex128) int {
		s := make([]float64, 10)
		for c := range s {
			s[c] = real(v[c])
		}
		return getPredictedClass(s)
	}

	plan := []struct {
		profile string
		replay  []mkrlwe.FloodingConfig
	}{
		{"MNIST-runner", []mkrlwe.FloodingConfig{mkrlwe.LegacyFloodingConfig(), mkrlwe.WideGaussianFloodingConfig(25, 6),
			mkrlwe.WideGaussianFloodingConfig(30, 6), mkrlwe.WideGaussianFloodingConfig(35, 6), mkrlwe.UniformFloodingConfig(35)}},
		{"MNIST-N15-D60", []mkrlwe.FloodingConfig{mkrlwe.LegacyFloodingConfig(), mkrlwe.WideGaussianFloodingConfig(40, 6),
			mkrlwe.WideGaussianFloodingConfig(45, 6), mkrlwe.WideGaussianFloodingConfig(49, 6),
			mkrlwe.UniformFloodingConfig(55), mkrlwe.UniformFloodingConfig(58), mkrlwe.UniformFloodingConfig(61)}},
	}
	for pi, pl := range plan {
		mkParams := mnistCandidateParams(t, pl.profile)
		t.Logf("PARAMS %s: %s", pl.profile, describeMNISTParams(mkParams))
		// first a 2-input check of the communication path (runner profile), then the 8 inputs
		sizes := []int{nSamples}
		if pi == 0 {
			sizes = []int{2, nSamples}
		}
		var r mnistEncRun
		for _, ns := range sizes {
			r = runMNISTEncrypted(t, config, mkParams, mkrlwe.LegacyFloodingConfig(), inputs[:ns])
			if len(r.evalCts) != ns || len(r.final) != ns {
				t.Fatalf("captured %d evaluated / %d final ciphertexts for %d inputs", len(r.evalCts), len(r.final), ns)
			}
			mx, rms, flips := 0.0, 0.0, 0
			for i := 0; i < ns; i++ {
				if len(r.final[i].Value) != 2 {
					t.Fatalf("client received %d components", len(r.final[i].Value))
				}
				for c := 0; c < 10; c++ {
					e := math.Abs(r.scores[i][c] - plain[i][c])
					mx = math.Max(mx, e)
					rms += e * e
				}
				if getPredictedClass(r.scores[i]) != getPredictedClass(plain[i]) {
					flips++
				}
			}
			rms = math.Sqrt(rms / float64(10*ns))
			lvl := r.evalCts[0].Level()
			lq := 0.0
			for i := 0; i <= lvl; i++ {
				lq += math.Log2(float64(mkParams.RingQ().Modulus[i]))
			}
			tp := r.tap
			t.Logf("CSV,MNIST,%s,2,scores,real-grpc,%s,0,%d,%d,%d,%d,%d,%.2f,%.1f,,,,,,,,,%.1f,%.1f,,,,%d,%d,%.4g,,,%.1f,,,,%d,%d,%d,%d,%.1f,%.0f",
				pl.profile, mcfg(mkrlwe.LegacyFloodingConfig()), mkParams.LogN(), mkParams.LogSlots(), mkParams.MaxLevel(), lvl, r.final[0].Level(),
				math.Log2(r.evalCts[0].Scale), lq, mlg(mx), mlg(rms), flips, ns, minMargin, mMeanMs(tp.handlers),
				tp.h0Len[0], tp.h1L[0], tp.pkLen[0], tp.ctLen[0], r.runtime.Seconds(), mPeakRSS())
		}

		sks := make([]*mkrlwe.SecretKey, len(r.owners))
		for i, o := range r.owners {
			sks[i] = mnistClientSK(o)
		}
		skC := mnistClientSK(r.cl)
		pkC, err := ser.DeserializePublicKey(r.pkBytes, mkParams.Parameters)
		if err != nil {
			t.Fatal(err)
		}
		if pkC.ID != skC.ID {
			t.Fatalf("forwarded client key ID %q, client %q", pkC.ID, skC.ID)
		}
		lvl := r.evalCts[0].Level()
		lq := 0.0
		for i := 0; i <= lvl; i++ {
			lq += math.Log2(float64(mkParams.RingQ().Modulus[i]))
		}
		for _, cfg := range pl.replay {
			for tr := 0; tr < trials; tr++ {
				var agg mReplay
				phiMax, phiRms, epsMax, epsRms := math.Inf(-1), 0.0, math.Inf(-1), 0.0
				fMax, rMax, rRms, eMax, eRms, usedMax, allMax := 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
				flipsRaw, flipsEnc, ident := 0, 0, true
				var tS, tZ, tAR, tAE time.Duration
				resid := 0 // slots >= 16 not equal (|.|<1e-3) to slot (k mod 16)
				residNZ, padNZ := 0, 0
				for i, ct := range r.evalCts {
					st := mPairedReplay(t, mkParams, ct, sks, skC, pkC, cfg)
					agg = st
					phiMax, epsMax = math.Max(phiMax, st.phiMax), math.Max(epsMax, st.epsMax)
					phiRms += math.Exp2(2 * st.phiRms)
					epsRms += math.Exp2(2 * st.epsRms)
					m, _ := scoreErr(st.full, plain[i])
					fMax = math.Max(fMax, m)
					m, s := scoreErr(st.raw, plain[i])
					rMax, rRms = math.Max(rMax, m), rRms+s
					m, s = scoreErr(st.enc, plain[i])
					eMax, eRms = math.Max(eMax, m), eRms+s
					for k := 0; k < len(st.enc); k++ {
						d := cmplx.Abs(st.enc[k] - st.raw[k])
						allMax = math.Max(allMax, d)
						if k < 10 {
							usedMax = math.Max(usedMax, d)
						}
					}
					if predOf(st.raw) != getPredictedClass(plain[i]) {
						flipsRaw++
					}
					if predOf(st.enc) != getPredictedClass(plain[i]) {
						flipsEnc++
					}
					ident = ident && st.identity && st.aggLevel == ct.Level()
					tS, tZ, tAR, tAE = tS+st.tShare, tZ+st.tZero, tAR+st.tAggRaw, tAE+st.tAggEn
					if cfg == mkrlwe.LegacyFloodingConfig() && tr == 0 {
						for k := 10; k < len(st.full); k++ {
							if k < 16 {
								if cmplx.Abs(st.full[k]) > 1e-2 {
									padNZ++
								}
								continue
							}
							if cmplx.Abs(st.full[k]) > 1e-2 {
								residNZ++
							}
							if cmplx.Abs(st.full[k]-st.full[k%16]) > 1e-3 {
								resid++
							}
						}
					}
				}
				nc := float64(len(r.evalCts))
				if !ident {
					t.Errorf("%s %v: ring identity or level check failed", pl.profile, cfg)
				}
				t.Logf("CSV,MNIST,%s,2,scores,replay,%s,%d,%d,%d,%d,%d,%d,%.2f,%.1f,%.1f,%.1f,%.1f,%.1f,%v,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%d,%d,%d,%.4g,%.1f,%.1f,,%.1f,%.1f,%d,%d,%d,%d,%d,,%.0f",
					pl.profile, mcfg(cfg), tr, mkParams.LogN(), mkParams.LogSlots(), mkParams.MaxLevel(), lvl, agg.aggLevel, math.Log2(r.evalCts[0].Scale), lq,
					phiMax, 0.5*math.Log2(phiRms/nc), epsMax, 0.5*math.Log2(epsRms/nc), ident,
					mlg(fMax), mlg(rMax), mlg(math.Sqrt(rRms/(10*nc))), mlg(eMax), mlg(math.Sqrt(eRms/(10*nc))), mlg(usedMax), mlg(allMax),
					flipsRaw, flipsEnc, len(r.evalCts), minMargin, mMs(tS)/nc, mMs(tZ)/nc, mMs(tAR)/nc, mMs(tAE)/nc,
					agg.bRaw, agg.bH0, agg.bH1, len(r.pkBytes), r.ctBytes0, mPeakRSS())
				if cfg == mkrlwe.LegacyFloodingConfig() && tr == 0 {
					total := len(r.evalCts) * (len(agg.full) - 16)
					t.Logf("SLOTS %s: per input %d decoded slots; scores at 0..9; padding slots 10..15 with |v|>1e-2: %d (over %d inputs); "+
						"slots >=16 with |v|>1e-2: %d of %d; slots >=16 differing from slot (k mod 16) by >1e-3: %d of %d",
						pl.profile, len(agg.full), padNZ, len(r.evalCts), residNZ, total, resid, total)
				}
			}
		}
	}
}
