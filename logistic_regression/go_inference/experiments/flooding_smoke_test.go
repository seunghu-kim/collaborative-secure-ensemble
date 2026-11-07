package experiments

// Flooding smoke test on the real LR pipeline (gRPC CSP, data owners, client).
// Run with: FLOOD_SMOKE=1 go test -run TestLRFloodingSmoke -v -timeout 0
//
// For each flooding configuration the full protocol is executed with the same
// test inputs and model weights (fresh keys each run). The encrypted outputs
// are compared with a plaintext evaluation of the SAME function the CSP
// evaluates: z_i = <w_i, x> + b_i, soft voting = mean_i P(z_i / s_soft),
// logit soft voting = P(sum_i z_i / s_logit), with P the degree-15 polynomial
// of pkg/activation.EvalLogistic. Exact-sigmoid predictions are also reported.
// This is an empirical correctness measurement, not security evidence.

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"net"
	"os"
	"path/filepath"
	"testing"
	"time"

	"logistic_regression/go_inference/client"
	"logistic_regression/go_inference/dataowner"
	pb "logistic_regression/go_inference/proto"
	"logistic_regression/go_inference/server"
	"secure-ensemble/pkg/serialization"

	"github.com/seunghu-kim/snu-mghe/mkckks"
	"github.com/seunghu-kim/snu-mghe/mkrlwe"
	"google.golang.org/grpc"
)

// copied from pkg/activation.EvalLogistic (degree 15)
var logisticPolyCoefs = []float64{
	5.0000000000e-01, 2.4250510146e-01, 1.3290526344e-14, -1.5524259607e-02,
	-7.7605063158e-16, 7.8715742808e-04, 1.2932654458e-17, -2.4803847179e-05,
	0, 4.7027883543e-07, 0, -5.2000211423e-09, 0, 3.0802408045e-11, 0, -7.5384645302e-14,
}

// copied from server.datasetScaling
var smokeScaling = map[string][2]float64{"wdbc": {25, 50}, "heart_disease": {5, 20}, "pima": {5, 20}}

func evalPoly(c []float64, x float64) float64 {
	r := 0.0
	for i := len(c) - 1; i >= 0; i-- {
		r = r*x + c[i]
	}
	return r
}

func sigmoid(x float64) float64 { return 1 / (1 + math.Exp(-x)) }

type capturedResult struct {
	soft, logit *mkckks.Ciphertext
}

// startCapturingServer is startServer plus a unary interceptor (test-only)
// that records the ciphertexts returned to the client after share aggregation.
func startCapturingServer(config ExperimentConfig, mkParams mkckks.Parameters, out *capturedResult) (*serverInstance, error) {
	maxSize := 1024 * 1024 * 1024 * 4
	listener, err := net.Listen("tcp", config.CSPAddress)
	if err != nil {
		return nil, err
	}
	icpt := func(ctx context.Context, req interface{}, info *grpc.UnaryServerInfo, h grpc.UnaryHandler) (interface{}, error) {
		resp, err := h(ctx, req)
		if r, ok := resp.(*pb.InferenceResponse); ok && err == nil {
			s, l, _, derr := serialization.DeserializeVotingResults(r.EncryptedResult, mkParams)
			if derr == nil {
				out.soft, out.logit = s, l
			}
		}
		return resp, err
	}
	grpcServer := grpc.NewServer(grpc.MaxRecvMsgSize(maxSize), grpc.MaxSendMsgSize(maxSize), grpc.UnaryInterceptor(icpt))
	cspServer := server.NewCSPServer(mkParams, config.BatchConfig, config.DataSet)
	pb.RegisterCSPServiceServer(grpcServer, cspServer)
	go grpcServer.Serve(listener)
	time.Sleep(100 * time.Millisecond)
	return &serverInstance{grpcServer: grpcServer, cspServer: cspServer, listener: listener}, nil
}

type lrRun struct {
	soft, logit     []float64
	ctSoft, ctLogit *mkckks.Ciphertext
	cl              *client.Client // test-only: ground-truth phase via the client's own key
}

func runLRWithFlooding(t *testing.T, config ExperimentConfig, mkParams mkckks.Parameters, cfg mkrlwe.FloodingConfig) lrRun {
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
	owners := make([]*dataowner.DataOwner, config.PartyCount)
	ids := make([]string, config.PartyCount)
	for i := range owners {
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
		c, err := o.StartServer(addr)
		if err != nil {
			t.Fatal(err)
		}
		cleanups = append(cleanups, c)
		if err := srv.cspServer.ConnectToDataOwner(ids[i], addr); err != nil {
			t.Fatal(err)
		}
		owners[i] = o
	}
	if err := enrollModels(owners, config); err != nil {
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
	n := config.BatchConfig.SampleCount
	r := lrRun{soft: make([]float64, n), logit: make([]float64, n), ctSoft: cap.soft, ctLogit: cap.logit, cl: cl}
	for i := 0; i < n; i++ {
		r.soft[i], r.logit[i] = real(soft.Value[i]), real(logit.Value[i])
	}
	return r
}

func TestLRFloodingSmoke(t *testing.T) {
	if os.Getenv("FLOOD_SMOKE") != "1" {
		t.Skip("set FLOOD_SMOKE=1")
	}
	dataset := "heart_disease"
	for _, n := range []int{2, 5} {
		config := ExperimentConfig{DataSet: dataset, PartyCount: n, Split: "horizontal", Imbalance: "balanced",
			BatchConfig: datasetConfigs[dataset], CSPAddress: "localhost:50051"}
		mkParams := setupCryptoParams(config)

		// plaintext reference with the same models and inputs
		path := filepath.Join("data", dataset, config.Imbalance, config.Split, fmt.Sprintf("%s_%s_n%d_models.json", dataset, config.Split, n))
		raw, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		var models []ModelParams
		if err := json.Unmarshal(raw, &models); err != nil {
			t.Fatal(err)
		}
		x, labels, err := loadTestData(config)
		if err != nil {
			t.Fatal(err)
		}
		S := config.BatchConfig.SampleCount
		sc := smokeScaling[dataset]
		pSoft, pLogit := make([]float64, S), make([]float64, S)
		sSoft, sLogit := make([]float64, S), make([]float64, S) // exact sigmoid
		for s := 0; s < S; s++ {
			sum := 0.0
			for _, m := range models {
				z := m.Intercept[0]
				for f := 0; f < config.BatchConfig.FeatureDim; f++ {
					z += m.Weights[f] * x[f][s]
				}
				pSoft[s] += evalPoly(logisticPolyCoefs, z/sc[0]) / float64(n)
				sSoft[s] += sigmoid(z) / float64(n)
				sum += z
			}
			pLogit[s] = evalPoly(logisticPolyCoefs, sum/sc[1])
			sLogit[s] = sigmoid(sum)
		}
		cls := func(v float64) int {
			if v > 0.5 {
				return 1
			}
			return 0
		}
		acc := func(v []float64) float64 {
			c := 0
			for s := range v {
				if cls(v[s]) == labels[s] {
					c++
				}
			}
			return 100 * float64(c) / float64(len(v))
		}
		t.Logf("== LR %s n=%d: plaintext-poly acc soft=%.2f%% logit=%.2f%% | exact-sigmoid acc soft=%.2f%% logit=%.2f%%",
			dataset, n, acc(pSoft), acc(pLogit), acc(sSoft), acc(sLogit))

		cfgs := []mkrlwe.FloodingConfig{mkrlwe.LegacyFloodingConfig()}
		for _, ls := range []float64{10, 20, 25, 30, 35} {
			cfgs = append(cfgs, mkrlwe.WideGaussianFloodingConfig(ls, 6))
		}
		for _, cfg := range cfgs {
			r := runLRWithFlooding(t, config, mkParams, cfg)
			stat := func(got, want []float64) (mx, rms float64, flips int) {
				for s := range got {
					e := math.Abs(got[s] - want[s])
					if math.IsNaN(e) || math.IsInf(e, 0) {
						flips = -1
						return
					}
					mx = math.Max(mx, e)
					rms += e * e
					if cls(got[s]) != cls(want[s]) {
						flips++
					}
				}
				return mx, math.Sqrt(rms / float64(len(got))), flips
			}
			m1, r1, f1 := stat(r.soft, pSoft)
			m2, r2, f2 := stat(r.logit, pLogit)
			lvl, lsc, lq := -1, 0.0, 0.0
			if r.ctSoft != nil {
				lvl, lsc, lq = r.ctSoft.Level(), math.Log2(r.ctSoft.Scale), 0
				for i := 0; i <= lvl; i++ {
					lq += math.Log2(float64(mkParams.RingQ().Modulus[i]))
				}
			}
			t.Logf("   %-48v out level=%d logScale=%.2f logQ=%.0f | soft: max=2^%.1f rms=2^%.1f flips=%d acc=%.2f%% | logit: max=2^%.1f rms=2^%.1f flips=%d acc=%.2f%%",
				cfg, lvl, lsc, lq, lg2(m1), lg2(r1), f1, acc(r.soft), lg2(m2), lg2(r2), f2, acc(r.logit))
		}
	}
}

func lg2(x float64) float64 {
	if x == 0 {
		return math.Inf(-1)
	}
	return math.Log2(x)
}
