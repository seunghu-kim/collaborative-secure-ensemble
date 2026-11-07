package mnist_ensemble

// Flooding smoke test on the real MNIST pipeline (gRPC CSP, data owners, client).
// Run with: FLOOD_SMOKE=1 go test -run TestMNISTFloodingSmoke -v -timeout 0
//
// Same inputs and model weights for every flooding configuration; fresh keys
// per run. The plaintext reference evaluates the SAME function the CSP
// evaluates: sum over owners of W2 * (W1 x + b1)^2 + b2. Empirical
// correctness only; not security evidence.

import (
	"context"
	"fmt"
	"math"
	"net"
	"os"
	"testing"
	"time"

	"cnn/mnist/go_inference/client"
	"cnn/mnist/go_inference/dataowner"
	pb "cnn/mnist/go_inference/proto"
	"cnn/mnist/go_inference/server"
	ser "secure-ensemble/pkg/serialization"

	"github.com/seunghu-kim/snu-mghe/mkckks"
	"github.com/seunghu-kim/snu-mghe/mkrlwe"
	"google.golang.org/grpc"
)

type mnistModel struct {
	w1, w2 [][]float64
	b1, b2 []float64
}

func plainScores(models []mnistModel, x []float64) []float64 {
	out := make([]float64, 10)
	for _, m := range models {
		h := make([]float64, len(m.b1))
		for j := range h {
			z := m.b1[j]
			for k, v := range x {
				z += m.w1[j][k] * v
			}
			h[j] = z * z
		}
		for c := 0; c < 10; c++ {
			z := m.b2[c]
			for j, v := range h {
				z += m.w2[c][j] * v
			}
			out[c] += z
		}
	}
	return out
}

type mnistRun struct {
	scores [][]float64
	ct     *mkckks.Ciphertext // last captured client-key result
	cts    []*mkckks.Ciphertext
	cl     *client.Client // test-only: ground-truth phase via the client's own key
}

func runMNISTWithFlooding(t *testing.T, config ExperimentConfig, mkParams mkckks.Parameters, cfg mkrlwe.FloodingConfig, inputs [][]float64) mnistRun {
	var last *mkckks.Ciphertext
	var all []*mkckks.Ciphertext
	icpt := func(ctx context.Context, req interface{}, info *grpc.UnaryServerInfo, h grpc.UnaryHandler) (interface{}, error) {
		resp, err := h(ctx, req)
		if r, ok := resp.(*pb.InferenceResponse); ok && err == nil {
			if ct, derr := ser.DeserializeCiphertext(r.EncryptedResult, mkParams); derr == nil {
				last = ct
				all = append(all, ct)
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
		l2, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatal(err)
		}
		addr := l2.Addr().String()
		l2.Close()
		cleanup, err := o.StartServer(addr)
		if err != nil {
			t.Fatal(err)
		}
		defer cleanup()
		if err := csp.ConnectToDataOwner(id, addr); err != nil {
			t.Fatal(err)
		}
		fc1w, fc1b, fc2w, fc2b, err := loadModelParams(config, i)
		if err != nil {
			t.Fatal(err)
		}
		if err := o.EnrollModel(fc1w, fc1b, fc2w, fc2b); err != nil {
			t.Fatal(err)
		}
	}
	defer csp.DisconnectAllDataOwners()
	cl, err := client.NewClient("client", mkParams, cspAddr)
	if err != nil {
		t.Fatal(err)
	}
	if err := cl.GenerateKeys(); err != nil {
		t.Fatal(err)
	}
	var run mnistRun
	for _, x := range inputs {
		s, err := cl.RequestInference(x)
		if err != nil {
			t.Fatal(err)
		}
		run.scores = append(run.scores, s)
	}
	run.ct = last
	run.cts = all
	run.cl = cl
	time.Sleep(200 * time.Millisecond)
	return run
}

func TestMNISTFloodingSmoke(t *testing.T) {
	if os.Getenv("FLOOD_SMOKE") != "1" {
		t.Skip("set FLOOD_SMOKE=1")
	}
	const nSamples = 8
	config := ExperimentConfig{NumDataOwners: 2, NumTestSamples: nSamples, Distribution: "balanced"}
	mkParams := setupParameters()

	var models []mnistModel
	for i := 0; i < config.NumDataOwners; i++ {
		w1, b1, w2, b2, err := loadModelParams(config, i)
		if err != nil {
			t.Fatal(err)
		}
		models = append(models, mnistModel{w1, w2, b1, b2})
	}
	loader, _ := client.NewClient("loader", mkParams, "127.0.0.1:1")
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
	maxAbs := 0.0
	for i, x := range inputs {
		plain[i] = plainScores(models, x)
		for _, v := range plain[i] {
			maxAbs = math.Max(maxAbs, math.Abs(v))
		}
	}
	pc := 0
	for i := range plain {
		if getPredictedClass(plain[i]) == labels[i] {
			pc++
		}
	}
	t.Logf("== MNIST n=%d %s, %d samples: plaintext acc=%d/%d, max|score|=%.2f", config.NumDataOwners, config.Distribution, nSamples, pc, nSamples, maxAbs)

	cfgs := []mkrlwe.FloodingConfig{
		mkrlwe.LegacyFloodingConfig(),
		mkrlwe.WideGaussianFloodingConfig(30, 6),
		mkrlwe.WideGaussianFloodingConfig(49, 6),
		mkrlwe.UniformFloodingConfig(61),
	}
	for _, cfg := range cfgs {
		r := runMNISTWithFlooding(t, config, mkParams, cfg, inputs)
		mx, rms, flips, correct, cnt := 0.0, 0.0, 0, 0, 0
		for i := range r.scores {
			for c := 0; c < 10; c++ {
				e := math.Abs(r.scores[i][c] - plain[i][c])
				mx = math.Max(mx, e)
				rms += e * e
				cnt++
			}
			if getPredictedClass(r.scores[i]) != getPredictedClass(plain[i]) {
				flips++
			}
			if getPredictedClass(r.scores[i]) == labels[i] {
				correct++
			}
		}
		rms = math.Sqrt(rms / float64(cnt))
		lvl, lsc, lq := -1, 0.0, 0.0
		if r.ct != nil {
			lvl, lsc = r.ct.Level(), math.Log2(r.ct.Scale)
			for i := 0; i <= lvl; i++ {
				lq += math.Log2(float64(mkParams.RingQ().Modulus[i]))
			}
		}
		t.Logf("   %-48v out level=%d logScale=%.1f logQ=%.0f phase-headroom=%.1f bits | max err=2^%.1f rms=2^%.1f class-flips=%d acc=%d/%d",
			cfg, lvl, lsc, lq, lq-1-lsc-math.Log2(maxAbs), math.Log2(mx), math.Log2(rms), flips, correct, nSamples)
	}
}
