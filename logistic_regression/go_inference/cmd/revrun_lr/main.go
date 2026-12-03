// Command revrun_lr measures the encrypted-share logistic-regression ensemble
// (one packed batch = the whole test set of a dataset) stage by stage:
// one-time setup vs. online cost, payload bytes per message, the packed-batch
// time, the real batch size and the amortised time per sample.
//
//	go run ./cmd/revrun_lr --dataset wdbc --split horizontal --imbalance balanced --n 2 --repeats 3 --out OUT.json
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"time"

	"logistic_regression/go_inference/client"
	"logistic_regression/go_inference/dataowner"
	exp "logistic_regression/go_inference/experiments"
	pb "logistic_regression/go_inference/proto"
	"logistic_regression/go_inference/server"
	"secure-ensemble/pkg/logistic"
	"secure-ensemble/pkg/revexp"

	"github.com/seunghu-kim/snu-mghe/mkckks"
	"google.golang.org/grpc"
	"net"
)

type modelParams struct {
	Weights   []float64 `json:"weights"`
	Intercept []float64 `json:"intercept"`
}

type repeatRec struct {
	Repeat      int                                 `json:"repeat"`
	Client      revexp.ClientTrace                  `json:"client"`
	CSP         revexp.CSPTrace                     `json:"csp"`
	OwnerSide   map[string][]revexp.OwnerShareTrace `json:"owner_side"` // two responses per owner (soft, logit), arrival order
	AccSoft     float64                             `json:"acc_soft_voting"`
	AccLogit    float64                             `json:"acc_logit_soft_voting"`
	PerSampleMs float64                             `json:"amortised_end_to_end_ms_per_sample"`
}

func freeAddr() string {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		panic(err)
	}
	defer l.Close()
	return l.Addr().String()
}

func acc(m *mkckks.Message, labels []int, n int) float64 {
	c := 0
	for i := 0; i < n; i++ {
		p := 0
		if real(m.Value[i]) > 0.5 {
			p = 1
		}
		if p == labels[i] {
			c++
		}
	}
	return 100 * float64(c) / float64(n)
}

func main() {
	ds := flag.String("dataset", "wdbc", "wdbc | heart_disease | pima")
	split := flag.String("split", "horizontal", "horizontal | vertical | ideal")
	imb := flag.String("imbalance", "balanced", "balanced | dirichlet_0.1 | dirichlet_0.5 | ideal")
	n := flag.Int("n", 2, "number of owners")
	repeats := flag.Int("repeats", 3, "online queries of the same packed batch (for timing statistics)")
	keyMode := flag.String("key-mode", "setup", "setup | per-query")
	flood := flag.String("flooding", "legacy", "see pkg/revexp.ParseFlooding")
	timeout := flag.Duration("owner-timeout", 10*time.Minute, "")
	dataDir := flag.String("data-dir", "logistic_regression/go_inference/data", "")
	out := flag.String("out", "", "output JSON file")
	flag.Parse()
	if *out == "" {
		fmt.Fprintln(os.Stderr, "--out is required")
		os.Exit(2)
	}
	cfg, ok := exp.DatasetBatchConfig(*ds)
	if !ok {
		fmt.Fprintln(os.Stderr, "unknown dataset", *ds)
		os.Exit(2)
	}
	if *split == "ideal" {
		*imb, *n = "ideal", 1
	}
	fcfg, err := revexp.ParseFlooding(*flood)
	check(err)
	params := exp.CryptoParams(*ds)

	modelPath := filepath.Join(*dataDir, *ds, *imb, *split, fmt.Sprintf("%s_%s_n%d_models.json", *ds, *split, *n))
	b, err := os.ReadFile(modelPath)
	check(err)
	var models []modelParams
	check(json.Unmarshal(b, &models))
	if len(models) < *n {
		check(fmt.Errorf("%s has %d models, need %d", modelPath, len(models), *n))
	}
	testPath := filepath.Join(*dataDir, *ds, *ds+"_test.csv")
	testData, labels, err := logistic.LoadTestData(testPath, cfg.FeatureDim, cfg.SampleCount)
	check(err)

	// ---------------- setup
	t0 := time.Now()
	var st revexp.SetupTrace
	cspAddr := freeAddr()
	lis, err := net.Listen("tcp", cspAddr)
	check(err)
	gs := grpc.NewServer(grpc.MaxRecvMsgSize(1<<32-1), grpc.MaxSendMsgSize(1<<32-1))
	csp := server.NewCSPServer(params, cfg, *ds)
	csp.OwnerTimeout = *timeout
	pb.RegisterCSPServiceServer(gs, csp)
	go gs.Serve(lis)
	defer gs.Stop()
	owners := map[string]*dataowner.DataOwner{}
	var ids []string
	for i := 0; i < *n; i++ {
		id := fmt.Sprintf("owner%d", i)
		o, err := dataowner.NewDataOwner(id, *ds, params, cfg, cspAddr)
		check(err)
		check(o.GenerateKeys())
		check(o.SetFloodingConfig(fcfg))
		oa := freeAddr()
		cleanup, err := o.StartServer(oa)
		check(err)
		defer cleanup()
		check(csp.ConnectToDataOwner(id, oa))
		check(o.EnrollModel(models[i].Weights, models[i].Intercept))
		owners[id] = o
		ids = append(ids, id)
		st.Owners = append(st.Owners, o.EnrollTrace())
	}
	cl, err := client.NewClient("client", *ds, params, cfg, ids, cspAddr)
	check(err)
	check(cl.GenerateKeys())
	st.Client.KeyGenMs = revexp.Ms(cl.GetTiming().KeyGeneration)
	st.Client.KeyMode = *keyMode
	if *keyMode == "setup" {
		cs, err := cl.RegisterKeys()
		check(err)
		cs.KeyGenMs = st.Client.KeyGenMs
		st.Client = cs
	}
	st.WallMs = revexp.Ms(time.Since(t0))

	// ---------------- online
	var recs []repeatRec
	for r := 0; r < *repeats; r++ {
		for _, id := range ids {
			owners[id].DrainShares()
		}
		soft, logit, err := cl.RequestInference(testData)
		check(err)
		rec := repeatRec{Repeat: r, Client: cl.LastTrace(), CSP: csp.LastTrace(), OwnerSide: map[string][]revexp.OwnerShareTrace{},
			AccSoft: acc(soft, labels, cfg.SampleCount), AccLogit: acc(logit, labels, cfg.SampleCount)}
		for _, id := range ids {
			rec.OwnerSide[id] = owners[id].DrainShares()
		}
		rec.PerSampleMs = rec.Client.TotalMs / float64(cfg.SampleCount)
		recs = append(recs, rec)
		fmt.Printf("[lr %s %s %s n=%d] repeat %d: batch %d samples, end-to-end %.1f ms (%.3f ms/sample), acc soft %.2f logit %.2f\n",
			*ds, *split, *imb, *n, r, cfg.SampleCount, rec.Client.TotalMs, rec.PerSampleMs, rec.AccSoft, rec.AccLogit)
	}

	// ---------------- summary
	series := map[string][]float64{}
	for _, r := range recs {
		series["client_end_to_end_ms"] = append(series["client_end_to_end_ms"], r.Client.TotalMs)
		series["client_encode_encrypt_ms"] = append(series["client_encode_encrypt_ms"], r.Client.EncodeEncryptMs)
		series["client_final_decrypt_ms"] = append(series["client_final_decrypt_ms"], r.Client.DecryptMs)
		series["csp_soft_voting_ms"] = append(series["csp_soft_voting_ms"], r.CSP.Extra["soft_voting_compute_ms"])
		series["csp_logit_soft_voting_ms"] = append(series["csp_logit_soft_voting_ms"], r.CSP.Extra["logit_soft_voting_compute_ms"])
		series["owner_stage_wall_ms"] = append(series["owner_stage_wall_ms"], r.CSP.OwnerStageWallMs)
		series["csp_aggregate_ms"] = append(series["csp_aggregate_ms"], r.CSP.AggregateMs)
		series["amortised_ms_per_sample"] = append(series["amortised_ms_per_sample"], r.PerSampleMs)
		var req, resp int64
		for _, o := range r.CSP.Owners {
			req += o.ReqBytes
			resp += o.RespBytes
		}
		series["bytes_online_total"] = append(series["bytes_online_total"], float64(r.Client.ReqBytes+r.Client.RespBytes+req+resp))
	}
	sum := map[string]map[string]float64{}
	for k, v := range series {
		m, sd := meanSD(v)
		sum[k] = map[string]float64{"mean": m, "sd": sd, "n": float64(len(v))}
	}
	commit, _ := exec.Command("git", "rev-parse", "HEAD").Output()
	cpu, _ := exec.Command("sysctl", "-n", "machdep.cpu.brand_string").Output()
	res := map[string]interface{}{
		"dataset": *ds, "split": *split, "imbalance": *imb, "n_owners": *n, "model_file": modelPath,
		"batch_size_samples": cfg.SampleCount, "packing": cfg, "key_mode": *keyMode,
		"flooding": fcfg.String(), "ckks": revexp.DescribeParams("runner", params, exp.Rotations(cfg)),
		"setup": st, "repeats": recs, "summary": sum,
		"note": "one query = the whole packed test batch; both soft voting and logit soft voting are computed and " +
			"decrypted in the same request (as in the legacy runner); per-sample time = end-to-end / batch size; " +
			"bytes = proto.Size of each RPC message; all parties in one process over loopback gRPC",
		"hardware": map[string]interface{}{"goos": runtime.GOOS, "goarch": runtime.GOARCH, "num_cpu": runtime.NumCPU(),
			"gomaxprocs": runtime.GOMAXPROCS(0), "cpu": strings.TrimSpace(string(cpu)),
			"parallelism": "owners' models evaluated sequentially by the CSP; owner share RPCs in parallel"},
		"git_commit": strings.TrimSpace(string(commit)), "go": runtime.Version(), "created": time.Now().Format(time.RFC3339)}
	check(os.MkdirAll(filepath.Dir(*out), 0o755))
	j, _ := json.MarshalIndent(res, "", " ")
	check(os.WriteFile(*out, j, 0o644))
	keys := make([]string, 0, len(sum))
	for k := range sum {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		fmt.Printf("  %-28s %12.3f\n", k, sum[k]["mean"])
	}
	fmt.Println("written", *out)
}

func meanSD(v []float64) (float64, float64) {
	m := 0.0
	for _, x := range v {
		m += x
	}
	m /= float64(len(v))
	if len(v) < 2 {
		return m, -1
	}
	q := 0.0
	for _, x := range v {
		q += (x - m) * (x - m)
	}
	return m, math.Sqrt(q / float64(len(v)-1))
}

func check(err error) {
	if err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
}
