package measure

import (
	"bufio"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"time"
)

type stat struct {
	N      int      `json:"n"`
	Mean   float64  `json:"mean"`
	SD     *float64 `json:"sd"` // sample SD (n-1); null for n < 2
	Median float64  `json:"median"`
	Min    float64  `json:"min"`
	Max    float64  `json:"max"`
}

func mkStat(v []float64) stat {
	if len(v) == 0 {
		return stat{}
	}
	s := append([]float64(nil), v...)
	sort.Float64s(s)
	m := 0.0
	for _, x := range s {
		m += x
	}
	m /= float64(len(s))
	var sd *float64
	if len(s) > 1 {
		q := 0.0
		for _, x := range s {
			q += (x - m) * (x - m)
		}
		v := math.Sqrt(q / float64(len(s)-1))
		sd = &v
	}
	med := s[len(s)/2]
	if len(s)%2 == 0 {
		med = (s[len(s)/2-1] + s[len(s)/2]) / 2
	}
	return stat{len(s), m, sd, med, s[0], s[len(s)-1]}
}

// writeSummary aggregates every completed sample of the run directory (all
// segments) into summary.json. Accuracy here is the HE accuracy against the
// labels in the query file; the plaintext comparison is done by
// `python -m cnn.cse_nn.he_queries compare`.
func writeSummary(dir string, man Manifest) error {
	f, err := os.Open(filepath.Join(dir, "samples.jsonl"))
	if err != nil {
		return err
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<28)
	series := map[string][]float64{}
	layers := map[string][]LayerProfile{}
	var layerOrder []string
	seen := map[int]bool{}
	correct := 0
	add := func(k string, v float64) { series[k] = append(series[k], v) }
	for sc.Scan() {
		var r SampleRecord
		if json.Unmarshal(sc.Bytes(), &r) != nil || seen[r.Index] {
			continue
		}
		seen[r.Index] = true
		if r.CorrectHE {
			correct++
		}
		c, s := r.Client, r.CSP
		add("online.client_end_to_end_ms", c.TotalMs)
		add("online.client_encode_encrypt_ms", c.EncodeEncryptMs)
		add("online.client_serialize_ms", c.SerializeMs)
		add("online.client_rpc_wall_ms", c.RPCWallMs)
		add("online.client_deserialize_ms", c.DeserializeMs)
		add("online.client_final_decrypt_ms", c.DecryptMs)
		add("online.csp_handler_ms", s.HandlerMs)
		add("online.csp_input_deserialize_ms", s.InputDeserializeMs)
		add("online.csp_client_key_deserialize_ms", s.KeyDeserializeMs)
		add("online.csp_inference_total_ms", s.InferenceTotalMs)
		add("online.csp_ensemble_ms", s.EnsembleMs)
		add("online.csp_serialize_eval_ct_ms", s.SerializeEvalMs)
		add("online.owner_stage_wall_ms", s.OwnerStageWallMs)
		add("online.csp_aggregate_ms", s.AggregateMs)
		add("online.csp_serialize_result_ms", s.SerializeResultMs)
		for _, v := range s.InferencePerOwnerMs {
			add("online.csp_inference_per_owner_ms", v)
		}
		for _, v := range s.ModelLoadPerOwnerMs {
			add("online.csp_model_load_per_owner_ms", v)
		}
		var reqT, respT int64
		for _, o := range s.Owners {
			add("online.owner_rpc_wall_ms", o.RPCWallMs)
			add("online.owner_handler_ms", o.Owner_.HandlerMs)
			add("online.owner_share_ms", o.Owner_.ShareMs)
			add("online.owner_zero_enc_ms", o.Owner_.ZeroEncMs)
			add("online.owner_deserialize_ms", o.Owner_.DeserializeMs)
			add("online.owner_serialize_ms", o.Owner_.SerializeMs)
			add("bytes.csp_to_owner_req_per_owner", float64(o.ReqBytes))
			add("bytes.owner_to_csp_resp_per_owner", float64(o.RespBytes))
			reqT += o.ReqBytes
			respT += o.RespBytes
		}
		add("bytes.csp_to_owners_req_total", float64(reqT))
		add("bytes.owners_to_csp_resp_total", float64(respT))
		add("bytes.client_to_csp_req", float64(c.ReqBytes))
		add("bytes.client_to_csp_input_ct", float64(c.ReqInputBytes))
		add("bytes.client_to_csp_keys", float64(c.ReqKeyBytes))
		add("bytes.csp_to_client_resp", float64(c.RespBytes))
		add("bytes.online_total", float64(c.ReqBytes+c.RespBytes+reqT+respT))
		add("memory.process_peak_rss_mb", r.PeakRSSMB)
		for _, l := range s.Layers {
			if _, ok := layers[l.Name]; !ok {
				layerOrder = append(layerOrder, l.Name)
			}
			layers[l.Name] = append(layers[l.Name], l)
		}
	}
	out := map[string]interface{}{"dataset": man.Dataset, "k_completed": len(seen), "k_requested": man.K,
		"acc_he_vs_labels": 100 * float64(correct) / math.Max(1, float64(len(seen))), "owners": man.Owners,
		"key_mode": man.KeyMode, "flooding": man.Flooding.String, "flooding_sigma2": man.Flooding.Sigma2, "ckks_profile": man.CKKS.Profile,
		"encoding": man.Numerics.normalized().Encoding, "scale_mode": man.Numerics.normalized().ScaleMode,
		"byte_accounting": "protobuf-serialised message size (proto.Size) of each RPC; excludes gRPC/HTTP2/TCP framing",
		"timing_scope": "wall clock in one process on one host; owners, CSP and client talk gRPC over loopback, so " +
			"network transfer time is not representative of a WAN",
		"updated": time.Now().Format(time.RFC3339)}
	st := map[string]stat{}
	for k, v := range series {
		st[k] = mkStat(v)
	}
	out["stats"] = st
	var ls []map[string]interface{}
	for _, name := range layerOrder {
		v := layers[name]
		var t []float64
		for _, l := range v {
			t = append(t, l.WallMs)
		}
		l0 := v[0]
		ls = append(ls, map[string]interface{}{"layer": name, "wall_ms": mkStat(t), "ops_per_owner": l0.Ops,
			"in_level": l0.InLevel, "out_level": l0.OutLevel, "depth_used": l0.DepthUsed,
			"in_log2_scale": l0.InLogScale, "out_log2_scale": l0.OutLogScale, "measurements": len(v)})
	}
	out["layers"] = ls
	if err := writeJSON(filepath.Join(dir, "summary.json"), out); err != nil {
		return err
	}
	fmt.Printf("summary: %d/%d samples, HE accuracy vs labels %.2f%%, mean end-to-end %.2f s -> %s\n", len(seen), man.K,
		out["acc_he_vs_labels"], st["online.client_end_to_end_ms"].Mean/1000, filepath.Join(dir, "summary.json"))
	return nil
}
