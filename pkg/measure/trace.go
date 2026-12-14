package measure

import (
	"math"
	"runtime"
	"time"

	"github.com/seunghu-kim/snu-mghe/mkckks"
)

// LayerProfile is one layer of one owner's encrypted model evaluated by the CSP.
// Wall time, operation counts and levels are measured directly. HeapInuseMB is
// the Go heap in use right after the layer (runtime.MemStats.HeapInuse, MiB),
// i.e. a per-layer *snapshot*, not a per-layer peak; it is only collected when
// detailed profiling is on (ReadMemStats stops the world).
type LayerProfile struct {
	Owner         string   `json:"owner"`
	Name          string   `json:"name"`
	WallMs        float64  `json:"wall_ms"`
	Ops           OpCounts `json:"ops"`
	InLevel       int      `json:"in_level"`
	OutLevel      int      `json:"out_level"`
	DepthUsed     int      `json:"depth_used"` // InLevel - OutLevel (rescales consumed)
	InLogScale    float64  `json:"in_log2_scale"`
	OutLogScale   float64  `json:"out_log2_scale"`
	HeapInuseMB   float64  `json:"heap_inuse_after_mb,omitempty"`
	OutNumParties int      `json:"out_parties"` // key components of the output ciphertext
}

// Profiler attributes operation counts and time to layers. With Detailed=false
// only the ciphertext levels/ops/time are recorded (cheap); with Detailed=true
// the Go heap is sampled after every layer as well. A nil *Profiler is valid
// and records nothing.
type Profiler struct {
	Ev       *CountingEvaluator
	Detailed bool
	Enabled  bool
	Owner    string
	Layers   []LayerProfile
}

func Level(ct *mkckks.Ciphertext) int { return ct.Level() }

func LogScale(ct *mkckks.Ciphertext) float64 { return math.Log2(ct.Scale) }

// Begin starts a layer measurement on input ct; call the returned function
// with the layer output.
func (p *Profiler) Begin(name string, in *mkckks.Ciphertext) func(out *mkckks.Ciphertext) {
	if p == nil || !p.Enabled {
		return func(*mkckks.Ciphertext) {}
	}
	t0 := time.Now()
	c0 := p.Ev.C
	inL, inS := -1, 0.0
	if in != nil {
		inL, inS = in.Level(), LogScale(in)
	}
	return func(out *mkckks.Ciphertext) {
		lp := LayerProfile{Owner: p.Owner, Name: name, WallMs: ms(time.Since(t0)), Ops: p.Ev.C.Sub(c0),
			InLevel: inL, InLogScale: inS}
		if out != nil {
			lp.OutLevel, lp.OutLogScale, lp.OutNumParties = out.Level(), LogScale(out), len(out.Value)-1
			if inL >= 0 {
				lp.DepthUsed = inL - lp.OutLevel
			}
		}
		if p.Detailed {
			var m runtime.MemStats
			runtime.ReadMemStats(&m)
			lp.HeapInuseMB = float64(m.HeapInuse) / (1 << 20)
		}
		p.Layers = append(p.Layers, lp)
	}
}

// OwnerShareTrace is the owner-side cost of one encrypted-share response
// (measured inside the owner's RPC handler).
type OwnerShareTrace struct {
	HandlerMs     float64 `json:"handler_ms"`
	DeserializeMs float64 `json:"deserialize_ms"` // evaluated ciphertext + client pk (cached after first use)
	ShareMs       float64 `json:"share_ms"`       // c_i*s_i + flooding noise
	ZeroEncMs     float64 `json:"zero_enc_ms"`    // fresh Enc_pkC(0) + addition
	SerializeMs   float64 `json:"serialize_ms"`
	ReqBytes      int64   `json:"req_bytes"`  // proto.Size of the PartialDecryptionRequest received
	RespBytes     int64   `json:"resp_bytes"` // proto.Size of the response returned
}

// OwnerRPC is what the CSP observes for one owner in the parallel decryption stage.
type OwnerRPC struct {
	Owner     string          `json:"owner"`
	RPCWallMs float64         `json:"rpc_wall_ms"` // CSP-side round trip of this owner's RPC
	ReqBytes  int64           `json:"req_bytes"`
	RespBytes int64           `json:"resp_bytes"`
	Owner_    OwnerShareTrace `json:"owner_side"`
}

// CSPTrace is the CSP-side record of one query.
type CSPTrace struct {
	HandlerMs           float64            `json:"handler_ms"`
	KeyDeserializeMs    float64            `json:"client_key_deserialize_ms"` // 0 in setup key mode (keys registered once)
	InputDeserializeMs  float64            `json:"input_deserialize_ms"`
	InferencePerOwnerMs map[string]float64 `json:"inference_per_owner_ms"`            // encrypted model evaluation, sequential over owners
	ModelLoadPerOwnerMs map[string]float64 `json:"model_load_per_owner_ms,omitempty"` // CIFAR/SVHN: model+keys read back from disk
	InferenceTotalMs    float64            `json:"inference_total_ms"`
	EnsembleMs          float64            `json:"ensemble_ms"`
	SerializeEvalMs     float64            `json:"serialize_eval_ct_ms"`
	OwnerStageWallMs    float64            `json:"owner_stage_wall_ms"` // dispatch -> last owner response (parallel)
	Owners              []OwnerRPC         `json:"owners"`
	AggregateMs         float64            `json:"aggregate_ms"`
	SerializeResultMs   float64            `json:"serialize_result_ms"`
	EvalLevel           int                `json:"eval_out_level"`
	EvalLogScale        float64            `json:"eval_out_log2_scale"`
	EvalParties         int                `json:"eval_out_parties"`
	AggLevel            int                `json:"agg_out_level"`
	EvalCtBytes         int64              `json:"eval_ct_bytes"`
	Ops                 OpCounts           `json:"ops_total"`
	Layers              []LayerProfile     `json:"layers,omitempty"`
	Extra               map[string]float64 `json:"extra,omitempty"`    // application-specific stages (e.g. LR soft / logit voting)
	Parallel            *ParallelTrace     `json:"parallel,omitempty"` // owner-evaluation schedule (applications with --workers)
}

// ParallelTrace is the schedule of the CSP's per-owner model evaluations in one query. With Workers = 1 the owners are
// evaluated one after another (published path); with Workers > 1 up to Workers owners are evaluated concurrently.
// Times are relative to the start of the first owner's model/key loading.
type ParallelTrace struct {
	Workers int `json:"workers"`
	// CSPWallMs: first owner's model/key loading starts -> encrypted owner sum done (real elapsed time, includes
	// loading; same span as InferenceTotalMs except for the final memory release).
	CSPWallMs float64 `json:"csp_wall_ms"`
	// FirstEvalToSumMs: first owner's HE evaluation starts -> encrypted owner sum done.
	FirstEvalToSumMs float64         `json:"first_eval_start_to_owner_sum_ms"`
	OwnerLoadSumMs   float64         `json:"owner_load_sum_ms"` // sum over owners of model/key loading
	OwnerEvalSumMs   float64         `json:"owner_eval_sum_ms"` // sum over owners of HE evaluation
	OwnerSumMs       float64         `json:"owner_sum_ms"`      // encrypted additions of the owners' outputs (fixed owner order)
	PerOwner         []OwnerSchedule `json:"per_owner"`
	// VerifySequential (diagnostic --verify-sequential): result of re-evaluating every owner sequentially on the same
	// input, keys and model ciphertexts and comparing the owner sums party by party, coefficient by coefficient.
	VerifySequential string `json:"verify_sequential,omitempty"`
}

// OwnerSchedule: one owner's loading and evaluation interval (ms, relative to the first loading start).
type OwnerSchedule struct {
	Owner       string  `json:"owner"`
	LoadStartMs float64 `json:"load_start_ms"`
	LoadMs      float64 `json:"load_ms"`
	EvalStartMs float64 `json:"eval_start_ms"`
	EvalMs      float64 `json:"eval_ms"`
}

// ClientTrace is the client-side record of one query.
type ClientTrace struct {
	EncodeEncryptMs float64 `json:"encode_encrypt_ms"`
	SerializeMs     float64 `json:"serialize_ms"` // input ciphertext(s) (+ keys in per-query key mode)
	RPCWallMs       float64 `json:"rpc_wall_ms"`  // send request -> receive response (includes all CSP/owner work)
	DeserializeMs   float64 `json:"deserialize_ms"`
	DecryptMs       float64 `json:"decrypt_ms"`
	TotalMs         float64 `json:"total_ms"` // whole RequestInference call = end-to-end online latency
	ReqBytes        int64   `json:"req_bytes"`
	ReqInputBytes   int64   `json:"req_input_ct_bytes"`
	ReqKeyBytes     int64   `json:"req_key_bytes"` // 0 in setup key mode
	RespBytes       int64   `json:"resp_bytes"`
	OutLevel        int     `json:"out_level"`
	OutLogScale     float64 `json:"out_log2_scale"`
	// TotalDecryptionMs: from the encrypted predictions being ready at the CSP to the client's final results,
	// measured directly (LR runner; 0 where not recorded)
	TotalDecryptionMs float64 `json:"total_decryption_ms,omitempty"`
}

// SetupTrace records one-time costs (key generation, model encryption and
// enrolment, client key registration).
type SetupTrace struct {
	Owners []OwnerSetup `json:"owners"`
	Client ClientSetup  `json:"client"`
	WallMs float64      `json:"wall_ms"`
}

type OwnerSetup struct {
	Owner          string  `json:"owner"`
	KeyGenMs       float64 `json:"keygen_ms"`
	ModelEncryptMs float64 `json:"model_encrypt_ms"`
	SerializeMs    float64 `json:"serialize_ms"`
	EnrollRPCMs    float64 `json:"enroll_rpc_ms"` // includes CSP-side deserialisation (and disk write for CIFAR/SVHN)
	ReqBytes       int64   `json:"enroll_req_bytes"`
	ModelBytes     int64   `json:"model_ct_bytes"`
	KeyBytes       int64   `json:"key_bytes"`                   // pk + rlk + rotation keys
	ExtraRPCs      int     `json:"enroll_extra_rpcs,omitempty"` // rotation keys sent in further messages (4 GiB gRPC frame limit)
}

type ClientSetup struct {
	KeyGenMs   float64 `json:"keygen_ms"`
	RegisterMs float64 `json:"register_rpc_ms"`
	ReqBytes   int64   `json:"register_req_bytes"`
	KeyBytes   int64   `json:"key_bytes"`
	KeyMode    string  `json:"key_mode"`
}

func ms(d time.Duration) float64 { return float64(d.Nanoseconds()) / 1e6 }

// Ms converts a duration to milliseconds.
func Ms(d time.Duration) float64 { return ms(d) }
