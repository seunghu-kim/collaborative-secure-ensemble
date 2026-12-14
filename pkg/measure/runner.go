package measure

import (
	"bufio"
	"crypto/sha256"
	"encoding/binary"
	"encoding/csv"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"math/big"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"runtime/debug"
	"sort"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/seunghu-kim/snu-mghe/mkrlwe"
)

// ParamsInfo describes the CKKS parameters actually used.
type ParamsInfo struct {
	Profile   string   `json:"profile"`
	LogN      int      `json:"logN"`
	LogSlots  int      `json:"logSlots"`
	Q         []uint64 `json:"Q"`
	P         []uint64 `json:"P"`
	LogQ      float64  `json:"logQ"`
	LogP      float64  `json:"logP"`
	LogScale  float64  `json:"log2_scale"`
	Sigma     float64  `json:"sigma"`
	MaxLevel  int      `json:"max_level"`
	Rotations []int    `json:"rotations"`
}

type OwnerSpec struct {
	ID       string `json:"id"`
	Index    int    `json:"index"` // 0-based owner index within the checkpoint set
	CkptPath string `json:"path"`
}

type AppConfig struct {
	Flooding     mkrlwe.FloodingConfig
	KeyMode      string // "setup": client keys registered once before the queries; "per-query": sent with every request (legacy)
	OwnerTimeout time.Duration
	LayerProfile string // none | basic | detailed
	Encoding     string // float64 (default, published path) | big256 (256-bit encoder for every plaintext)
	ScaleMode    string // metadata (default: biases at Delta, decode at the float64 metadata scale) | exact
	// ReleaseEvalKeys: owners and client drop their own evaluation keys once the CSP has them (memory only;
	// the protocol messages and the arithmetic are unchanged).
	ReleaseEvalKeys bool
	OutDir          string // run output directory (scratch space, e.g. the CSP's on-disk model store)
}

// App is implemented by every application binary (MNIST, FMNIST, SVHN, CIFAR-10).
type App interface {
	Dataset() string
	ModuleDir() string // relative to the repository root
	Dim() int
	Params() ParamsInfo
	Setup(owners []OwnerSpec, cfg AppConfig) (SetupTrace, error)
	// Query runs one complete encrypted-share inference on x (normalised, CHW).
	Query(x []float64) ([]float64, ClientTrace, CSPTrace, error)
	Close()
}

// NumericsOptions is implemented by applications that support the --encode / --scale options
// (non-default values are refused for the others).
type NumericsOptions interface {
	// NumericsDescription describes what encoding and scale mode mean for this application (manifest).
	NumericsDescription(encoding, scaleMode string) (string, error)
}

// MemoryOptions is implemented by applications that support --release-eval-keys.
type MemoryOptions interface{ SupportsReleaseEvalKeys() bool }

// FlagOptions is implemented by applications with options of their own. RegisterFlags is called before the command
// line is parsed; AppOptions after parsing and after SetProfile: it validates the options and returns them for the
// manifest (app_options; a run directory never mixes different app options).
type FlagOptions interface {
	RegisterFlags(fs *flag.FlagSet)
	AppOptions() (map[string]string, error)
}

// ParallelismOptions lets an application describe how its CSP schedules the owners' models (hardware record).
type ParallelismOptions interface{ ParallelismDescription() string }

// ParamsProfiles lets an application expose several CKKS parameter profiles.
type ParamsProfiles interface {
	SetProfile(name string) error
}

type checkpointRec struct {
	Owner  string `json:"owner"`
	Index  int    `json:"index"`
	Path   string `json:"path"`
	SHA256 string `json:"sha256"`
}

type Manifest struct {
	Dataset         string            `json:"dataset"`
	App             string            `json:"app_module"`
	RepoRoot        string            `json:"repo_root"`
	NOwnersCkpt     int               `json:"n_owners_in_checkpoint_set"`
	Owners          []int             `json:"owners"`
	Checkpoints     []checkpointRec   `json:"checkpoints"`
	IndexSource     string            `json:"index_source"` // list | explicit
	IndexList       string            `json:"index_list"`
	IndexListSHA    string            `json:"index_list_sha256"`
	K               int               `json:"k"`
	KHistory        []int             `json:"k_history"`
	IndexPrefix     []int             `json:"index_order_prefix"`
	IndexOffset     int               `json:"index_offset"` // the run takes list entries [offset, offset+k)
	Queries         string            `json:"queries_file"`
	PreprocessingID string            `json:"preprocessing_id"`
	CKKS            ParamsInfo        `json:"ckks"`
	Flooding        floodingRec       `json:"flooding"`
	KeyMode         string            `json:"key_mode"`
	Numerics        numericsRec       `json:"numerics"`
	Memory          memoryRec         `json:"memory"`
	Aggregation     string            `json:"aggregation"`
	AppOptions      map[string]string `json:"app_options,omitempty"`
	CodeVersion     codeVersion       `json:"code_version"`
	RunnerCmd       string            `json:"runner_cmd"`
	Tag             string            `json:"tag"`
	Created         string            `json:"created"`
}

type memoryRec struct {
	ReleaseEvalKeys bool   `json:"release_eval_keys"`
	GOMEMLIMIT      string `json:"gomemlimit_env"`
	GOGC            string `json:"gogc_env"`
}

type numericsRec struct {
	Encoding    string `json:"encoding"`   // float64 | big256
	ScaleMode   string `json:"scale_mode"` // metadata | exact
	Description string `json:"description"`
}

// normalized: manifests written before the numerics options existed used the defaults.
func (n numericsRec) normalized() numericsRec {
	if n.Encoding == "" {
		n.Encoding = "float64"
	}
	if n.ScaleMode == "" {
		n.ScaleMode = "metadata"
	}
	n.Description = ""
	return n
}

type floodingRec struct {
	Spec         string  `json:"spec"`
	String       string  `json:"description"`
	Distribution string  `json:"distribution"`
	Sigma        float64 `json:"sigma"`
	Log2Sigma    float64 `json:"log2_sigma"`
	Bound        uint64  `json:"bound"`
	Sigma2       string  `json:"sigma2,omitempty"`
}

type codeVersion struct {
	GitCommit    string `json:"git_commit"` // HEAD of --repo-root at run time
	GitDirty     bool   `json:"git_dirty"`
	SourceSHA256 string `json:"source_sha256"` // Go sources of the app module, pkg/ and snu-mghe/{mkckks,mkrlwe} under --repo-root (tests excluded)
	GoVersion    string `json:"go_version"`
	// The executable itself: SHA-256 of the running binary and the VCS stamp the Go toolchain embedded at build time
	// (empty when it was built outside a Git checkout). Provenance compares the stamp with git_commit/git_dirty.
	BinarySHA256     string `json:"binary_sha256,omitempty"`
	BuildVCSRevision string `json:"build_vcs_revision,omitempty"`
	BuildVCSModified string `json:"build_vcs_modified,omitempty"`
	BuildVCSTime     string `json:"build_vcs_time,omitempty"`
	Provenance       string `json:"provenance,omitempty"`
}

type hardware struct {
	GOOS       string  `json:"goos"`
	GOARCH     string  `json:"goarch"`
	NumCPU     int     `json:"num_cpu"`
	GOMAXPROCS int     `json:"gomaxprocs"`
	CPU        string  `json:"cpu_model"`
	MemGB      float64 `json:"mem_gb"`
	Hostname   string  `json:"hostname"`
	Parallel   string  `json:"parallelism"`
}

type SampleRecord struct {
	Index        int         `json:"index"`
	Label        int         `json:"label"`
	InputSHA256  string      `json:"input_sha256"`
	NormCheckMax float64     `json:"go_norm_recompute_max_abs_diff"`
	LogitsHE     []float64   `json:"logits_he"`
	PredHE       int         `json:"pred_he"`
	CorrectHE    bool        `json:"correct_he"`
	Segment      int         `json:"segment"`
	Attempt      int         `json:"attempt"`
	WallMs       float64     `json:"runner_wall_ms"`
	Client       ClientTrace `json:"client"`
	CSP          CSPTrace    `json:"csp"`
	PeakRSSMB    float64     `json:"process_peak_rss_mb"`
	HeapInuseMB  float64     `json:"go_heap_inuse_mb_after"`
	LayerProfile string      `json:"layer_profile"`
	Time         string      `json:"time"`
	// Requests sent under this segment's keys so far, including this one and failed attempts
	// (each request makes every participating owner decrypt one evaluated ciphertext at most once;
	// keys are generated per process, i.e. per segment).
	KeyUsesUpperBound int `json:"owner_key_decryptions_upper_bound"`
}

type queryRow struct {
	label int
	raw   []float64
	x     []float64
}

// Main runs the resumable experiment for app with command-line arguments args.
func Main(app App, args []string) error {
	fs := flag.NewFlagSet(app.Dataset(), flag.ExitOnError)
	queries := fs.String("queries", "", "query CSV written by `python -m cnn.cse_nn.he_queries export` (sidecar .json next to it)")
	indexList := fs.String("index-list", "", "index-list JSON (default: the one named in the queries sidecar)")
	k := fs.Int("k", 1, "number of samples: the first k entries of the index list")
	explicit := fs.String("indices", "", "comma-separated official test indices (overrides --k/--index-list; use a new --out)")
	ckptDir := fs.String("ckpt-dir", "", "directory with model_params<i>.json (i = 1..n) or model_params.json")
	n := fs.Int("n", 0, "number of owners in the checkpoint set")
	ownersFlag := fs.String("owners", "", "0-based owner subset that takes part (default: all n); e.g. 0,1,2,3,4,5,6")
	profile := fs.String("profile", "runner", "CKKS parameter profile")
	flood := fs.String("flooding", "legacy", "flooding noise: legacy | exact-pow2:<log2 sigma> | exact-sigma2:<rational sigma^2> | wide:<log2 sigma>,<tailcut> | uniform:<log2 bound>")
	encoding := fs.String("encode", "float64", "plaintext encoder: float64 (published path) | big256 (256-bit encoder for input, weights, biases and masks)")
	scaleMode := fs.String("scale", "metadata", "scale handling: metadata (published path) | exact (biases at the exact rational linear-sum scales from the public profile and circuit; client decodes at the exact output scale; needs --encode big256)")
	releaseKeys := fs.Bool("release-eval-keys", false, "memory option: owners and client drop their own relinearization/rotation keys after sending them to the CSP (needs --key-mode setup)")
	offset := fs.Int("offset", 0, "skip the first <offset> entries of the index list: the run takes entries [offset, offset+k) (e.g. Mac 0/100, server 100/100 of the fixed 200)")
	dryRun := fs.Bool("dry-run", false, "write and check the manifest (options, checkpoints, index selection), print the selection and exit before key generation")
	keyMode := fs.String("key-mode", "setup", "setup: client keys registered once before the queries; per-query: sent with each request (legacy)")
	layerProfile := fs.String("layer-profile", "basic", "none | basic (per-layer time/ops/levels) | detailed (+ Go heap after each layer)")
	out := fs.String("out", "", "output directory (manifest.json, samples.jsonl, failures.jsonl, segments.jsonl, summary.json)")
	retries := fs.Int("retries", 2, "retries per failed sample within this run")
	ownerTimeout := fs.Duration("owner-timeout", 10*time.Minute, "timeout of one owner decryption-share RPC")
	allowCode := fs.Bool("allow-code-change", false, "resume even if the Go sources changed (recorded per segment)")
	tag := fs.String("tag", "", "free-text label stored in the manifest")
	repoRootFlag := fs.String("repo-root", "", "repository root (default: nearest parent with .git)")
	stopAfter := fs.Duration("stop-after", 0, "stop starting new samples after this wall time (e.g. 20h); rerun the same command to resume")
	if fo, ok := app.(FlagOptions); ok {
		fo.RegisterFlags(fs)
	}
	fs.Parse(args)

	if *out == "" || *queries == "" || *ckptDir == "" || *n <= 0 {
		return errors.New("--out, --queries, --ckpt-dir and --n are required")
	}
	if pp, ok := app.(ParamsProfiles); ok {
		if err := pp.SetProfile(*profile); err != nil {
			return err
		}
	} else if *profile != "runner" {
		return fmt.Errorf("%s has only the 'runner' profile", app.Dataset())
	}
	fcfg, err := ParseFlooding(*flood)
	if err != nil {
		return err
	}
	num := numericsRec{Encoding: *encoding, ScaleMode: *scaleMode}
	if (*encoding != "float64" && *encoding != "big256") || (*scaleMode != "metadata" && *scaleMode != "exact") {
		return fmt.Errorf("--encode float64|big256, --scale metadata|exact")
	}
	if *scaleMode == "exact" && *encoding != "big256" {
		return fmt.Errorf("--scale exact needs --encode big256")
	}
	if no, ok := app.(NumericsOptions); ok {
		d, err := no.NumericsDescription(*encoding, *scaleMode)
		if err != nil {
			return err
		}
		num.Description = d
	} else if *encoding != "float64" || *scaleMode != "metadata" {
		return fmt.Errorf("%s supports only --encode float64 --scale metadata", app.Dataset())
	}
	if *releaseKeys {
		if mo, ok := app.(MemoryOptions); !ok || !mo.SupportsReleaseEvalKeys() {
			return fmt.Errorf("%s does not support --release-eval-keys", app.Dataset())
		}
		if *keyMode != "setup" {
			return fmt.Errorf("--release-eval-keys needs --key-mode setup")
		}
	}
	if *keyMode != "setup" && *keyMode != "per-query" {
		return fmt.Errorf("--key-mode must be setup or per-query")
	}
	repoRoot := *repoRootFlag
	if repoRoot == "" {
		repoRoot = findRepoRoot()
	}
	repoRoot, _ = filepath.Abs(repoRoot)

	// ---------------- queries sidecar, index order
	var side struct {
		Dataset         string    `json:"dataset"`
		Dim             int       `json:"dim"`
		PreprocessingID string    `json:"preprocessing_id"`
		Mean            []float64 `json:"mean"`
		Std             []float64 `json:"std"`
		IndexList       string    `json:"index_list"`
		IndexListSHA    string    `json:"index_list_sha256"`
		ShapeCHW        []int     `json:"shape_chw"`
	}
	sidePath := strings.TrimSuffix(*queries, filepath.Ext(*queries)) + ".json"
	if err := readJSON(sidePath, &side); err != nil {
		return fmt.Errorf("queries sidecar %s: %v", sidePath, err)
	}
	if side.Dataset != app.Dataset() || side.Dim != app.Dim() {
		return fmt.Errorf("queries are for %s/dim %d, runner is %s/dim %d", side.Dataset, side.Dim, app.Dataset(), app.Dim())
	}
	var order []int
	listPath, listSHA, source := "", "", "list"
	if *explicit != "" {
		source = "explicit"
		for _, s := range strings.Split(*explicit, ",") {
			v, err := strconv.Atoi(strings.TrimSpace(s))
			if err != nil {
				return fmt.Errorf("--indices: %v", err)
			}
			order = append(order, v)
		}
		listSHA = sha256Ints(order)
		*k = len(order)
	} else {
		listPath = *indexList
		if listPath == "" {
			listPath = filepath.Join(filepath.Dir(*queries), "..", "..", side.IndexList)
		}
		var li struct {
			Dataset string `json:"dataset"`
			SHA256  string `json:"sha256"`
			Order   []int  `json:"order"`
		}
		if err := readJSON(listPath, &li); err != nil {
			return fmt.Errorf("index list %s: %v", listPath, err)
		}
		if li.Dataset != app.Dataset() || sha256Ints(li.Order) != li.SHA256 || li.SHA256 != side.IndexListSHA {
			return fmt.Errorf("index list %s does not match the dataset / its hash / the queries file", listPath)
		}
		sel, err := SelectRange(li.Order, *offset, *k)
		if err != nil {
			return err
		}
		order, listSHA = sel, li.SHA256
	}
	seen := map[int]bool{}
	for _, v := range order {
		if seen[v] {
			return fmt.Errorf("index %d appears twice", v)
		}
		seen[v] = true
	}

	// ---------------- owners and checkpoints
	ownerIdx := make([]int, 0, *n)
	if *ownersFlag == "" {
		for i := 0; i < *n; i++ {
			ownerIdx = append(ownerIdx, i)
		}
	} else {
		for _, s := range strings.Split(*ownersFlag, ",") {
			v, err := strconv.Atoi(strings.TrimSpace(s))
			if err != nil || v < 0 || v >= *n {
				return fmt.Errorf("--owners: bad owner %q for n=%d", s, *n)
			}
			ownerIdx = append(ownerIdx, v)
		}
		sort.Ints(ownerIdx)
	}
	var owners []OwnerSpec
	var ckrecs []checkpointRec
	for _, i := range ownerIdx {
		p := filepath.Join(*ckptDir, fmt.Sprintf("model_params%d.json", i+1))
		if *n == 1 {
			p = filepath.Join(*ckptDir, "model_params.json")
		}
		h, err := sha256File(p)
		if err != nil {
			return fmt.Errorf("checkpoint %s: %v", p, err)
		}
		ap, _ := filepath.Abs(p)
		rp := ap
		if r, err := filepath.Rel(repoRoot, ap); err == nil && !strings.HasPrefix(r, "..") {
			rp = r
		}
		id := fmt.Sprintf("owner%d", i)
		owners = append(owners, OwnerSpec{ID: id, Index: i, CkptPath: ap})
		ckrecs = append(ckrecs, checkpointRec{Owner: id, Index: i, Path: rp, SHA256: h})
	}

	cv := codeVersion{GoVersion: runtime.Version()}
	cv.GitCommit, cv.GitDirty = gitInfo(repoRoot)
	cv.SourceSHA256 = sourceHash(repoRoot, app.ModuleDir())
	binaryProvenance(&cv)
	if !strings.HasPrefix(cv.Provenance, "consistent") {
		fmt.Fprintf(os.Stderr, "warning: %s\n", cv.Provenance)
	}
	var appOpts map[string]string
	if fo, ok := app.(FlagOptions); ok {
		o, err := fo.AppOptions()
		if err != nil {
			return err
		}
		appOpts = o
	}
	man := Manifest{Dataset: app.Dataset(), App: app.ModuleDir(), RepoRoot: repoRoot, NOwnersCkpt: *n, Owners: ownerIdx,
		Checkpoints: ckrecs, IndexSource: source, IndexList: relTo(repoRoot, listPath), IndexListSHA: listSHA, K: *k,
		KHistory: []int{*k}, IndexPrefix: order, IndexOffset: *offset, Queries: relTo(repoRoot, *queries), PreprocessingID: side.PreprocessingID,
		CKKS: app.Params(), Flooding: floodRec(*flood, fcfg), KeyMode: *keyMode, Numerics: num,
		Memory:      memoryRec{ReleaseEvalKeys: *releaseKeys, GOMEMLIMIT: os.Getenv("GOMEMLIMIT"), GOGC: os.Getenv("GOGC")},
		Aggregation: "sum of the owners' encrypted logits (CSP), argmax after the client's final decryption",
		AppOptions:  appOpts, CodeVersion: cv, RunnerCmd: strings.Join(os.Args, " "), Tag: *tag, Created: time.Now().Format(time.RFC3339)}

	if err := os.MkdirAll(*out, 0o755); err != nil {
		return err
	}
	manPath := filepath.Join(*out, "manifest.json")
	if _, err := os.Stat(manPath); err == nil {
		var old Manifest
		if err := readJSON(manPath, &old); err != nil {
			return err
		}
		if err := compatible(old, man, *allowCode); err != nil {
			return fmt.Errorf("cannot resume %s: %v", *out, err)
		}
		if man.K > old.K {
			man.KHistory = append(old.KHistory, man.K)
		} else {
			man.KHistory = old.KHistory
			if man.K < old.K { // never shrink the recorded request
				man.K, man.IndexPrefix = old.K, old.IndexPrefix
			}
		}
		man.Created = old.Created
	}
	if err := writeJSON(manPath, man); err != nil {
		return err
	}
	if *dryRun {
		fmt.Printf("[%s] dry run: manifest %s; offset %d, k %d, indices %v; numerics %+v; memory %+v; flooding %s (sigma2 %s)\n",
			app.Dataset(), manPath, *offset, len(order), order, man.Numerics, man.Memory, man.Flooding.Spec, man.Flooding.Sigma2)
		return nil
	}

	// ---------------- what is already done
	samplesPath := filepath.Join(*out, "samples.jsonl")
	done, err := readDone(samplesPath)
	if err != nil {
		return err
	}
	var todo []int
	for _, idx := range order {
		if !done[idx] {
			todo = append(todo, idx)
		}
	}
	segment := countLines(filepath.Join(*out, "segments.jsonl"))
	fmt.Printf("[%s] k=%d: %d already completed, %d to run (segment %d)\n", app.Dataset(), len(order), len(order)-len(todo), len(todo), segment)
	if len(todo) == 0 {
		return writeSummary(*out, man)
	}

	rows, err := loadQueries(*queries, todo, app.Dim())
	if err != nil {
		return err
	}
	for _, idx := range todo {
		if _, ok := rows[idx]; !ok {
			return fmt.Errorf("index %d is not in %s (re-export with a larger --k)", idx, *queries)
		}
	}

	// ---------------- setup (one-time per process)
	t0 := time.Now()
	st, err := app.Setup(owners, AppConfig{Flooding: fcfg, Encoding: *encoding, ScaleMode: *scaleMode, ReleaseEvalKeys: *releaseKeys, KeyMode: *keyMode, OwnerTimeout: *ownerTimeout, LayerProfile: *layerProfile, OutDir: *out})
	if err != nil {
		return fmt.Errorf("setup: %v", err)
	}
	defer app.Close()
	st.WallMs = ms(time.Since(t0))
	seg := map[string]interface{}{"segment": segment, "started": t0.Format(time.RFC3339), "setup": st,
		"hardware": hw(app), "code_version": cv, "layer_profile": *layerProfile, "owner_timeout": ownerTimeout.String(),
		"todo": len(todo), "runner_cmd": man.RunnerCmd}
	if err := appendJSONL(filepath.Join(*out, "segments.jsonl"), seg); err != nil {
		return err
	}
	fmt.Printf("[%s] setup %.1f s\n", app.Dataset(), st.WallMs/1000)

	// ---------------- queries
	var failed []int
	keyUses := 0
	for qi, idx := range todo {
		if *stopAfter > 0 && time.Since(t0) > *stopAfter {
			fmt.Printf("[%s] --stop-after %s reached after %d samples; rerun the same command to resume\n",
				app.Dataset(), stopAfter.String(), qi)
			break
		}
		row := rows[idx]
		normDiff := normCheck(row.raw, row.x, side.Mean, side.Std, side.ShapeCHW)
		var rec *SampleRecord
		for attempt := 1; attempt <= *retries+1; attempt++ {
			ts := time.Now()
			keyUses++
			logits, ctr, cspTr, err := app.Query(row.x)
			if err != nil {
				appendJSONL(filepath.Join(*out, "failures.jsonl"), map[string]interface{}{"index": idx, "attempt": attempt,
					"segment": segment, "error": err.Error(), "time": time.Now().Format(time.RFC3339)})
				fmt.Printf("[%s] index %d attempt %d failed: %v\n", app.Dataset(), idx, attempt, err)
				continue
			}
			pred := argmax(logits)
			var m runtime.MemStats
			if *layerProfile == "detailed" {
				runtime.ReadMemStats(&m)
			}
			rec = &SampleRecord{Index: idx, Label: row.label, InputSHA256: sha256Floats(row.x), NormCheckMax: normDiff,
				LogitsHE: logits, PredHE: pred, CorrectHE: pred == row.label, Segment: segment, Attempt: attempt,
				WallMs: ms(time.Since(ts)), Client: ctr, CSP: cspTr, PeakRSSMB: peakRSSMB(),
				HeapInuseMB: float64(m.HeapInuse) / (1 << 20), LayerProfile: *layerProfile, Time: time.Now().Format(time.RFC3339),
				KeyUsesUpperBound: keyUses}
			break
		}
		if rec == nil {
			failed = append(failed, idx)
			continue
		}
		if err := appendJSONL(samplesPath, rec); err != nil {
			return err
		}
		fmt.Printf("[%s] %d/%d index %d label %d pred %d  end-to-end %.2f s\n", app.Dataset(), qi+1, len(todo), idx,
			row.label, rec.PredHE, rec.Client.TotalMs/1000)
	}
	if len(failed) > 0 {
		fmt.Printf("[%s] %d samples failed after retries (rerun to retry): %v\n", app.Dataset(), len(failed), failed)
	}
	return writeSummary(*out, man)
}

// ParseFlooding turns a flag value into a validated flooding configuration.
func ParseFlooding(s string) (mkrlwe.FloodingConfig, error) {
	switch {
	case s == "legacy":
		return mkrlwe.LegacyFloodingConfig(), nil
	case strings.HasPrefix(s, "exact-pow2:"):
		v, err := strconv.Atoi(strings.TrimPrefix(s, "exact-pow2:"))
		if err != nil || v < 0 {
			return mkrlwe.FloodingConfig{}, fmt.Errorf("bad %q", s)
		}
		return mkrlwe.ExactDiscreteGaussianFloodingConfigPow2(uint(v)), nil
	case strings.HasPrefix(s, "exact-sigma2:"):
		// exact discrete Gaussian with a rational sigma^2 given as "a" or "a/b" (big.Rat syntax)
		r, ok := new(big.Rat).SetString(strings.TrimPrefix(s, "exact-sigma2:"))
		if !ok || r.Sign() <= 0 {
			return mkrlwe.FloodingConfig{}, fmt.Errorf("bad %q", s)
		}
		return mkrlwe.ExactDiscreteGaussianFloodingConfig(r), nil
	case strings.HasPrefix(s, "wide:"):
		p := strings.Split(strings.TrimPrefix(s, "wide:"), ",")
		if len(p) != 2 {
			return mkrlwe.FloodingConfig{}, fmt.Errorf("bad %q", s)
		}
		a, e1 := strconv.ParseFloat(p[0], 64)
		b, e2 := strconv.ParseFloat(p[1], 64)
		if e1 != nil || e2 != nil {
			return mkrlwe.FloodingConfig{}, fmt.Errorf("bad %q", s)
		}
		return mkrlwe.WideGaussianFloodingConfig(a, b), nil
	case strings.HasPrefix(s, "uniform:"):
		v, err := strconv.Atoi(strings.TrimPrefix(s, "uniform:"))
		if err != nil || v < 0 {
			return mkrlwe.FloodingConfig{}, fmt.Errorf("bad %q", s)
		}
		return mkrlwe.UniformFloodingConfig(uint(v)), nil
	}
	return mkrlwe.FloodingConfig{}, fmt.Errorf("unknown flooding %q", s)
}

func floodRec(spec string, c mkrlwe.FloodingConfig) floodingRec {
	r := floodingRec{Spec: spec, String: c.String(), Distribution: c.Distribution.String(), Sigma: c.Sigma,
		Bound: c.Bound, Sigma2: c.Sigma2}
	if c.Sigma > 0 {
		r.Log2Sigma = math.Log2(c.Sigma)
	}
	return r
}

func compatible(old, cur Manifest, allowCode bool) error {
	var diffs []string
	chk := func(name string, a, b interface{}) {
		ja, _ := json.Marshal(a)
		jb, _ := json.Marshal(b)
		if string(ja) != string(jb) {
			diffs = append(diffs, fmt.Sprintf("%s: %s != %s", name, ja, jb))
		}
	}
	chk("dataset", old.Dataset, cur.Dataset)
	chk("owners", old.Owners, cur.Owners)
	chk("n_owners_in_checkpoint_set", old.NOwnersCkpt, cur.NOwnersCkpt)
	var oh, ch []string
	for _, c := range old.Checkpoints {
		oh = append(oh, c.Owner+":"+c.SHA256)
	}
	for _, c := range cur.Checkpoints {
		ch = append(ch, c.Owner+":"+c.SHA256)
	}
	chk("checkpoint sha256", oh, ch)
	chk("index_source", old.IndexSource, cur.IndexSource)
	chk("index_list_sha256", old.IndexListSHA, cur.IndexListSHA)
	chk("preprocessing_id", old.PreprocessingID, cur.PreprocessingID)
	chk("ckks", old.CKKS, cur.CKKS)
	chk("flooding", old.Flooding.String, cur.Flooding.String)
	chk("flooding_sigma2", old.Flooding.Sigma2, cur.Flooding.Sigma2)
	chk("numerics", old.Numerics.normalized(), cur.Numerics.normalized())
	chk("key_mode", old.KeyMode, cur.KeyMode)
	chk("index_offset", old.IndexOffset, cur.IndexOffset)
	// timing runs: never mix memory settings (release of evaluation keys, Go GC environment) in one directory
	chk("memory", old.Memory, cur.Memory)
	chk("app_options", old.AppOptions, cur.AppOptions)
	if !allowCode {
		chk("source_sha256", old.CodeVersion.SourceSHA256, cur.CodeVersion.SourceSHA256)
	}
	m := len(old.IndexPrefix)
	if len(cur.IndexPrefix) < m {
		m = len(cur.IndexPrefix)
	}
	for i := 0; i < m; i++ {
		if old.IndexPrefix[i] != cur.IndexPrefix[i] {
			diffs = append(diffs, fmt.Sprintf("index order differs at position %d", i))
			break
		}
	}
	if len(diffs) > 0 {
		return errors.New(strings.Join(diffs, "; "))
	}
	return nil
}

func readDone(path string) (map[int]bool, error) {
	done := map[int]bool{}
	f, err := os.Open(path)
	if os.IsNotExist(err) {
		return done, nil
	}
	if err != nil {
		return nil, err
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<28)
	bad := 0
	for sc.Scan() {
		var r struct {
			Index *int `json:"index"`
		}
		if json.Unmarshal(sc.Bytes(), &r) != nil || r.Index == nil {
			bad++ // e.g. a line truncated by a crash: the sample is simply run again
			continue
		}
		done[*r.Index] = true
	}
	if bad > 0 {
		fmt.Printf("warning: %d unreadable lines in %s ignored\n", bad, path)
	}
	return done, sc.Err()
}

func loadQueries(path string, need []int, dim int) (map[int]queryRow, error) {
	want := map[int]bool{}
	for _, v := range need {
		want[v] = true
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	r := csv.NewReader(bufio.NewReaderSize(f, 1<<20))
	r.ReuseRecord = true
	hdr, err := r.Read()
	if err != nil {
		return nil, err
	}
	if len(hdr) != 2+2*dim || hdr[0] != "index" || hdr[1] != "label" {
		return nil, fmt.Errorf("%s: unexpected header (want index,label,raw*%d,x*%d)", path, dim, dim)
	}
	out := map[int]queryRow{}
	for {
		rec, err := r.Read()
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, err
		}
		idx, err := strconv.Atoi(rec[0])
		if err != nil {
			return nil, err
		}
		if !want[idx] {
			continue
		}
		lab, _ := strconv.Atoi(rec[1])
		q := queryRow{label: lab, raw: make([]float64, dim), x: make([]float64, dim)}
		for j := 0; j < dim; j++ {
			if q.raw[j], err = strconv.ParseFloat(rec[2+j], 64); err != nil {
				return nil, err
			}
			if q.x[j], err = strconv.ParseFloat(rec[2+dim+j], 64); err != nil {
				return nil, err
			}
		}
		out[idx] = q
	}
	return out, nil
}

// normCheck recomputes (uint8/255 - mean_c)/std_c in float32 (the numpy
// float32 pipeline) from the raw pixels and returns max |that - x|.
func normCheck(raw, x []float64, mean, std []float64, shape []int) float64 {
	c, hw := shape[0], shape[1]*shape[2]
	mx := 0.0
	for ch := 0; ch < c; ch++ {
		m, s := float32(mean[ch]), float32(std[ch])
		for j := 0; j < hw; j++ {
			v := float32(raw[ch*hw+j]) / float32(255)
			v = (v - m) / s
			if d := math.Abs(float64(v) - x[ch*hw+j]); d > mx {
				mx = d
			}
		}
	}
	return mx
}

func argmax(v []float64) int {
	b := 0
	for i := range v {
		if v[i] > v[b] {
			b = i
		}
	}
	return b
}

func sha256Floats(v []float64) string {
	b := make([]byte, 8*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint64(b[8*i:], math.Float64bits(x))
	}
	h := sha256.Sum256(b)
	return hex.EncodeToString(h[:])
}

func sha256Ints(v []int) string {
	b := make([]byte, 8*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint64(b[8*i:], uint64(int64(x)))
	}
	h := sha256.Sum256(b)
	return hex.EncodeToString(h[:])
}

func sha256File(p string) (string, error) {
	b, err := os.ReadFile(p)
	if err != nil {
		return "", err
	}
	h := sha256.Sum256(b)
	return hex.EncodeToString(h[:]), nil
}

func readJSON(p string, v interface{}) error {
	b, err := os.ReadFile(p)
	if err != nil {
		return err
	}
	return json.Unmarshal(b, v)
}

func writeJSON(p string, v interface{}) error {
	b, err := json.MarshalIndent(v, "", " ")
	if err != nil {
		return err
	}
	tmp := p + ".tmp"
	if err := os.WriteFile(tmp, b, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, p)
}

func appendJSONL(p string, v interface{}) error {
	b, err := json.Marshal(v)
	if err != nil {
		return err
	}
	f, err := os.OpenFile(p, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
	if err != nil {
		return err
	}
	defer f.Close()
	if _, err := f.Write(append(b, '\n')); err != nil {
		return err
	}
	return f.Sync()
}

func countLines(p string) int {
	b, err := os.ReadFile(p)
	if err != nil {
		return 0
	}
	return strings.Count(string(b), "\n")
}

func relTo(root, p string) string {
	if p == "" {
		return ""
	}
	ap, _ := filepath.Abs(p)
	if r, err := filepath.Rel(root, ap); err == nil && !strings.HasPrefix(r, "..") {
		return r
	}
	return ap
}

func findRepoRoot() string {
	d, _ := os.Getwd()
	for {
		if _, err := os.Stat(filepath.Join(d, ".git")); err == nil {
			return d
		}
		p := filepath.Dir(d)
		if p == d {
			wd, _ := os.Getwd()
			return wd
		}
		d = p
	}
}

func gitInfo(root string) (string, bool) {
	c, err := exec.Command("git", "-C", root, "rev-parse", "HEAD").Output()
	if err != nil {
		return "", false
	}
	s, _ := exec.Command("git", "-C", root, "status", "--porcelain", "--untracked-files=no").Output()
	return strings.TrimSpace(string(c)), len(strings.TrimSpace(string(s))) > 0
}

// binaryProvenance records the running executable's SHA-256 and the VCS stamp of its build (debug.ReadBuildInfo) and
// states whether they are consistent with --repo-root (git_commit, git_dirty). source_sha256 always describes the
// sources under --repo-root; only a "consistent" verdict says the binary was built from that clean commit.
func binaryProvenance(cv *codeVersion) {
	if exe, err := os.Executable(); err == nil {
		if f, err := os.Open(exe); err == nil {
			h := sha256.New()
			if _, err := io.Copy(h, f); err == nil {
				cv.BinarySHA256 = hex.EncodeToString(h.Sum(nil))
			}
			f.Close()
		}
	}
	if bi, ok := debug.ReadBuildInfo(); ok {
		for _, st := range bi.Settings {
			switch st.Key {
			case "vcs.revision":
				cv.BuildVCSRevision = st.Value
			case "vcs.modified":
				cv.BuildVCSModified = st.Value
			case "vcs.time":
				cv.BuildVCSTime = st.Value
			}
		}
	}
	switch {
	case cv.BuildVCSRevision == "":
		cv.Provenance = "unverified: the binary carries no VCS stamp (built outside a Git checkout or with -buildvcs=false); " +
			"source_sha256/git_commit describe --repo-root, not necessarily this binary"
	case cv.BuildVCSRevision != cv.GitCommit:
		cv.Provenance = fmt.Sprintf("mismatch: binary built from %s, --repo-root HEAD is %s", cv.BuildVCSRevision, cv.GitCommit)
	case cv.BuildVCSModified == "true":
		cv.Provenance = "unverified: binary built from " + cv.BuildVCSRevision + " with a modified working tree (Go's " +
			"vcs.modified also counts untracked files)"
	case cv.GitDirty:
		cv.Provenance = "mismatch: binary built from the clean commit, but --repo-root has uncommitted tracked changes"
	default:
		cv.Provenance = "consistent: binary built from the clean commit " + cv.GitCommit
	}
}

// sourceHash hashes the non-test Go sources that determine the protocol.
func sourceHash(root, module string) string {
	var files []string
	for _, d := range []string{module, "pkg", "snu-mghe/mkckks", "snu-mghe/mkrlwe"} {
		filepath.Walk(filepath.Join(root, d), func(p string, info os.FileInfo, err error) error {
			if err == nil && !info.IsDir() && strings.HasSuffix(p, ".go") && !strings.HasSuffix(p, "_test.go") {
				files = append(files, p)
			}
			return nil
		})
	}
	sort.Strings(files)
	h := sha256.New()
	for _, p := range files {
		b, _ := os.ReadFile(p)
		r, _ := filepath.Rel(root, p)
		fmt.Fprintf(h, "%s\x00%d\x00", r, len(b))
		h.Write(b)
	}
	return hex.EncodeToString(h.Sum(nil))
}

func hw(app App) hardware {
	h := hardware{GOOS: runtime.GOOS, GOARCH: runtime.GOARCH, NumCPU: runtime.NumCPU(), GOMAXPROCS: runtime.GOMAXPROCS(0),
		Parallel: "one query at a time; CSP evaluates owners' models sequentially; owner share requests are sent in parallel " +
			"(one goroutine per owner, all processes on this host, gRPC over loopback)"}
	if po, ok := app.(ParallelismOptions); ok {
		h.Parallel = po.ParallelismDescription()
	}
	h.Hostname, _ = os.Hostname()
	switch runtime.GOOS {
	case "darwin":
		if b, err := exec.Command("sysctl", "-n", "machdep.cpu.brand_string").Output(); err == nil {
			h.CPU = strings.TrimSpace(string(b))
		}
		if b, err := exec.Command("sysctl", "-n", "hw.memsize").Output(); err == nil {
			v, _ := strconv.ParseFloat(strings.TrimSpace(string(b)), 64)
			h.MemGB = v / (1 << 30)
		}
	case "linux":
		if b, err := os.ReadFile("/proc/cpuinfo"); err == nil {
			for _, l := range strings.Split(string(b), "\n") {
				if strings.HasPrefix(l, "model name") {
					h.CPU = strings.TrimSpace(strings.SplitN(l, ":", 2)[1])
					break
				}
			}
		}
		if b, err := os.ReadFile("/proc/meminfo"); err == nil {
			var kb float64
			fmt.Sscanf(strings.SplitN(string(b), "\n", 2)[0], "MemTotal: %f kB", &kb)
			h.MemGB = kb / (1 << 20)
		}
	}
	return h
}

// peakRSSMB is the peak resident set size of this process since it started
// (getrusage ru_maxrss: bytes on macOS, KiB on Linux), in MiB.
func peakRSSMB() float64 {
	var ru syscall.Rusage
	if syscall.Getrusage(syscall.RUSAGE_SELF, &ru) != nil {
		return -1
	}
	if runtime.GOOS == "darwin" {
		return float64(ru.Maxrss) / (1 << 20)
	}
	return float64(ru.Maxrss) / 1024
}

// PeakRSSMB is the process peak resident set size in MiB (-1 if unavailable).
func PeakRSSMB() float64 { return peakRSSMB() }

// SelectRange returns the list entries [offset, offset+k), refusing ranges outside the list.
func SelectRange(order []int, offset, k int) ([]int, error) {
	if offset < 0 || k <= 0 || offset+k > len(order) {
		return nil, fmt.Errorf("index range [%d, %d) is outside the list of %d entries", offset, offset+k, len(order))
	}
	return append([]int(nil), order[offset:offset+k]...), nil
}
