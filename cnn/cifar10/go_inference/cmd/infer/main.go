// Command infer runs the real encrypted-share CIFAR-10 protocol (NN3, or NN3Res with --model nn3res) on fixed
// official test indices with resumable, per-sample logging (see pkg/measure).
//
//	go run ./cmd/infer --queries Q.csv --ckpt-dir DIR --n 10 --k 200 --out OUT [--owners 0,..,6]
//	    [--model nn3|nn3res] [--workers W] [--verify-sequential] [--csp-memory published|lean] [--drop-page-cache]
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"runtime/debug"
	"strconv"
	"time"

	"cnn/cifar10/go_inference/client"
	"cnn/cifar10/go_inference/common"
	"cnn/cifar10/go_inference/dataowner"
	nn3 "cnn/cifar10/go_inference/experiment"
	"cnn/cifar10/go_inference/server"
	"secure-ensemble/pkg/measure"

	"github.com/seunghu-kim/snu-mghe/mkckks"
)

type app struct {
	profile  string
	params   mkckks.Parameters
	csp      *server.CSPServer
	owners   map[string]*dataowner.DataOwner
	cl       *client.Client
	cleanups []func()
	store    string

	// options of this application (measure.FlagOptions)
	model         string // nn3 | nn3res
	workers       int
	verifySeq     bool
	cspMemory     string // published | lean
	dropPageCache bool
}

// RegisterFlags implements measure.FlagOptions.
func (a *app) RegisterFlags(fs *flag.FlagSet) {
	fs.StringVar(&a.model, "model", nn3.ModelNN3, "model: nn3 (published) | nn3res (NN3 + one residual block; needs --profile N16-R24A)")
	fs.IntVar(&a.workers, "workers", 1, "owners evaluated concurrently by the CSP within one query (1 = sequential, published path; >1 needs --encode big256 --scale exact)")
	fs.BoolVar(&a.verifySeq, "verify-sequential", false, "diagnostic (--workers > 1): also evaluate the owners sequentially and compare the encrypted owner sums coefficient by coefficient (parallel.verify_sequential in samples.jsonl)")
	fs.StringVar(&a.cspMemory, "csp-memory", "published", "CSP store and memory handling: published (gob store, published path) | lean (record store without gob message buffers, rotation-key continuations appended, model read back one ciphertext at a time, freed memory returned to the OS after each owner)")
	fs.BoolVar(&a.dropPageCache, "drop-page-cache", false, "Linux: fsync and drop the page cache of every CSP store file (POSIX_FADV_DONTNEED); no effect elsewhere")
}

// AppOptions implements measure.FlagOptions (validated after parsing and SetProfile).
func (a *app) AppOptions() (map[string]string, error) {
	if err := nn3.CheckModelProfile(a.model, a.profile); err != nil {
		return nil, err
	}
	if a.workers < 1 {
		return nil, fmt.Errorf("--workers must be >= 1")
	}
	if a.verifySeq && a.workers < 2 {
		return nil, fmt.Errorf("--verify-sequential needs --workers > 1")
	}
	if a.cspMemory != "published" && a.cspMemory != "lean" {
		return nil, fmt.Errorf("--csp-memory published|lean")
	}
	return map[string]string{"model": a.model, "workers": strconv.Itoa(a.workers), "verify_sequential": strconv.FormatBool(a.verifySeq),
		"csp_memory": a.cspMemory, "drop_page_cache": strconv.FormatBool(a.dropPageCache)}, nil
}

// ParallelismDescription implements measure.ParallelismOptions.
func (a *app) ParallelismDescription() string {
	csp := "CSP evaluates owners' models sequentially"
	if a.workers > 1 {
		csp = fmt.Sprintf("CSP evaluates up to %d owners' models concurrently (one worker each)", a.workers)
	}
	return "one query at a time; " + csp + "; owner share requests are sent in parallel (one goroutine per owner, all " +
		"processes on this host, gRPC over loopback)"
}

func (a *app) Dataset() string   { return "cifar10" }
func (a *app) ModuleDir() string { return "cnn/cifar10/go_inference" }
func (a *app) Dim() int          { return 3072 }

func (a *app) SetProfile(name string) error {
	p, err := nn3.ProfileParameters(name)
	if err != nil {
		return err
	}
	a.profile, a.params = name, p
	return nil
}

// SupportsReleaseEvalKeys implements measure.MemoryOptions. Owners always clear their keys after enrollment
// (published runner); the option additionally makes the client drop its evaluation keys after RegisterKeys and
// the CSP skip its unused global in-memory copies of the owners' keys (it loads them per owner from disk).
func (a *app) SupportsReleaseEvalKeys() bool { return true }

// NumericsDescription implements measure.NumericsOptions.
func (a *app) NumericsDescription(encoding, scaleMode string) (string, error) {
	d := "float64 encoder (Lattigo v2.3 Encoder)"
	if encoding == "big256" {
		d = "256-bit encoder (Lattigo v2.3 EncoderBigComplex, coefficients reduced mod q_j) for the client input, " +
			"owner weights and biases and CSP masks"
	}
	if scaleMode == "exact" {
		if err := nn3.CheckModelProfile(a.model, a.profile); err != nil {
			return "", err
		}
		es := common.ComputeExactScales(a.params, a.model == nn3.ModelNN3Res)
		d += fmt.Sprintf("; exact scales from the public profile and NN3 circuit (common.ComputeExactScales): first-term "+
			"accumulators in conv2/fc1; owners encode the conv1/conv2/fc1/fc2 biases at T_k (metadata %.17g, %.17g, %.17g, "+
			"%.17g); client checks the received level %d / metadata and decodes in 256-bit at T_out",
			es.Meta[0], es.Meta[1], es.Meta[2], es.Meta[3], es.OutLevel)
	} else {
		d += "; biases at Delta; Enc(0) accumulators; client decodes at the float64 metadata scale"
	}
	return d, nil
}

func (a *app) Params() measure.ParamsInfo {
	return measure.DescribeParams(a.profile, a.params, nn3.RunnerRotations())
}

func (a *app) Setup(specs []measure.OwnerSpec, cfg measure.AppConfig) (measure.SetupTrace, error) {
	var st measure.SetupTrace
	a.store = filepath.Join(cfg.OutDir, fmt.Sprintf("csp_disk_%d", os.Getpid()))
	server.StorageDir = a.store
	a.csp = server.NewCSPServer(a.params)
	a.csp.OwnerTimeout = cfg.OwnerTimeout
	a.csp.SetLayerProfile(cfg.LayerProfile)
	hp, exact := cfg.Encoding == "big256", cfg.ScaleMode == "exact"
	a.csp.HighPrecEncode, a.csp.AccFirst = hp, exact
	a.csp.SkipGlobalKeyCopies = cfg.ReleaseEvalKeys // memory option: no unused global copies of the owners' keys
	a.csp.Model, a.csp.Workers, a.csp.VerifySequential = a.model, a.workers, a.verifySeq
	a.csp.LeanStore, a.csp.DropPageCache = a.cspMemory == "lean", a.dropPageCache
	common.Probe("csp_started")
	addr, err := common.GetAvailableAddress()
	if err != nil {
		return st, err
	}
	if err := a.csp.Start(addr); err != nil {
		return st, err
	}
	a.owners = map[string]*dataowner.DataOwner{}
	for _, sp := range specs {
		o, err := dataowner.NewDataOwner(sp.ID, a.params, addr)
		if err != nil {
			return st, err
		}
		if err := o.GenerateKeys(); err != nil {
			return st, err
		}
		common.Probe(sp.ID + "/keygen")
		o.HighPrecEncode, o.ExactBiasScales, o.LeanMemory = hp, exact, a.cspMemory == "lean"
		if err := o.SetFloodingConfig(cfg.Flooding); err != nil {
			return st, err
		}
		oaddr, err := common.GetAvailableAddress()
		if err != nil {
			return st, err
		}
		cleanup, err := o.StartServer(oaddr)
		if err != nil {
			return st, err
		}
		a.cleanups = append(a.cleanups, cleanup)
		if err := a.csp.ConnectToDataOwner(sp.ID, oaddr); err != nil {
			return st, err
		}
		b, err := os.ReadFile(sp.CkptPath)
		if err != nil {
			return st, err
		}
		var m common.ModelParams
		if err := json.Unmarshal(b, &m); err != nil {
			return st, fmt.Errorf("%s: %v", sp.CkptPath, err)
		}
		if (m.ResParams != nil) != (a.model == nn3.ModelNN3Res) {
			return st, fmt.Errorf("%s: checkpoint has a residual block = %v, but --model is %s", sp.CkptPath, m.ResParams != nil, a.model)
		}
		if err := o.EnrollModel(&m); err != nil {
			return st, err
		}
		a.owners[sp.ID] = o
		st.Owners = append(st.Owners, o.EnrollTrace())
		// as experiment/runner.go: the owner keeps only its secret key (for its
		// decryption share); its public/evaluation keys now live at the CSP.
		o.ClearKeys()
		if a.cspMemory == "lean" {
			debug.FreeOSMemory()
		} else {
			runtime.GC()
		}
		common.Probe(sp.ID + "/keys_cleared")
	}
	cl, err := client.NewClient("client", a.params, addr)
	if err != nil {
		return st, err
	}
	cl.HighPrecEncode, cl.ExactOutScale, cl.ReleaseEvalKeys, cl.Res = hp, exact, cfg.ReleaseEvalKeys, a.model == nn3.ModelNN3Res
	if err := cl.GenerateKeys(); err != nil {
		return st, err
	}
	a.cl = cl
	st.Client.KeyGenMs = measure.Ms(cl.GetTiming().KeyGenStats.Mean)
	st.Client.KeyMode = cfg.KeyMode
	if cfg.KeyMode == "setup" {
		cs, err := cl.RegisterKeys()
		if err != nil {
			return st, err
		}
		cs.KeyGenMs = st.Client.KeyGenMs
		st.Client = cs
	}
	common.Probe("setup_done")
	return st, nil
}

func (a *app) Query(x []float64) ([]float64, measure.ClientTrace, measure.CSPTrace, error) {
	te := time.Now()
	enc, err := client.EncodeInput(x)
	if err != nil {
		return nil, measure.ClientTrace{}, measure.CSPTrace{}, err
	}
	encMs := measure.Ms(time.Since(te))
	common.Probe("query_start")
	scores, err := a.cl.RequestInference(enc)
	common.Probe("query_done")
	if err != nil {
		return nil, measure.ClientTrace{}, measure.CSPTrace{}, err
	}
	ct, cs := a.cl.LastTrace(), a.csp.LastTrace()
	ct.EncodeEncryptMs += encMs // slot layout (EncodeInput) happens before RequestInference for NN3
	ct.TotalMs += encMs
	for i := range cs.Owners {
		cs.Owners[i].Owner_ = a.owners[cs.Owners[i].Owner].LastShare()
	}
	return scores, ct, cs, nil
}

func (a *app) Close() {
	if a.csp != nil {
		a.csp.Close()
	}
	for _, c := range a.cleanups {
		c()
	}
	if a.store != "" {
		os.RemoveAll(a.store)
	}
	time.Sleep(200 * time.Millisecond)
}

func main() {
	common.InitMemProbe() // diagnostics only: CSE_MEMPROBE / CSE_HEAPPROF
	a := &app{}
	if err := a.SetProfile("runner"); err != nil {
		panic(err)
	}
	measure.Run(a)
}
