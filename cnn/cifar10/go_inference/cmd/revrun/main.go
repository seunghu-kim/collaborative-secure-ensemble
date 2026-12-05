// Command revrun runs the real encrypted-share CIFAR-10 (NN3) protocol on fixed
// official test indices with resumable, per-sample logging (see pkg/revexp).
//
//	go run ./cmd/revrun --queries Q.csv --ckpt-dir DIR --n 10 --k 200 --out OUT [--owners 0,..,6]
package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"time"

	"cnn/cifar10/go_inference/client"
	"cnn/cifar10/go_inference/common"
	"cnn/cifar10/go_inference/dataowner"
	nn3 "cnn/cifar10/go_inference/experiment"
	"cnn/cifar10/go_inference/server"
	"secure-ensemble/pkg/revexp"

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

// SupportsReleaseEvalKeys implements revexp.MemoryOptions. Owners always clear their keys after enrollment
// (published runner); the option additionally makes the client drop its evaluation keys after RegisterKeys and
// the CSP skip its unused global in-memory copies of the owners' keys (it loads them per owner from disk).
func (a *app) SupportsReleaseEvalKeys() bool { return true }

// NumericsDescription implements revexp.NumericsOptions.
func (a *app) NumericsDescription(encoding, scaleMode string) (string, error) {
	d := "float64 encoder (Lattigo v2.3 Encoder)"
	if encoding == "big256" {
		d = "256-bit encoder (Lattigo v2.3 EncoderBigComplex, coefficients reduced mod q_j) for the client input, " +
			"owner weights and biases and CSP masks"
	}
	if scaleMode == "exact" {
		es := common.ComputeExactScales(a.params)
		d += fmt.Sprintf("; exact scales from the public profile and NN3 circuit (common.ComputeExactScales): first-term "+
			"accumulators in conv2/fc1; owners encode the conv1/conv2/fc1/fc2 biases at T_k (metadata %.17g, %.17g, %.17g, "+
			"%.17g); client checks the received level %d / metadata and decodes in 256-bit at T_out",
			es.Meta[0], es.Meta[1], es.Meta[2], es.Meta[3], es.OutLevel)
	} else {
		d += "; biases at Delta; Enc(0) accumulators; client decodes at the float64 metadata scale"
	}
	return d, nil
}

func (a *app) Params() revexp.ParamsInfo {
	return revexp.DescribeParams(a.profile, a.params, nn3.RunnerRotations())
}

func (a *app) Setup(specs []revexp.OwnerSpec, cfg revexp.AppConfig) (revexp.SetupTrace, error) {
	var st revexp.SetupTrace
	a.store = filepath.Join(cfg.OutDir, fmt.Sprintf("csp_disk_%d", os.Getpid()))
	server.StorageDir = a.store
	a.csp = server.NewCSPServer(a.params)
	a.csp.OwnerTimeout = cfg.OwnerTimeout
	a.csp.SetLayerProfile(cfg.LayerProfile)
	hp, exact := cfg.Encoding == "big256", cfg.ScaleMode == "exact"
	a.csp.HighPrecEncode, a.csp.AccFirst = hp, exact
	a.csp.SkipGlobalKeyCopies = cfg.ReleaseEvalKeys // memory option: no unused global copies of the owners' keys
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
		o.HighPrecEncode, o.ExactBiasScales = hp, exact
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
		if err := o.EnrollModel(&m); err != nil {
			return st, err
		}
		a.owners[sp.ID] = o
		st.Owners = append(st.Owners, o.EnrollTrace())
		// as experiment/runner.go: the owner keeps only its secret key (for its
		// decryption share); its public/evaluation keys now live at the CSP.
		o.ClearKeys()
		runtime.GC()
	}
	cl, err := client.NewClient("client", a.params, addr)
	if err != nil {
		return st, err
	}
	cl.HighPrecEncode, cl.ExactOutScale, cl.ReleaseEvalKeys = hp, exact, cfg.ReleaseEvalKeys
	if err := cl.GenerateKeys(); err != nil {
		return st, err
	}
	a.cl = cl
	st.Client.KeyGenMs = revexp.Ms(cl.GetTiming().KeyGenStats.Mean)
	st.Client.KeyMode = cfg.KeyMode
	if cfg.KeyMode == "setup" {
		cs, err := cl.RegisterKeys()
		if err != nil {
			return st, err
		}
		cs.KeyGenMs = st.Client.KeyGenMs
		st.Client = cs
	}
	return st, nil
}

func (a *app) Query(x []float64) ([]float64, revexp.ClientTrace, revexp.CSPTrace, error) {
	te := time.Now()
	enc, err := client.EncodeInput(x)
	if err != nil {
		return nil, revexp.ClientTrace{}, revexp.CSPTrace{}, err
	}
	encMs := revexp.Ms(time.Since(te))
	scores, err := a.cl.RequestInference(enc)
	if err != nil {
		return nil, revexp.ClientTrace{}, revexp.CSPTrace{}, err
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
	a := &app{}
	if err := a.SetProfile("runner"); err != nil {
		panic(err)
	}
	revexp.Run(a)
}
