// Command infer runs the real encrypted-share FMNIST (NN2) protocol on fixed
// official test indices with resumable, per-sample logging (see pkg/measure).
//
//	go run ./cmd/infer --queries Q.csv --ckpt-dir DIR --n 10 --k 200 --out OUT [--owners 0,..,6]
package main

import (
	"encoding/json"
	"fmt"
	"os"
	"time"

	"cnn/fmnist/go_inference/client"
	"cnn/fmnist/go_inference/common"
	"cnn/fmnist/go_inference/dataowner"
	fmnist "cnn/fmnist/go_inference/experiement"
	"cnn/fmnist/go_inference/server"
	"secure-ensemble/pkg/measure"

	"github.com/seunghu-kim/snu-mghe/mkckks"
)

type modelParams struct {
	Conv struct {
		Kernels [][]float64 `json:"kernels"`
		Bias    []float64   `json:"bias"`
	} `json:"conv_params"`
	FC1Weights [][]float64 `json:"fc1.weight"`
	FC1Bias    []float64   `json:"fc1.bias"`
	FC2Weights [][]float64 `json:"fc2.weight"`
	FC2Bias    []float64   `json:"fc2.bias"`
}

type app struct {
	profile  string
	params   mkckks.Parameters
	csp      *server.CSPServer
	owners   map[string]*dataowner.DataOwner
	cl       *client.Client
	cleanups []func()
}

func (a *app) Dataset() string   { return "fmnist" }
func (a *app) ModuleDir() string { return "cnn/fmnist/go_inference" }
func (a *app) Dim() int          { return 784 }

func (a *app) SetProfile(name string) error {
	p, err := fmnist.ProfileParameters(name)
	if err != nil {
		return err
	}
	a.profile, a.params = name, p
	return nil
}

// SupportsReleaseEvalKeys implements measure.MemoryOptions.
func (a *app) SupportsReleaseEvalKeys() bool { return true }

// NumericsDescription implements measure.NumericsOptions.
func (a *app) NumericsDescription(encoding, scaleMode string) (string, error) {
	d := "float64 encoder (Lattigo v2.3 Encoder)"
	if encoding == "big256" {
		d = "256-bit encoder (Lattigo v2.3 EncoderBigComplex, coefficients reduced mod q_j) for the client input, " +
			"owner weights and biases and CSP masks"
	}
	if scaleMode == "exact" {
		es := common.ComputeExactScales(a.params)
		d += fmt.Sprintf("; exact scales from the public profile and NN2 circuit (common.ComputeExactScales): first-term "+
			"accumulators in fc1/vecRots; owners encode the conv/fc1/fc2 biases at T_k (metadata %.17g, %.17g, %.17g); "+
			"client checks the received level %d / metadata and decodes in 256-bit at T_out", es.Meta[0], es.Meta[1], es.Meta[2], es.OutLevel)
	} else {
		d += "; biases at Delta; Enc(0) accumulators; client decodes at the float64 metadata scale"
	}
	return d, nil
}

func (a *app) Params() measure.ParamsInfo {
	return measure.DescribeParams(a.profile, a.params, fmnist.RunnerRotations())
}

func (a *app) Setup(specs []measure.OwnerSpec, cfg measure.AppConfig) (measure.SetupTrace, error) {
	var st measure.SetupTrace
	a.csp = server.NewCSPServer(a.params)
	a.csp.OwnerTimeout = cfg.OwnerTimeout
	a.csp.SetLayerProfile(cfg.LayerProfile)
	hp, exact := cfg.Encoding == "big256", cfg.ScaleMode == "exact"
	a.csp.HighPrecEncode, a.csp.AccFirst = hp, exact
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
		o.HighPrecEncode, o.ExactBiasScales, o.ReleaseEvalKeys = hp, exact, cfg.ReleaseEvalKeys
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
		var m modelParams
		if err := json.Unmarshal(b, &m); err != nil {
			return st, fmt.Errorf("%s: %v", sp.CkptPath, err)
		}
		if err := o.EnrollModel(m.Conv.Kernels, m.Conv.Bias, m.FC1Weights, m.FC1Bias, m.FC2Weights, m.FC2Bias); err != nil {
			return st, err
		}
		a.owners[sp.ID] = o
		st.Owners = append(st.Owners, o.EnrollTrace())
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
	return st, nil
}

func (a *app) Query(x []float64) ([]float64, measure.ClientTrace, measure.CSPTrace, error) {
	scores, err := a.cl.RequestInference(x)
	if err != nil {
		return nil, measure.ClientTrace{}, measure.CSPTrace{}, err
	}
	ct, cs := a.cl.LastTrace(), a.csp.LastTrace()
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
	time.Sleep(200 * time.Millisecond)
}

func main() {
	a := &app{}
	if err := a.SetProfile("runner"); err != nil {
		panic(err)
	}
	measure.Run(a)
}
