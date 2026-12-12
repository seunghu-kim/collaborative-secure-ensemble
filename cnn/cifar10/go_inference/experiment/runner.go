// experiment/runner.go
package cifar10_ensemble

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"time"

	"cnn/cifar10/go_inference/client"
	"cnn/cifar10/go_inference/common"
	"cnn/cifar10/go_inference/dataowner"
	"cnn/cifar10/go_inference/server"

	"github.com/ldsec/lattigo/v2/ckks"
	"github.com/ldsec/lattigo/v2/ring"
	"github.com/ldsec/lattigo/v2/rlwe"
	"github.com/seunghu-kim/snu-mghe/mkckks"
)

type ExperimentConfig struct {
	NumDataOwners  int
	NumTestSamples int
	Distribution   string
}

type ExperimentResults struct {
	Config   ExperimentConfig
	Timing   common.TimingInfo
	Accuracy float64
}

func getModelPath(config ExperimentConfig, ownerIndex int) string {
	baseDir := fmt.Sprintf("../data/n%d", config.NumDataOwners)
	if config.NumDataOwners == 1 {
		return filepath.Join(baseDir, "model_params.json")
	}
	return filepath.Join(baseDir, config.Distribution, fmt.Sprintf("model_params%d.json", ownerIndex+1))
}

func setupParameters() mkckks.Parameters {
	params, _ := ckks.NewParametersFromLiteral(ckks.ParametersLiteral{
		LogN:     16,
		LogSlots: 15,
		Q: []uint64{0x80000000080001, 0x2000000a0001, 0x2000000e0001, 0x1fffffc20001,
			0x200000440001, 0x200000500001, 0x200000620001, 0x1fffff980001,
			0x2000006a0001, 0x1fffff7e0001, 0x200000860001, 0x200000a60001},
		P:     []uint64{0x80000000440001, 0x7fffffffba0001, 0x80000000500001, 0x7fffffffaa0001},
		Scale: 1 << 45,
		Sigma: rlwe.DefaultSigma,
	})

	mkParams := mkckks.NewParameters(params)

	rotations := []int{16384, 256, 512, 768, 1024, 1280, 1536, 1792, 2048, 4096, 6144, 8192, 10240, 12288, 14336,
		64, 128, 32640, 32704, 3072, 1, 2, 4, 8, 16, 32, 32767}

	for _, rot := range rotations {
		mkParams.AddCRS(rot)
	}

	return mkParams
}

func saveResults(config ExperimentConfig, results ExperimentResults) error {
	resultsDir := "results"
	if err := os.MkdirAll(resultsDir, 0755); err != nil {
		return fmt.Errorf("failed to create results directory: %v", err)
	}

	filename := fmt.Sprintf("n%d", config.NumDataOwners)
	if config.Distribution != "" {
		filename = fmt.Sprintf("%s_%s", filename, config.Distribution)
	}
	filepath := filepath.Join(resultsDir, filename+".txt")

	file, err := os.Create(filepath)
	if err != nil {
		return fmt.Errorf("failed to create result file: %v", err)
	}
	defer file.Close()

	fmt.Fprintf(file, "=== Experiment Configuration ===\n")
	fmt.Fprintf(file, "Number of Data Owners: %d\n", config.NumDataOwners)
	fmt.Fprintf(file, "Number of Test Samples: %d\n", config.NumTestSamples)
	fmt.Fprintf(file, "Distribution: %s\n\n", config.Distribution)

	fmt.Fprintf(file, "=== Accuracy Results ===\n")
	fmt.Fprintf(file, "Accuracy: %.2f%%\n\n", results.Accuracy)

	fmt.Fprintf(file, "=== Client Times ===\n")
	fmt.Fprintf(file, "Key Generation: %.2f ± %.2f ms\n",
		float64(results.Timing.ClientKeyGenStats.Mean)/float64(time.Millisecond),
		float64(results.Timing.ClientKeyGenStats.StdDev)/float64(time.Millisecond))
	fmt.Fprintf(file, "Data Encryption: %.2f ± %.2f ms\n",
		float64(results.Timing.DataEncryptionStats.Mean)/float64(time.Millisecond),
		float64(results.Timing.DataEncryptionStats.StdDev)/float64(time.Millisecond))
	fmt.Fprintf(file, "Final Decryption: %.2f ± %.2f ms\n",
		float64(results.Timing.FinalDecryptionStats.Mean)/float64(time.Millisecond),
		float64(results.Timing.FinalDecryptionStats.StdDev)/float64(time.Millisecond))
	fmt.Fprintf(file, "Total Decryption: %.2f ± %.2f ms\n\n",
		float64(results.Timing.TotalDecryptionStats.Mean)/float64(time.Millisecond),
		float64(results.Timing.TotalDecryptionStats.StdDev)/float64(time.Millisecond))

	fmt.Fprintf(file, "=== Data Owner Times ===\n")
	fmt.Fprintf(file, "Key Generation: %.6f ± %.6f ms\n",
		float64(results.Timing.DataOwnerKeyGenStats.Mean)/float64(time.Millisecond),
		float64(results.Timing.DataOwnerKeyGenStats.StdDev)/float64(time.Millisecond))
	fmt.Fprintf(file, "Model Encryption: %.6f ± %.6f ms\n",
		float64(results.Timing.ModelEncryptionStats.Mean)/float64(time.Millisecond),
		float64(results.Timing.ModelEncryptionStats.StdDev)/float64(time.Millisecond))
	fmt.Fprintf(file, "Partial Decryption: %.6f ms\n\n",
		float64(results.Timing.PartialDecryptionTime)/float64(time.Millisecond))

	fmt.Fprintf(file, "=== CSP Times ===\n")
	fmt.Fprintf(file, "Inference Time: %.2f ± %.2f ms\n",
		float64(results.Timing.InferenceStats.Mean)/float64(time.Millisecond),
		float64(results.Timing.InferenceStats.StdDev)/float64(time.Millisecond))
	fmt.Fprintf(file, "Ensemble Time: %.2f ± %.2f ms\n",
		float64(results.Timing.EnsembleStats.Mean)/float64(time.Millisecond),
		float64(results.Timing.EnsembleStats.StdDev)/float64(time.Millisecond))
	fmt.Fprintf(file, "Total Compute Time: %.2f ± %.2f ms\n",
		float64(results.Timing.TotalComputeStats.Mean)/float64(time.Millisecond),
		float64(results.Timing.TotalComputeStats.StdDev)/float64(time.Millisecond))
	fmt.Fprintf(file, "Client Transfer Latency: %.2f ± %.2f ms\n",
		float64(results.Timing.ClientTransferStats.Mean)/float64(time.Millisecond),
		float64(results.Timing.ClientTransferStats.StdDev)/float64(time.Millisecond))
	fmt.Fprintf(file, "Data Owner Transfer Latency: %.2f ms\n",
		float64(results.Timing.DataOwnerTransferTime)/float64(time.Millisecond),
	)
	return nil
}

func RunExperiment(config ExperimentConfig) (ExperimentResults, error) {
	fmt.Printf("\n=== Starting Cifar10 Ensemble Experiment ===\n")
	fmt.Printf("Configuration: %d data owners, %d test samples, distribution: %s\n",
		config.NumDataOwners, config.NumTestSamples, config.Distribution)

	mkParams := setupParameters()
	var timing common.TimingInfo

	fmt.Println("\n[Step 1] Starting CSP server...")
	cspServer := server.NewCSPServer(mkParams)
	cspAddress, err := common.GetAvailableAddress()
	if err != nil {
		return ExperimentResults{}, fmt.Errorf("failed to get address for CSP: %v", err)
	}
	if err := cspServer.Start(cspAddress); err != nil {
		return ExperimentResults{}, fmt.Errorf("failed to start CSP server: %v", err)
	}

	cleanupFuncs := make([]func(), 0)
	cleanupFuncs = append(cleanupFuncs, func() {
		if err := cspServer.Close(); err != nil {
			fmt.Printf("Error closing CSP server: %v\n", err)
		}
	})

	defer func() {
		for _, cleanup := range cleanupFuncs {
			cleanup()
		}
		time.Sleep(500 * time.Millisecond)
	}()

	fmt.Println("✓ CSP server started successfully")

	fmt.Println("\n[Step 2] Setting up and enrolling Data Owners sequentially...")
	dataOwners := make([]*dataowner.DataOwner, config.NumDataOwners)

	for i := 0; i < config.NumDataOwners; i++ {
		fmt.Printf("\nProcessing Data Owner %d/%d\n", i+1, config.NumDataOwners)
		ownerID := fmt.Sprintf("owner%d", i)

		address, err := common.GetAvailableAddress()
		if err != nil {
			return ExperimentResults{}, fmt.Errorf("failed to get address for owner %d: %v", i, err)
		}

		owner, err := dataowner.NewDataOwner(ownerID, mkParams, cspAddress)
		if err != nil {
			return ExperimentResults{}, fmt.Errorf("failed to create data owner %d: %v", i, err)
		}

		if err := owner.GenerateKeys(); err != nil {
			return ExperimentResults{}, fmt.Errorf("failed to generate keys for owner %d: %v", i, err)
		}

		cleanup, err := owner.StartServer(address)
		if err != nil {
			return ExperimentResults{}, fmt.Errorf("failed to start owner server %d: %v", i, err)
		}
		cleanupFuncs = append(cleanupFuncs, cleanup)

		if err := cspServer.ConnectToDataOwner(ownerID, address); err != nil {
			return ExperimentResults{}, fmt.Errorf("failed to connect CSP to owner %d: %v", i, err)
		}

		modelPath := getModelPath(config, i)
		modelParams, err := loadModelParams(modelPath)
		if err != nil {
			return ExperimentResults{}, fmt.Errorf("failed to load model %d: %v", i, err)
		}

		if err := owner.EnrollModel(modelParams); err != nil {
			return ExperimentResults{}, fmt.Errorf("failed to enroll model %d: %v", i, err)
		}

		owner.ClearKeys()
		runtime.GC()

		dataOwners[i] = owner

		// Add delay between owners to ensure memory cleanup
		time.Sleep(5 * time.Second)

		fmt.Printf("✓ Data Owner %d setup and enrolled successfully\n", i+1)
	}

	fmt.Println("\n[Step 3] Setting up Client...")
	testClient, err := client.NewClient("client", mkParams, cspAddress)
	if err != nil {
		return ExperimentResults{}, fmt.Errorf("failed to create client: %v", err)
	}

	if err := testClient.GenerateKeys(); err != nil {
		return ExperimentResults{}, fmt.Errorf("failed to generate client keys: %v", err)
	}
	fmt.Println("✓ Client setup completed successfully")

	fmt.Println("\n[Step 4] Performing inference...")
	correctCount := 0

	for _, owner := range dataOwners {
		ownerTiming := owner.GetTiming()
		timing.DataOwnerKeyGenStats = ownerTiming.KeyGenStats
		timing.ModelEncryptionStats = ownerTiming.ModelEncryptionStats
		timing.PartialDecryptionTime = ownerTiming.PartialDecryptionTime
	}

	for i := 0; i < config.NumTestSamples; i++ {
		if i%10 == 0 {
			fmt.Printf("Processing test sample %d/%d\n", i+1, config.NumTestSamples)
		}

		input, label, err := testClient.LoadTestData(i)
		if err != nil {
			return ExperimentResults{}, fmt.Errorf("failed to load test data %d: %v", i, err)
		}

		scores, err := testClient.RequestInference(input)
		if err != nil {
			return ExperimentResults{}, fmt.Errorf("inference failed for sample %d: %v", i, err)
		}

		predictedClass := getPredictedClass(scores)
		if predictedClass == label {
			correctCount++
		}
	}

	fmt.Println("\n[Step 5] Collecting timing information...")
	cspTiming := cspServer.GetTiming()
	timing.InferenceStats = cspTiming.InferenceStats
	timing.EnsembleStats = cspTiming.EnsembleStats
	timing.TotalComputeStats = cspTiming.TotalComputeStats
	timing.ClientTransferStats = cspTiming.ClientTransferStats
	timing.DataOwnerTransferTime = cspTiming.DataOwnerTransferTime

	clientTiming := testClient.GetTiming()
	timing.ClientKeyGenStats = clientTiming.KeyGenStats
	timing.DataEncryptionStats = clientTiming.DataEncryptionStats
	timing.FinalDecryptionStats = clientTiming.DecryptionStats
	timing.TotalDecryptionStats = clientTiming.TotalDecryptionStats

	results := ExperimentResults{
		Config:   config,
		Timing:   timing,
		Accuracy: float64(correctCount) / float64(config.NumTestSamples) * 100,
	}

	if err := saveResults(config, results); err != nil {
		return results, fmt.Errorf("failed to save results: %v", err)
	}

	return results, nil
}

func getPredictedClass(scores []float64) int {
	maxScore := scores[0]
	predictedClass := 0
	for i := 1; i < len(scores); i++ {
		if scores[i] > maxScore {
			maxScore = scores[i]
			predictedClass = i
		}
	}
	return predictedClass
}

func loadModelParams(modelPath string) (*common.ModelParams, error) {
	modelFile, err := os.ReadFile(modelPath)
	if err != nil {
		return nil, fmt.Errorf("Failed to read model file: %v", err)
	}

	var modelParams common.ModelParams
	if err := json.Unmarshal(modelFile, &modelParams); err != nil {
		return nil, fmt.Errorf("Failed to unmarshal model params: %v", err)
	}

	return &modelParams, nil
}

// ---------------------------------------------------------------------------
// Exported for cmd/revrun (revision experiments).

// RunnerRotations is the rotation set of setupParameters / the client and owners.
func RunnerRotations() []int {
	return []int{16384, 256, 512, 768, 1024, 1280, 1536, 1792, 2048, 4096, 6144, 8192, 10240, 12288, 14336,
		64, 128, 32640, 32704, 3072, 1, 2, 4, 8, 16, 32, 32767}
}

// SetupParameters returns the parameters of the published experiments (profile "runner").
func SetupParameters() mkckks.Parameters { return setupParameters() }

// ProfileParameters returns the CKKS parameters of a named profile:
//
//	runner : setupParameters() (the parameters of the published experiments)
//	N16-D80: candidate for the flooding pilot (revision). Same N = 2^16, LogSlots 15 and rotations as runner;
//	         Delta = 2^80 from PAIRS of 40-bit primes (mkckks Rescale divides by consecutive primes while
//	         scale/q >= Delta/2, so every multiplication consumes two primes). Q = one 61-bit base prime + 22
//	         40-bit primes (10 rescales of NN3 + one spare pair at the output, as runner keeps q1), P = 12 61-bit
//	         primes (alpha = 6, beta = 4 in mkrlwe with gamma = 2). log2(QP) ~ 1673 (HE-standard ternary bound for
//	         N = 2^16 at 128-bit classical: 1770; lattice-estimator for the P(0) = 1/2 ternary secret:
//	         revision/scripts/security_estimate.sage.py).
//	N16-R24A: NN3Res profile (see below; same estimator script).
func ProfileParameters(name string) (mkckks.Parameters, error) {
	switch name {
	case "runner":
		return setupParameters(), nil
	case "N16-D80":
		n2 := 1 << 17
		p61 := ring.GenerateNTTPrimesP(61, n2, 13)
		lit := ckks.ParametersLiteral{LogN: 16, LogSlots: 15,
			Q: append([]uint64{p61[12]}, ring.GenerateNTTPrimesQ(40, n2, 22)...), P: p61[:12],
			Scale: math.Exp2(80), Sigma: rlwe.DefaultSigma}
		p, err := ckks.NewParametersFromLiteral(lit)
		if err != nil {
			return mkckks.Parameters{}, err
		}
		mk := mkckks.NewParameters(p)
		for _, rot := range RunnerRotations() {
			mk.AddCRS(rot)
		}
		return mk, nil
	case "N16-R24A":
		// N16-R24A (NN3Res): N16-D80 with 28 instead of 22 40-bit primes (13 rescale pairs of NN3Res + one spare pair at
		// the output) and P = 8 instead of 12 61-bit primes (gamma 2 -> alpha 4, beta 8), so that log2(QP) ~ 1669 stays
		// below the HE-standard 128-bit bound for N = 2^16 (1770). Same base prime, LogSlots, Delta and rotations.
		n2 := 1 << 17
		p61 := ring.GenerateNTTPrimesP(61, n2, 13)
		lit := ckks.ParametersLiteral{LogN: 16, LogSlots: 15,
			Q: append([]uint64{p61[12]}, ring.GenerateNTTPrimesQ(40, n2, 28)...), P: p61[:8],
			Scale: math.Exp2(80), Sigma: rlwe.DefaultSigma}
		p, err := ckks.NewParametersFromLiteral(lit)
		if err != nil {
			return mkckks.Parameters{}, err
		}
		mk := mkckks.NewParameters(p)
		for _, rot := range RunnerRotations() {
			mk.AddCRS(rot)
		}
		return mk, nil
	}
	return mkckks.Parameters{}, fmt.Errorf("unknown CIFAR-10 profile %q (runner, N16-D80, N16-R24A)", name)
}

// Models of the CIFAR-10 runner.
const (
	ModelNN3    = "nn3"
	ModelNN3Res = "nn3res"
)

// CheckModelProfile rejects model/profile combinations whose circuit does not fit the profile's levels:
// NN3 uses 10 rescale pairs (runner, N16-D80), NN3Res 13 (N16-R24A only).
func CheckModelProfile(model, profile string) error {
	ok := map[string][]string{ModelNN3: {"runner", "N16-D80"}, ModelNN3Res: {"N16-R24A"}}
	allowed, known := ok[model]
	if !known {
		return fmt.Errorf("unknown model %q (nn3 | nn3res)", model)
	}
	for _, p := range allowed {
		if p == profile {
			return nil
		}
	}
	return fmt.Errorf("model %s needs profile %v, not %q", model, allowed, profile)
}
