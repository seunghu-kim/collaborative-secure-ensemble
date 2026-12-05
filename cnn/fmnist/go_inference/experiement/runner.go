package experiment

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"time"

	"cnn/fmnist/go_inference/client"
	"cnn/fmnist/go_inference/common"
	"cnn/fmnist/go_inference/dataowner"
	"cnn/fmnist/go_inference/server"

	"github.com/seunghu-kim/snu-mghe/mkckks"
	"github.com/ldsec/lattigo/v2/ckks"
	"github.com/ldsec/lattigo/v2/ring"
	"github.com/ldsec/lattigo/v2/rlwe"
)

type ExperimentConfig struct {
	NumDataOwners  int
	NumTestSamples int
	Distribution   string
}

type ConvParams struct {
	Kernels [][]float64 `json:"kernels"`
	Bias    []float64   `json:"bias"`
}

type ModelParams struct {
	ConvParams ConvParams  `json:"conv_params"`
	FC1Weights [][]float64 `json:"fc1.weight"`
	FC1Bias    []float64   `json:"fc1.bias"`
	FC2Weights [][]float64 `json:"fc2.weight"`
	FC2Bias    []float64   `json:"fc2.bias"`
}

type ExperimentResults struct {
	Config   ExperimentConfig
	Timing   common.TimingInfo
	Accuracy float64
}

func setupParameters() mkckks.Parameters {
	params, _ := ckks.NewParametersFromLiteral(ckks.ParametersLiteral{
		LogN:     14,
		LogSlots: 13,
		Q: []uint64{0x200000008001, 0x400018001, // 45 + 9 x 34
			0x3fffd0001, 0x400060001,
			0x400068001, 0x3fff90001,
			0x400080001, 0x4000a8001,
			0x400108001},
		P:     []uint64{0x7fffffd8001, 0x7fffffc8001}, // 43, 43
		Scale: 1 << 34,
		Sigma: rlwe.DefaultSigma,
	})

	mkParams := mkckks.NewParameters(params)
	rotations := []int{1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32,
		34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62, 64,
		128, 256, 512, 1024, 2048, 4096}

	for _, rot := range rotations {
		mkParams.AddCRS(rot)
	}

	return mkParams
}

func getModelPath(config ExperimentConfig, ownerIndex int) string {
	baseDir := fmt.Sprintf("../data/n%d", config.NumDataOwners)
	if config.NumDataOwners == 1 {
		return filepath.Join(baseDir, "model_params.json")
	}
	return filepath.Join(baseDir, config.Distribution, fmt.Sprintf("model_params%d.json", ownerIndex+1))
}

func loadModelParams(config ExperimentConfig, ownerIndex int) (*ConvParams, [][]float64, []float64, [][]float64, []float64, error) {
	modelPath := getModelPath(config, ownerIndex)
	modelFile, err := os.ReadFile(modelPath)
	if err != nil {
		return nil, nil, nil, nil, nil, fmt.Errorf("failed to read model file at %s: %v", modelPath, err)
	}

	var modelParams ModelParams
	err = json.Unmarshal(modelFile, &modelParams)
	if err != nil {
		return nil, nil, nil, nil, nil, fmt.Errorf("failed to unmarshal model params from %s: %v", modelPath, err)
	}

	return &modelParams.ConvParams,
		modelParams.FC1Weights,
		modelParams.FC1Bias,
		modelParams.FC2Weights,
		modelParams.FC2Bias,
		nil
}

func RunExperiment(config ExperimentConfig) (ExperimentResults, error) {
	fmt.Printf("\n=== Starting FMNIST Ensemble Experiment ===\n")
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
	fmt.Println("\n[Step 2] Setting up Data Owners...")
	dataOwners := make([]*dataowner.DataOwner, config.NumDataOwners)

	for i := 0; i < config.NumDataOwners; i++ {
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

		dataOwners[i] = owner
	}
	fmt.Printf("✓ All %d Data Owners created and started successfully\n", config.NumDataOwners)

	fmt.Println("\n[Step 3] Loading and enrolling models...")
	for i := 0; i < config.NumDataOwners; i++ {
		convParams, fc1w, fc1b, fc2w, fc2b, err := loadModelParams(config, i)
		if err != nil {
			return ExperimentResults{}, fmt.Errorf("failed to load model params for owner %d: %v", i, err)
		}

		if err := dataOwners[i].EnrollModel(convParams.Kernels, convParams.Bias, fc1w, fc1b, fc2w, fc2b); err != nil {
			return ExperimentResults{}, fmt.Errorf("failed to enroll model for owner %d: %v", i, err)
		}
	}

	fmt.Println("✓ All models loaded and enrolled successfully")

	fmt.Println("\n[Step 4] Setting up Client...")
	testClient, err := client.NewClient("client", mkParams, cspAddress)
	if err != nil {
		return ExperimentResults{}, fmt.Errorf("failed to create client: %v", err)
	}

	if err := testClient.GenerateKeys(); err != nil {
		return ExperimentResults{}, fmt.Errorf("failed to generate client keys: %v", err)
	}
	fmt.Println("✓ Client setup completed successfully")

	fmt.Println("\n[Step 5] Performing inference...")
	correctCount := 0

	for _, owner := range dataOwners {
		ownerTiming := owner.GetTiming()
		timing.DataOwnerKeyGenStats = ownerTiming.KeyGenStats
		timing.ModelEncryptionStats = ownerTiming.ModelEncryptionStats
		timing.PartialDecryptionStats = ownerTiming.PartialDecryptionStats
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
		// fmt.Printf("Predicted: %d, Actual: %d\n", predictedClass, label)
	}

	fmt.Println("\n[Step 6] Collecting timing information...")
	cspTiming := cspServer.GetTiming()
	timing.InferenceStats = cspTiming.InferenceStats
	timing.EnsembleStats = cspTiming.EnsembleStats
	timing.TotalComputeStats = cspTiming.TotalComputeStats
	timing.ClientTransferStats = cspTiming.ClientTransferStats
	timing.DataOwnerTransferTime = cspTiming.DataOwnerTransferTime

	clientTiming := testClient.GetTiming()
	timing.DataEncryptionStats = clientTiming.DataEncryptionStats
	timing.FinalDecryptionStats = clientTiming.DecryptionStats
	timing.TotalDecryptionStats = clientTiming.TotalDecryptionStats
	timing.ClientKeyGenStats = clientTiming.KeyGenStats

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

	writeTimingInfo(file, results.Timing)

	return nil
}

func writeTimingInfo(file *os.File, timing common.TimingInfo) {
	fmt.Fprintf(file, "=== Client Times ===\n")
	fmt.Fprintf(file, "Key Generation: %.6f ± %.6f ms\n",
		float64(timing.ClientKeyGenStats.Mean)/float64(time.Millisecond),
		float64(timing.ClientKeyGenStats.StdDev)/float64(time.Millisecond))
	fmt.Fprintf(file, "Data Encryption: %.6f ± %.6f ms\n",
		float64(timing.DataEncryptionStats.Mean)/float64(time.Millisecond),
		float64(timing.DataEncryptionStats.StdDev)/float64(time.Millisecond))
	fmt.Fprintf(file, "Final Decryption: %.6f ± %.6f ms\n",
		float64(timing.FinalDecryptionStats.Mean)/float64(time.Millisecond),
		float64(timing.FinalDecryptionStats.StdDev)/float64(time.Millisecond))
	fmt.Fprintf(file, "Total Decryption: %.6f ± %.6f ms\n\n",
		float64(timing.TotalDecryptionStats.Mean)/float64(time.Millisecond),
		float64(timing.TotalDecryptionStats.StdDev)/float64(time.Millisecond))

	fmt.Fprintf(file, "=== Data Owner Times ===\n")
	fmt.Fprintf(file, "Key Generation: %.6f ± %.6f ms\n",
		float64(timing.DataOwnerKeyGenStats.Mean)/float64(time.Millisecond),
		float64(timing.DataOwnerKeyGenStats.StdDev)/float64(time.Millisecond))
	fmt.Fprintf(file, "Model Encryption: %.6f ± %.6f ms\n",
		float64(timing.ModelEncryptionStats.Mean)/float64(time.Millisecond),
		float64(timing.ModelEncryptionStats.StdDev)/float64(time.Millisecond))
	fmt.Fprintf(file, "Partial Decryption: %.6f ± %.6f ms\n\n",
		float64(timing.PartialDecryptionStats.Mean)/float64(time.Millisecond),
		float64(timing.PartialDecryptionStats.StdDev)/float64(time.Millisecond))

	fmt.Fprintf(file, "=== CSP Times ===\n")
	fmt.Fprintf(file, "Inference Time: %.6f ± %.6f ms\n",
		float64(timing.InferenceStats.Mean)/float64(time.Millisecond),
		float64(timing.InferenceStats.StdDev)/float64(time.Millisecond))
	fmt.Fprintf(file, "Ensemble Time: %.6f ± %.6f ms\n",
		float64(timing.EnsembleStats.Mean)/float64(time.Millisecond),
		float64(timing.EnsembleStats.StdDev)/float64(time.Millisecond))
	fmt.Fprintf(file, "Total Compute Time: %.6f ± %.6f ms\n",
		float64(timing.TotalComputeStats.Mean)/float64(time.Millisecond),
		float64(timing.TotalComputeStats.StdDev)/float64(time.Millisecond))
	fmt.Fprintf(file, "Client Transfer Latency: %.6f ± %.6f ms\n",
		float64(timing.ClientTransferStats.Mean)/float64(time.Millisecond),
		float64(timing.ClientTransferStats.StdDev)/float64(time.Millisecond))
	fmt.Fprintf(file, "Data Owner Transfer Time: %.6f ms\n",
		float64(timing.DataOwnerTransferTime)/float64(time.Millisecond))
}

// ---------------------------------------------------------------------------
// Exported for cmd/revrun (revision experiments).

// RunnerRotations is the rotation set of setupParameters / the client and owners.
func RunnerRotations() []int {
	return []int{1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32,
		34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62, 64,
		128, 256, 512, 1024, 2048, 4096}
}

// SetupParameters returns the parameters of the published experiments (profile "runner").
func SetupParameters() mkckks.Parameters { return setupParameters() }

// ProfileParameters returns the CKKS parameters of a named profile:
//
//	runner : setupParameters() (the parameters of the published experiments: N = 2^14, Delta = 2^34)
//	N15-D76: candidate for the flooding pilot (revision). N = 2^15 (the HE-standard 128-bit bound of N = 2^14,
//	         438 bits, cannot hold the chain), LogSlots 13 as runner (same packing and rotations);
//	         Delta = 2^76 from PAIRS of 38-bit primes (mkckks Rescale divides by consecutive primes while
//	         scale/q >= Delta/2); Q = one 61-bit base + 16 38-bit primes (7 rescales of NN2 + one spare pair at the
//	         output, as runner keeps q1), P = 4 50-bit primes. log2(QP) ~ 869 (HE-standard ternary bound for
//	         N = 2^15 at 128-bit classical: 881; not re-estimated for the P(0) = 1/2 secret).
//
// N15-D76-P45 selects four 45-bit special primes with the same Q and scale as N15-D76.
// N15-D78-P45 is N15-D76-P45 with the initial scale 2^78 instead of 2^76; Q (all primes, same order), P (the four
// 45-bit primes, same order), the secret and error distributions are unchanged. With 38-bit prime pairs
// (~2^76) per rescale the scale drifts upward by ~2 bits per rescale; expected output L2, log2 scale ~104.
func ProfileParameters(name string) (mkckks.Parameters, error) {
	switch name {
	case "runner":
		return setupParameters(), nil
	case "N15-D76", "N15-D76-P45", "N15-D78-P45":
		pBits := 50
		if name != "N15-D76" {
			pBits = 45
		}
		logScale := 76.0
		if name == "N15-D78-P45" {
			logScale = 78
		}
		n2 := 1 << 16
		lit := ckks.ParametersLiteral{LogN: 15, LogSlots: 13,
			Q: append(ring.GenerateNTTPrimesP(61, n2, 1), ring.GenerateNTTPrimesQ(38, n2, 16)...),
			P: ring.GenerateNTTPrimesP(pBits, n2, 4), Scale: math.Exp2(logScale), Sigma: rlwe.DefaultSigma}
		p, err := ckks.NewParametersFromLiteral(lit)
		if err != nil {
			return mkckks.Parameters{}, err
		}
		mk := mkckks.NewParameters(p)
		for _, rot := range RunnerRotations() {
			mk.AddCRS(rot)
		}
		return mk, nil
	case "N15-D81-P45":
		// Q from the lowest level: the 61-bit q0 of N15-D76, one ~40-bit prime, then seven (~40-bit, ~41-bit) pairs;
		// P = the four 45-bit primes of N15-D76-P45; Delta = 2^81. Every rescale consumes one pair (product ~2^81).
		n2 := 1 << 16
		q40 := ring.GenerateNTTPrimesQ(40, n2, 8)
		q41 := ring.GenerateNTTPrimesQ(41, n2, 7)
		Q := append(ring.GenerateNTTPrimesP(61, n2, 1), q40[0])
		for i := 0; i < 7; i++ {
			Q = append(Q, q40[i+1], q41[i])
		}
		lit := ckks.ParametersLiteral{LogN: 15, LogSlots: 13, Q: Q,
			P: ring.GenerateNTTPrimesP(45, n2, 4), Scale: math.Exp2(81), Sigma: rlwe.DefaultSigma}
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
	return mkckks.Parameters{}, fmt.Errorf("unknown FMNIST profile %q (runner, N15-D76, N15-D76-P45, N15-D78-P45, N15-D81-P45)", name)
}
