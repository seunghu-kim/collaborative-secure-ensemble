package server

import (
	"bufio"
	"context"
	"encoding/binary"
	"encoding/gob"
	"fmt"
	"io"
	"math"
	"net"
	"os"
	"path/filepath"
	"runtime"
	"runtime/debug"
	"sort"
	"sync"
	"time"

	"cnn/cifar10/go_inference/common"
	pb "cnn/cifar10/go_inference/proto"
	"secure-ensemble/pkg/encshare"
	"secure-ensemble/pkg/measure"
	ser "secure-ensemble/pkg/serialization"

	"github.com/ldsec/lattigo/v2/ckks"
	"github.com/seunghu-kim/snu-mghe/mkckks"
	"github.com/seunghu-kim/snu-mghe/mkrlwe"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/protobuf/proto"
)

type CSPTiming struct {
	InferenceStats        common.TimingStats
	EnsembleStats         common.TimingStats
	TotalComputeStats     common.TimingStats
	ClientTransferStats   common.TimingStats
	DataOwnerTransferTime time.Duration
}

type CSPServer struct {
	pb.UnimplementedCSPServiceServer
	mu sync.RWMutex

	mkParams  mkckks.Parameters
	evaluator *measure.CountingEvaluator // counts ct-ct / ct-pt multiplications, rotations, ...
	encryptor *mkckks.Encryptor

	timing          CSPTiming
	encryptedModels map[string]*common.EncryptedModel // cache

	pkSet  *mkrlwe.PublicKeySet
	rlkSet *mkrlwe.RelinearizationKeySet
	rtkSet *mkrlwe.RotationKeySet

	dataOwnerClients map[string]pb.DataOwnerServiceClient
	dataOwnerConns   map[string]*grpc.ClientConn

	storageDir string

	// measurement instrumentation (see pkg/measure)
	OwnerTimeout  time.Duration     // timeout of one owner share RPC (legacy: 5 s)
	prof          *measure.Profiler // per-layer profile of the current request (nil: off)
	clientPKBytes []byte            // client pk (registered once in setup key mode), forwarded to owners
	clientPK      *mkrlwe.PublicKey
	clientRLK     *mkrlwe.RelinearizationKey
	clientRTKs    []*mkrlwe.RotationKey
	last          measure.CSPTrace

	// DiagHook (parameter pilots only; nil in every production path) receives the ciphertexts at
	// "input<i>", "<owner>/<stage>", "eval" and "aggregated". The ciphertext is the live object:
	// the hook must not modify it and must CopyNew() it to keep it.
	DiagHook  func(stage string, ct *mkckks.Ciphertext)
	diagOwner string

	// Diagnostics only (false/nil by default): DiagAccFirst starts the conv2/fc1 inner and outer
	// accumulators from their first term instead of a fresh Enc(0); with DiagUseBiasAlt the CSP uses the
	// owner's DiagBiasAlt biases (conv1, conv2, fc1, fc2) instead of the enrolled ones.
	DiagAccFirst bool
	// Measurement runner options (default false = published path). AccFirst: the conv2/fc1 accumulators start
	// from their first term instead of Enc(0) (no unequal-scale additions; required with exact bias scales).
	// HighPrecEncode: encode the plaintext masks with the 256-bit encoder.
	AccFirst       bool
	HighPrecEncode bool
	// SkipGlobalKeyCopies (runner memory option, default false): do not also add every enrolled owner's
	// relinearization / rotation keys to the global in-memory sets s.rlkSet / s.rtkSet (inference never reads
	// them; it loads each owner's keys from StorageDir), and during a request give every owner a fresh key set
	// instead of adding its keys to the shared client set. Each saves n x (rlk + rtks) of live memory.
	SkipGlobalKeyCopies bool
	DiagUseBiasAlt      bool
	DiagBiasAlt         map[string][4]*mkckks.Ciphertext

	// Model: "nn3" (default) or "nn3res" (NN3 + one residual block; every owner must enrol the block).
	Model string
	// Workers: owners evaluated concurrently within one query (default 1 = sequential, published path). Each worker
	// has its own evaluator (key-switching buffers), encryptor/encoder, profiler and copy of the input ciphertexts;
	// parameters (CRS) and the client's keys are shared read-only. Workers > 1 needs the exact-scale path
	// (AccFirst: the CSP makes no encryptions of zero) and is refused otherwise; diagnostics (DiagHook) run with 1.
	Workers int
	// VerifySequential (diagnostic): with Workers > 1, re-evaluate every owner sequentially on the same input, keys
	// and model ciphertexts and compare the encrypted owner sums party by party, coefficient by coefficient.
	VerifySequential bool
	// LeanStore (runner option --csp-memory lean; default false = published store and memory handling): the on-disk
	// store keeps every serialized object as a length-prefixed record (no gob message buffers at enrolment; rotation-key
	// continuations are appended instead of re-written), the model is read back one ciphertext at a time, and freed
	// memory is returned to the OS after each owner. The arithmetic and the protocol messages are unchanged.
	LeanStore bool
	// DropPageCache (runner option, Linux only): fsync and drop the page cache of every store file (POSIX_FADV_DONTNEED).
	DropPageCache bool
	resCount      map[string]int // NN3Res residual ciphertexts received per owner
}

const (
	modelNN3    = "nn3"
	modelNN3Res = "nn3res"
	// residual-block ciphertexts per owner: conv_a 128 diagonals, conv_b 128 diagonals, conv_a bias, conv_b bias
	resCiphertexts = 258
)

// SetAddLog (diagnostics only) observes the scales/levels of every ciphertext addition.
func (s *CSPServer) SetAddLog(f func(scaleA, scaleB float64, levelA, levelB int)) {
	s.evaluator.AddLog = f
}

// stageHook is set only while a diagnostic request runs (CSP requests are serialised by s.mu).
var stageHook func(stage string, ct *mkckks.Ciphertext)

// accFirst is set only while a diagnostic request with DiagAccFirst runs.
var accFirst bool

// hpMasks is set while a request of a CSP with HighPrecEncode runs (masks are encoded in package functions).
var hpMasks bool

// accStart returns the accumulator start: Enc(0) (default) or nil (first term, diagnostics).
func accStart(params mkckks.Parameters, encryptor *mkckks.Encryptor, pkSet *mkrlwe.PublicKeySet) *mkckks.Ciphertext {
	if accFirst {
		return nil
	}
	return encryptZero(params, encryptor, pkSet, "client")
}

func accAdd(evaluator *measure.CountingEvaluator, acc, t *mkckks.Ciphertext) *mkckks.Ciphertext {
	if acc == nil {
		return t
	}
	return evaluator.AddNew(acc, t)
}

func hook(stage string, ct *mkckks.Ciphertext) {
	if stageHook != nil {
		stageHook(stage, ct)
	}
}

// zeroCounter counts the CSP's encryptions of zero (encryptZero is a free function).
var zeroCounter *measure.CountingEvaluator

// SetLayerProfile selects "none", "basic" (per-layer time/ops/levels) or "detailed" (+ Go heap).
func (s *CSPServer) SetLayerProfile(mode string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if mode == "none" || mode == "" {
		s.prof = nil
		return
	}
	s.prof = &measure.Profiler{Ev: s.evaluator, Enabled: true, Detailed: mode == "detailed"}
}

// LastTrace returns the CSP-side measurements of the most recent request.
func (s *CSPServer) LastTrace() measure.CSPTrace {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.last
}

type ownerKeySet struct {
	pkSet  *mkrlwe.PublicKeySet
	rlkSet *mkrlwe.RelinearizationKeySet
	rtkSet *mkrlwe.RotationKeySet
}

func newOwnerKeySet(params mkckks.Parameters) *ownerKeySet {
	return &ownerKeySet{
		pkSet:  mkrlwe.NewPublicKeyKeySet(),
		rlkSet: mkrlwe.NewRelinearizationKeySet(params.Parameters),
		rtkSet: mkrlwe.NewRotationKeySet(),
	}
}

// StorageDir is where the CSP keeps enrolled models and owner keys on disk
// (legacy default "csp_disk" in the working directory).
var StorageDir = "csp_disk"

func NewCSPServer(params mkckks.Parameters) *CSPServer {
	storageDir := StorageDir
	if err := os.MkdirAll(storageDir, 0755); err != nil {
		panic(fmt.Sprintf("Failed to create storage directory: %v", err))
	}

	ev := measure.NewCountingEvaluator(params)
	zeroCounter = ev
	return &CSPServer{
		mkParams:         params,
		evaluator:        ev,
		OwnerTimeout:     5 * time.Second,
		encryptor:        mkckks.NewEncryptor(params),
		encryptedModels:  make(map[string]*common.EncryptedModel),
		pkSet:            mkrlwe.NewPublicKeyKeySet(),
		rlkSet:           mkrlwe.NewRelinearizationKeySet(params.Parameters),
		rtkSet:           mkrlwe.NewRotationKeySet(),
		dataOwnerClients: make(map[string]pb.DataOwnerServiceClient),
		dataOwnerConns:   make(map[string]*grpc.ClientConn),
		storageDir:       storageDir,
	}
}

func (s *CSPServer) Start(address string) error {
	maxSize := 1024 * 1024 * 1024 * 4
	server := grpc.NewServer(
		grpc.MaxRecvMsgSize(maxSize),
		grpc.MaxSendMsgSize(maxSize),
	)
	pb.RegisterCSPServiceServer(server, s)

	listener, err := net.Listen("tcp", address)
	if err != nil {
		return fmt.Errorf("failed to start listener: %v", err)
	}

	go func() {
		if err := server.Serve(listener); err != nil {
			fmt.Printf("CSP server error: %v\n", err)
		}
	}()

	for i := 0; i < 5; i++ {
		conn, err := net.DialTimeout("tcp", address, time.Second)
		if err == nil {
			conn.Close()
			return nil
		}
		time.Sleep(time.Second)
	}

	return fmt.Errorf("server failed to start within timeout")
}

func (s *CSPServer) GetTiming() CSPTiming {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.timing
}

func (s *CSPServer) EnrollModel(ctx context.Context, req *pb.EnrollModelRequest) (*pb.EnrollModelResponse, error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	transferLatency := time.Duration(time.Now().UnixNano() - req.RequestStartTime)
	s.timing.DataOwnerTransferTime = transferLatency

	// NN3Res: the residual-block ciphertexts arrive in continuation messages after the base enrolment (the whole model
	// exceeds the gRPC 4 GiB frame). They are appended as received (serialized, length-prefixed records) to
	// <owner>_res.bin and deserialized only when the model is loaded for inference.
	if len(req.Conv1Weights) == 0 && len(req.Conv2Weights) > 0 {
		if s.Model != modelNN3Res {
			return nil, fmt.Errorf("residual-block ciphertexts from %s, but the CSP serves model %q", req.OwnerId, s.Model)
		}
		if s.resCount == nil {
			s.resCount = map[string]int{}
		}
		if err := writeRecords(s.resPath(req.OwnerId), true, s.DropPageCache, req.Conv2Weights...); err != nil {
			return nil, fmt.Errorf("failed to store residual ciphertexts: %v", err)
		}
		s.resCount[req.OwnerId] += len(req.Conv2Weights)
		if got := s.resCount[req.OwnerId]; got > resCiphertexts {
			return nil, fmt.Errorf("%s sent %d residual ciphertexts (expected %d)", req.OwnerId, got, resCiphertexts)
		}
		return &pb.EnrollModelResponse{Success: true, Message: fmt.Sprintf("%s: %d/%d residual ciphertexts", req.OwnerId,
			s.resCount[req.OwnerId], resCiphertexts)}, nil
	}

	// Continuation of an enrollment whose message would exceed the gRPC 4 GiB limit (large profiles): no model,
	// only further rotation keys of an owner that already enrolled. Same keys, sent in a second message.
	if len(req.Conv1Weights) == 0 && len(req.RotationKeys) > 0 && s.LeanStore {
		if _, err := os.Stat(s.keysRecPath(req.OwnerId)); err != nil {
			return nil, fmt.Errorf("rotation-key continuation for %s before its enrollment: %v", req.OwnerId, err)
		}
		for _, rtkBytes := range req.RotationKeys {
			if s.SkipGlobalKeyCopies {
				break
			}
			if err := ser.AddRotationKeyFromBytes(s.rtkSet, rtkBytes, s.mkParams.Parameters); err != nil {
				return nil, fmt.Errorf("failed to add rotation key: %v", err)
			}
		}
		if err := writeRecords(s.keysRecPath(req.OwnerId), true, s.DropPageCache, req.RotationKeys...); err != nil {
			return nil, fmt.Errorf("failed to append keys to disk: %v", err)
		}
		return &pb.EnrollModelResponse{Success: true, Message: fmt.Sprintf("added %d rotation keys for %s", len(req.RotationKeys), req.OwnerId)}, nil
	}
	if len(req.Conv1Weights) == 0 && len(req.RotationKeys) > 0 {
		stored, err := s.loadKeysFromDisk(req.OwnerId)
		if err != nil {
			return nil, fmt.Errorf("rotation-key continuation for %s before its enrollment: %v", req.OwnerId, err)
		}
		for _, rtkBytes := range req.RotationKeys {
			if s.SkipGlobalKeyCopies {
				break
			}
			if err := ser.AddRotationKeyFromBytes(s.rtkSet, rtkBytes, s.mkParams.Parameters); err != nil {
				return nil, fmt.Errorf("failed to add rotation key: %v", err)
			}
		}
		if err := s.saveKeysToDisk(req.OwnerId, stored.PublicKey, stored.RelinearizationKey,
			append(stored.RotationKeys, req.RotationKeys...)); err != nil {
			return nil, fmt.Errorf("failed to save keys to disk: %v", err)
		}
		return &pb.EnrollModelResponse{Success: true, Message: fmt.Sprintf("added %d rotation keys for %s", len(req.RotationKeys), req.OwnerId)}, nil
	}

	if len(req.Conv1Weights) != 6 || len(req.Conv2Weights) != 64 || len(req.Fc1Weights) != 16 {
		return nil, fmt.Errorf("unexpected model shape from %s: %d/%d/%d ciphertexts", req.OwnerId, len(req.Conv1Weights),
			len(req.Conv2Weights), len(req.Fc1Weights))
	}
	if s.LeanStore {
		return s.enrollLean(req)
	}

	var conv1Weights [6]*mkckks.Ciphertext
	for i := 0; i < 6; i++ {
		ct, err := ser.DeserializeCiphertext(req.Conv1Weights[i], s.mkParams)
		if err != nil {
			return nil, fmt.Errorf("failed to deserialize Conv1 weight %d: %v", i, err)
		}
		conv1Weights[i] = ct
	}

	conv1Bias, err := ser.DeserializeCiphertext(req.Conv1Bias, s.mkParams)
	if err != nil {
		return nil, fmt.Errorf("failed to deserialize Conv1 bias: %v", err)
	}

	var conv2Weights [64]*mkckks.Ciphertext
	for i := 0; i < 64; i++ {
		ct, err := ser.DeserializeCiphertext(req.Conv2Weights[i], s.mkParams)
		if err != nil {
			return nil, fmt.Errorf("failed to deserialize Conv2 weight %d: %v", i, err)
		}
		conv2Weights[i] = ct
	}

	conv2Bias, err := ser.DeserializeCiphertext(req.Conv2Bias, s.mkParams)
	if err != nil {
		return nil, fmt.Errorf("failed to deserialize Conv2 bias: %v", err)
	}

	var fc1Weights [16]*mkckks.Ciphertext
	for i := 0; i < 16; i++ {
		ct, err := ser.DeserializeCiphertext(req.Fc1Weights[i], s.mkParams)
		if err != nil {
			return nil, fmt.Errorf("failed to deserialize FC1 weight %d: %v", i, err)
		}
		fc1Weights[i] = ct
	}

	fc1Bias, err := ser.DeserializeCiphertext(req.Fc1Bias, s.mkParams)
	if err != nil {
		return nil, fmt.Errorf("failed to deserialize FC1 bias: %v", err)
	}

	fc2Weights, err := ser.DeserializeCiphertext(req.Fc2Weights, s.mkParams)
	if err != nil {
		return nil, fmt.Errorf("failed to deserialize FC2 weights: %v", err)
	}

	fc2Bias, err := ser.DeserializeCiphertext(req.Fc2Bias, s.mkParams)
	if err != nil {
		return nil, fmt.Errorf("failed to deserialize FC2 bias: %v", err)
	}

	if err := ser.AddPublicKeyFromBytes(s.pkSet, req.PublicKey, s.mkParams.Parameters); err != nil {
		return nil, fmt.Errorf("failed to add public key: %v", err)
	}

	if !s.SkipGlobalKeyCopies {
		if err := ser.AddRelinKeyFromBytes(s.rlkSet, req.RelinearizationKey, s.mkParams.Parameters); err != nil {
			return nil, fmt.Errorf("failed to add relinearization key: %v", err)
		}

		for _, rtkBytes := range req.RotationKeys {
			if err := ser.AddRotationKeyFromBytes(s.rtkSet, rtkBytes, s.mkParams.Parameters); err != nil {
				return nil, fmt.Errorf("failed to add rotation key: %v", err)
			}
		}
	}

	model := &common.EncryptedModel{
		Conv1Weights: conv1Weights,
		Conv1Bias:    conv1Bias,
		Conv2Weights: conv2Weights,
		Conv2Bias:    conv2Bias,
		FC1Weights:   fc1Weights,
		FC1Bias:      fc1Bias,
		FC2Weights:   fc2Weights,
		FC2Bias:      fc2Bias,
	}

	if err := s.saveModelToDisk(req.OwnerId, model); err != nil {
		return nil, fmt.Errorf("failed to save model to disk: %v", err)
	}

	if err := s.saveKeysToDisk(req.OwnerId, req.PublicKey, req.RelinearizationKey, req.RotationKeys); err != nil {
		return nil, fmt.Errorf("failed to save keys to disk: %v", err)
	}

	return &pb.EnrollModelResponse{
		Success: true,
		Message: fmt.Sprintf("Successfully enrolled model for %s", req.OwnerId),
	}, nil
}

// func (s *CSPServer) RequestInference(ctx context.Context, req *pb.InferenceRequest) (*pb.InferenceResponse, error) {
// 	s.mu.Lock()
// 	defer s.mu.Unlock()

// 	transferLatency := time.Duration(time.Now().UnixNano() - req.RequestStartTime)
// 	s.timing.ClientTransferStats.AddSample(transferLatency)

// 	clientKeys := newOwnerKeySet(s.mkParams)
// 	defer func() {
// 		clientKeys.pkSet = nil
// 		clientKeys.rlkSet = nil
// 		clientKeys.rtkSet = nil
// 	}()

// 	if err := ser.AddPublicKeyFromBytes(clientKeys.pkSet, req.PublicKey, s.mkParams.Parameters); err != nil {
// 		return nil, fmt.Errorf("failed to add client public key: %v", err)
// 	}

// 	if err := ser.AddRelinKeyFromBytes(clientKeys.rlkSet, req.RelinearizationKey, s.mkParams.Parameters); err != nil {
// 		return nil, fmt.Errorf("failed to add client relinearization key: %v", err)
// 	}

// 	for _, rtkBytes := range req.RotationKeys {
// 		if err := ser.AddRotationKeyFromBytes(clientKeys.rtkSet, rtkBytes, s.mkParams.Parameters); err != nil {
// 			return nil, fmt.Errorf("failed to add client rotation key: %v", err)
// 		}
// 	}

// 	var encInput [6]*mkckks.Ciphertext
// 	for i := 0; i < 6; i++ {
// 		ct, err := ser.DeserializeCiphertext(req.EncryptedInput[i], s.mkParams)
// 		if err != nil {
// 			return nil, fmt.Errorf("failed to deserialize input %d: %v", i, err)
// 		}
// 		encInput[i] = ct
// 	}

// 	computeStart := time.Now()
// 	inferenceStart := time.Now()

// 	ownerIDs := make([]string, 0, len(s.dataOwnerClients))
// 	for ownerID := range s.dataOwnerClients {
// 		ownerIDs = append(ownerIDs, ownerID)
// 	}
// 	sort.Strings(ownerIDs)

// 	firstOwnerID := ownerIDs[0]
// 	ownerKeys := newOwnerKeySet(s.mkParams)
// 	if clientPK := clientKeys.pkSet.GetPublicKey("client"); clientPK != nil {
// 		ownerKeys.pkSet.AddPublicKey(clientPK)
// 	}
// 	ownerKeys.rlkSet = clientKeys.rlkSet
// 	ownerKeys.rtkSet = clientKeys.rtkSet

// 	model, err := s.loadModelFromDisk(firstOwnerID)
// 	if err != nil {
// 		return nil, fmt.Errorf("failed to load model for owner %s: %v", firstOwnerID, err)
// 	}

// 	keys, err := s.loadKeysFromDisk(firstOwnerID)
// 	if err != nil {
// 		return nil, fmt.Errorf("failed to load keys for owner %s: %v", firstOwnerID, err)
// 	}

// 	if err := ser.AddPublicKeyFromBytes(ownerKeys.pkSet, keys.PublicKey, s.mkParams.Parameters); err != nil {
// 		return nil, fmt.Errorf("failed to add owner public key: %v", err)
// 	}

// 	if err := ser.AddRelinKeyFromBytes(ownerKeys.rlkSet, keys.RelinearizationKey, s.mkParams.Parameters); err != nil {
// 		return nil, fmt.Errorf("failed to add owner relinearization key: %v", err)
// 	}

// 	for _, rtkBytes := range keys.RotationKeys {
// 		if err := ser.AddRotationKeyFromBytes(ownerKeys.rtkSet, rtkBytes, s.mkParams.Parameters); err != nil {
// 			return nil, fmt.Errorf("failed to add owner rotation key: %v", err)
// 		}
// 	}

// 	ensembleResult := s.performInferenceWithKeys(encInput, model, ownerKeys)
// 	model = nil
// 	ownerKeys = nil
// 	runtime.GC()

// 	for _, ownerID := range ownerIDs[1:] {
// 		ownerKeys = newOwnerKeySet(s.mkParams)
// 		if clientPK := clientKeys.pkSet.GetPublicKey("client"); clientPK != nil {
// 			ownerKeys.pkSet.AddPublicKey(clientPK)
// 		}
// 		ownerKeys.rlkSet = clientKeys.rlkSet
// 		ownerKeys.rtkSet = clientKeys.rtkSet

// 		model, err := s.loadModelFromDisk(ownerID)
// 		if err != nil {
// 			return nil, fmt.Errorf("failed to load model for owner %s: %v", ownerID, err)
// 		}

// 		keys, err := s.loadKeysFromDisk(ownerID)
// 		if err != nil {
// 			return nil, fmt.Errorf("failed to load keys for owner %s: %v", ownerID, err)
// 		}

// 		if err := ser.AddPublicKeyFromBytes(ownerKeys.pkSet, keys.PublicKey, s.mkParams.Parameters); err != nil {
// 			return nil, fmt.Errorf("failed to add owner public key: %v", err)
// 		}

// 		if err := ser.AddRelinKeyFromBytes(ownerKeys.rlkSet, keys.RelinearizationKey, s.mkParams.Parameters); err != nil {
// 			return nil, fmt.Errorf("failed to add owner relinearization key: %v", err)
// 		}

// 		for _, rtkBytes := range keys.RotationKeys {
// 			if err := ser.AddRotationKeyFromBytes(ownerKeys.rtkSet, rtkBytes, s.mkParams.Parameters); err != nil {
// 				return nil, fmt.Errorf("failed to add owner rotation key: %v", err)
// 			}
// 		}

// 		result := s.performInferenceWithKeys(encInput, model, ownerKeys)
// 		ensembleResult = s.evaluator.AddNew(ensembleResult, result)

// 		result = nil
// 		model = nil
// 		ownerKeys = nil
// 		runtime.GC()
// 	}

// 	for i := range encInput {
// 		encInput[i] = nil
// 	}
// 	runtime.GC()

// 	s.timing.InferenceStats.AddSample(time.Since(inferenceStart))
// 	s.timing.TotalComputeStats.AddSample(time.Since(computeStart))

// 	decryptionStart := time.Now().UnixNano()
// 	ensembleDecrypted := ensembleResult.CopyNew()
// 	ensembleResult = nil
// 	runtime.GC()

// 	for _, ownerID := range ownerIDs {
// 		resultBytes, err := ser.SerializeCiphertext(ensembleDecrypted)
// 		if err != nil {
// 			return nil, fmt.Errorf("failed to serialize result: %v", err)
// 		}

// 		partialDecBytes, err := s.dataOwnerClients[ownerID].PerformPartialDecryption(ctx, &pb.PartialDecryptionRequest{
// 			PartyId:          ownerID,
// 			EncryptedResult:  resultBytes,
// 			RequestStartTime: time.Now().UnixNano(),
// 		})
// 		if err != nil {
// 			return nil, fmt.Errorf("failed to get partial decryption from owner %s: %v", ownerID, err)
// 		}

// 		partialDec, err := ser.DeserializeCiphertext(partialDecBytes.PartialDecryption, s.mkParams)
// 		if err != nil {
// 			return nil, fmt.Errorf("failed to deserialize partial decryption: %v", err)
// 		}
// 		ensembleDecrypted.Value = partialDec.Value
// 		partialDec = nil
// 	}

// 	resultBytes, err := ser.SerializeCiphertext(ensembleDecrypted)
// 	if err != nil {
// 		return nil, fmt.Errorf("failed to serialize results: %v", err)
// 	}

// 	ensembleDecrypted = nil
// 	runtime.GC()

//		return &pb.InferenceResponse{
//			EncryptedResult:             resultBytes,
//			DecryptionProtocolStartTime: decryptionStart,
//		}, nil
//	}
func (s *CSPServer) RequestInference(ctx context.Context, req *pb.InferenceRequest) (*pb.InferenceResponse, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	hStart := time.Now()
	tr := measure.CSPTrace{InferencePerOwnerMs: map[string]float64{}, ModelLoadPerOwnerMs: map[string]float64{}}

	transferLatency := time.Duration(time.Now().UnixNano() - req.RequestStartTime)
	s.timing.ClientTransferStats.AddSample(transferLatency)

	// Client keys: sent with every request (legacy) or once in a key-registration
	// request without input (setup key mode). The deserialised key objects are
	// kept and added to a fresh per-request key set, as the legacy code did with
	// the keys of every request.
	if len(req.PublicKey) > 0 {
		tk := time.Now()
		pk, err := ser.DeserializePublicKey(req.PublicKey, s.mkParams.Parameters)
		if err != nil {
			return nil, fmt.Errorf("failed to add client public key: %v", err)
		}
		rlk, err := ser.DeserializeRelinearizationKey(req.RelinearizationKey, s.mkParams.Parameters)
		if err != nil {
			return nil, fmt.Errorf("failed to add client relinearization key: %v", err)
		}
		rtks := make([]*mkrlwe.RotationKey, 0, len(req.RotationKeys))
		for _, rtkBytes := range req.RotationKeys {
			rtk, err := ser.DeserializeRotationKey(rtkBytes, s.mkParams.Parameters)
			if err != nil {
				return nil, fmt.Errorf("failed to add client rotation key: %v", err)
			}
			rtks = append(rtks, rtk)
		}
		s.clientPKBytes, s.clientPK, s.clientRLK, s.clientRTKs = req.PublicKey, pk, rlk, rtks
		tr.KeyDeserializeMs = measure.Ms(time.Since(tk))
	}
	if len(req.PublicKey) == 0 && len(req.RotationKeys) > 0 && len(req.EncryptedInput) == 0 {
		// continuation of a large client key registration (further rotation keys of the same client)
		if s.clientPK == nil {
			return nil, fmt.Errorf("rotation-key continuation before the client key registration")
		}
		for _, rtkBytes := range req.RotationKeys {
			rtk, err := ser.DeserializeRotationKey(rtkBytes, s.mkParams.Parameters)
			if err != nil {
				return nil, fmt.Errorf("failed to add client rotation key: %v", err)
			}
			s.clientRTKs = append(s.clientRTKs, rtk)
		}
		return &pb.InferenceResponse{}, nil
	}
	if len(req.EncryptedInput) == 0 { // key registration only
		return &pb.InferenceResponse{}, nil
	}
	if s.clientPK == nil {
		return nil, fmt.Errorf("client keys are not registered")
	}
	clientPKBytes := s.clientPKBytes

	clientKeys := newOwnerKeySet(s.mkParams)
	clientKeys.pkSet.AddPublicKey(s.clientPK)
	clientKeys.rlkSet.AddRelinearizationKey(s.clientRLK)
	for _, rtk := range s.clientRTKs {
		clientKeys.rtkSet.AddRotationKey(rtk)
	}
	defer func() {
		clientKeys.pkSet = nil
		clientKeys.rlkSet = nil
		clientKeys.rtkSet = nil
	}()

	t := time.Now()
	var encInput [6]*mkckks.Ciphertext
	for i := 0; i < 6; i++ {
		ct, err := ser.DeserializeCiphertext(req.EncryptedInput[i], s.mkParams)
		if err != nil {
			return nil, fmt.Errorf("failed to deserialize input %d: %v", i, err)
		}
		encInput[i] = ct
		if s.DiagHook != nil {
			s.DiagHook(fmt.Sprintf("input%d", i), ct)
		}
	}
	tr.InputDeserializeMs = measure.Ms(time.Since(t))

	c0 := s.evaluator.C
	if s.prof != nil {
		s.prof.Layers = nil
	}
	computeStart := time.Now()
	inferenceStart := time.Now()

	ownerIDs := make([]string, 0, len(s.dataOwnerClients))
	for ownerID := range s.dataOwnerClients {
		ownerIDs = append(ownerIDs, ownerID)
	}
	sort.Strings(ownerIDs)
	if len(ownerIDs) == 0 {
		return nil, fmt.Errorf("no data owner is connected")
	}

	workers := s.Workers
	if workers < 1 || s.DiagHook != nil {
		workers = 1
	}
	if workers > len(ownerIDs) {
		workers = len(ownerIDs)
	}
	if workers > 1 && !(s.AccFirst || s.DiagAccFirst) {
		// the Enc(0) accumulators of the metadata path use a shared encryptor and the package-level zeroCounter
		return nil, fmt.Errorf("--workers > 1 needs the exact-scale path (--encode big256 --scale exact)")
	}
	par := &measure.ParallelTrace{Workers: workers}
	t0par := time.Now()
	var ensembleResult *mkckks.Ciphertext
	var ensembleMs float64
	if workers == 1 {
		// sequential (published path): load, evaluate and add one owner after the other
		for _, ownerID := range ownerIDs {
			tl := time.Now()
			ownerKeys, model, err := s.loadOwner(ownerID, clientKeys, false)
			if err != nil {
				return nil, err
			}
			loadMs := measure.Ms(time.Since(tl))
			tr.ModelLoadPerOwnerMs[ownerID] = loadMs
			common.Probe("csp/" + ownerID + "/loaded")

			ti := time.Now()
			if s.prof != nil {
				s.prof.Owner = ownerID
			}
			s.diagOwner = ownerID
			result := s.performInferenceWithKeys(encInput, model, ownerKeys)
			evalMs := measure.Ms(time.Since(ti))
			tr.InferencePerOwnerMs[ownerID] = evalMs
			par.PerOwner = append(par.PerOwner, measure.OwnerSchedule{Owner: ownerID, LoadStartMs: measure.Ms(tl.Sub(t0par)),
				LoadMs: loadMs, EvalStartMs: measure.Ms(ti.Sub(t0par)), EvalMs: evalMs})
			te := time.Now()
			if ensembleResult == nil {
				ensembleResult = result
			} else {
				ensembleResult = s.evaluator.AddNew(ensembleResult, result)
			}
			ensembleMs += measure.Ms(time.Since(te))

			result = nil
			model = nil
			ownerKeys = nil
			s.releaseMemory()
			common.Probe("csp/" + ownerID + "/released")
		}
	} else {
		var err error
		ensembleResult, ensembleMs, err = s.evaluateOwnersParallel(encInput, ownerIDs, clientKeys, workers, &tr, par, t0par)
		if err != nil {
			return nil, err
		}
	}
	par.OwnerSumMs = ensembleMs
	par.CSPWallMs = measure.Ms(time.Since(t0par))
	firstEval := -1.0
	for _, o := range par.PerOwner {
		par.OwnerLoadSumMs += o.LoadMs
		par.OwnerEvalSumMs += o.EvalMs
		if firstEval < 0 || o.EvalStartMs < firstEval {
			firstEval = o.EvalStartMs
		}
	}
	par.FirstEvalToSumMs = par.CSPWallMs - firstEval
	if s.VerifySequential && workers > 1 {
		par.VerifySequential = s.verifySequential(encInput, ownerIDs, clientKeys, ensembleResult)
	}
	tr.Parallel = par

	for i := range encInput {
		encInput[i] = nil
	}
	runtime.GC()

	s.timing.InferenceStats.AddSample(time.Since(inferenceStart))
	s.timing.TotalComputeStats.AddSample(time.Since(computeStart))
	tr.InferenceTotalMs = measure.Ms(time.Since(inferenceStart)) // includes model/key loading from disk
	tr.EnsembleMs = ensembleMs
	tr.EvalLevel, tr.EvalLogScale, tr.EvalParties = ensembleResult.Level(), measure.LogScale(ensembleResult), len(ensembleResult.Value)-1
	if s.DiagHook != nil {
		s.DiagHook("eval", ensembleResult)
	}

	decryptionStart := time.Now().UnixNano()
	ctForAgg := ensembleResult.CopyNew()
	ensembleResult = nil
	runtime.GC()

	t = time.Now()
	ctBytes, err := ser.SerializeCiphertext(ctForAgg)
	if err != nil {
		return nil, fmt.Errorf("failed to serialize result: %v", err)
	}
	tr.SerializeEvalMs = measure.Ms(time.Since(t))
	tr.EvalCtBytes = int64(len(ctBytes))

	// Encrypted-share decryption: each owner returns (h0, h1) under the client
	// key, which the CSP forwards (no extra round).
	clientID, err := encshare.ClientKeyID(clientPKBytes)
	if err != nil {
		return nil, err
	}

	type out struct {
		id  string
		res *pb.EncryptedPartialDecryptionShareResponse
		err error
		rpc measure.OwnerRPC
	}
	wg := sync.WaitGroup{}
	ch := make(chan out, len(ownerIDs))

	stageStart := time.Now()
	for _, ownerID := range ownerIDs {
		wg.Add(1)
		go func(oid string) {
			defer wg.Done()
			cctx, cancel := context.WithTimeout(ctx, s.OwnerTimeout)
			defer cancel()
			preq := &pb.PartialDecryptionRequest{
				EncryptedResult:  ctBytes,
				PartyId:          oid,
				RequestStartTime: time.Now().UnixNano(),
				ClientPublicKey:  clientPKBytes,
			}
			r := measure.OwnerRPC{Owner: oid, ReqBytes: int64(proto.Size(preq))}
			ts := time.Now()
			resp, err := s.dataOwnerClients[oid].PerformEncryptedPartialDecryptionShare(cctx, preq)
			r.RPCWallMs = measure.Ms(time.Since(ts))
			if err == nil {
				r.RespBytes = int64(proto.Size(resp))
			}
			ch <- out{id: oid, res: resp, err: err, rpc: r}
		}(ownerID)
	}
	wg.Wait()
	close(ch)
	tr.OwnerStageWallMs = measure.Ms(time.Since(stageStart))

	responses := make(map[string]encshare.Response, len(ownerIDs))
	for v := range ch {
		if v.err != nil {
			return nil, fmt.Errorf("encrypted share request failed from %s: %v", v.id, v.err)
		}
		responses[v.id] = encshare.Response{H0: v.res.H0, H1: v.res.H1}
		tr.Owners = append(tr.Owners, v.rpc)
	}
	sort.Slice(tr.Owners, func(i, j int) bool { return tr.Owners[i].Owner < tr.Owners[j].Owner })

	// (c0 + sum h_i0, cC + sum h_i1); the client component cC is preserved
	t = time.Now()
	ctForAgg, err = encshare.Aggregate(s.mkParams, ctForAgg, responses, clientID)
	if err != nil {
		return nil, fmt.Errorf("share aggregation: %v", err)
	}
	tr.AggregateMs = measure.Ms(time.Since(t))
	tr.AggLevel = ctForAgg.Level()
	if s.DiagHook != nil {
		s.DiagHook("aggregated", ctForAgg)
	}

	t = time.Now()
	resultBytes, err := ser.SerializeCiphertext(ctForAgg)
	if err != nil {
		return nil, fmt.Errorf("failed to serialize results: %v", err)
	}
	tr.SerializeResultMs = measure.Ms(time.Since(t))
	tr.Ops = s.evaluator.C.Sub(c0)
	if s.prof != nil {
		tr.Layers = append([]measure.LayerProfile(nil), s.prof.Layers...)
	}
	tr.HandlerMs = measure.Ms(time.Since(hStart))
	s.last = tr

	return &pb.InferenceResponse{
		EncryptedResult:             resultBytes,
		DecryptionProtocolStartTime: decryptionStart,
	}, nil
}

func (s *CSPServer) ConnectToDataOwner(ownerID string, address string) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	maxSize := 1024 * 1024 * 1024 * 4
	conn, err := grpc.Dial(
		address,
		grpc.WithTransportCredentials(insecure.NewCredentials()),
		grpc.WithDefaultCallOptions(
			grpc.MaxCallRecvMsgSize(maxSize),
			grpc.MaxCallSendMsgSize(maxSize),
		),
	)
	if err != nil {
		return fmt.Errorf("failed to connect to data owner %s: %v", ownerID, err)
	}

	client := pb.NewDataOwnerServiceClient(conn)
	s.dataOwnerConns[ownerID] = conn
	s.dataOwnerClients[ownerID] = client

	return nil
}

func (s *CSPServer) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()

	var errs []error
	for ownerID, conn := range s.dataOwnerConns {
		if err := conn.Close(); err != nil {
			errs = append(errs, fmt.Errorf("failed to close connection to data owner %s: %v", ownerID, err))
		}
	}

	s.dataOwnerConns = make(map[string]*grpc.ClientConn)
	s.dataOwnerClients = make(map[string]pb.DataOwnerServiceClient)
	s.encryptedModels = make(map[string]*common.EncryptedModel)

	if len(errs) > 0 {
		return fmt.Errorf("errors while closing CSP server: %v", errs)
	}
	return nil
}

func (s *CSPServer) DisconnectFromDataOwner(ownerID string) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	if conn, exists := s.dataOwnerConns[ownerID]; exists {
		if err := conn.Close(); err != nil {
			return fmt.Errorf("failed to close connection to data owner %s: %v", ownerID, err)
		}
		delete(s.dataOwnerConns, ownerID)
		delete(s.dataOwnerClients, ownerID)
	}
	return nil
}

func (s *CSPServer) DisconnectAllDataOwners() error {
	s.mu.Lock()
	defer s.mu.Unlock()

	for ownerID, conn := range s.dataOwnerConns {
		if err := conn.Close(); err != nil {
			return fmt.Errorf("failed to close connection to data owner %s: %v", ownerID, err)
		}
	}

	s.dataOwnerConns = make(map[string]*grpc.ClientConn)
	s.dataOwnerClients = make(map[string]pb.DataOwnerServiceClient)

	return nil
}

func conv1Operation(input [6]*mkckks.Ciphertext,
	weightEncodings [6]*mkckks.Ciphertext,
	biasEncoding *mkckks.Ciphertext,
	evaluator *measure.CountingEvaluator,
	rlkSet *mkrlwe.RelinearizationKeySet,
	rtkSet *mkrlwe.RotationKeySet) (*mkckks.Ciphertext, error) {

	if len(input) != 6 || len(weightEncodings) != 6 {
		return nil, fmt.Errorf("invalid input dimensions: expected 6 encodings")
	}

	multiplicationResults := make([]*mkckks.Ciphertext, 6)
	for i := 0; i < 6; i++ {
		if input[i] == nil || weightEncodings[i] == nil {
			return nil, fmt.Errorf("nil encoding found at index %d", i)
		}
		multiplicationResults[i] = evaluator.MulRelinNew(input[i], weightEncodings[i], rlkSet)
	}

	result := multiplicationResults[0]
	for i := 1; i < 6; i++ {
		result = evaluator.AddNew(result, multiplicationResults[i])
	}

	rotated := evaluator.RotateNew(result, 16384, rtkSet)
	result = evaluator.AddNew(result, rotated)

	if biasEncoding == nil {
		return nil, fmt.Errorf("bias encoding is nil")
	}
	hook("conv1_lin", result)
	result = evaluator.AddNew(result, biasEncoding)
	hook("conv1", result)
	return result, nil
}

func conv2Operation(input *mkckks.Ciphertext,
	weightEncodings [64]*mkckks.Ciphertext,
	biasEncoding *mkckks.Ciphertext,
	evaluator *measure.CountingEvaluator,
	encryptor *mkckks.Encryptor,
	pkSet *mkrlwe.PublicKeySet,
	rlkSet *mkrlwe.RelinearizationKeySet,
	rtkSet *mkrlwe.RotationKeySet,
	params mkckks.Parameters) (*mkckks.Ciphertext, error) {

	if input == nil || biasEncoding == nil {
		return nil, fmt.Errorf("input or bias is nil")
	}

	result := accStart(params, encryptor, pkSet)

	rotatedInputs := make([]*mkckks.Ciphertext, 8)
	inputHoisted := evaluator.HoistedForm(input)
	for i := 0; i < 8; i++ {
		rotatedInputs[i] = evaluator.RotateHoistedNew(input, 256*i, inputHoisted, rtkSet)
	}

	for i := 0; i < 8; i++ {
		intermediate := accStart(params, encryptor, pkSet)

		for j := 0; j < 8; j++ {
			weightIdx := 8*i + j
			temp := evaluator.MulRelinNew(rotatedInputs[j], weightEncodings[weightIdx], rlkSet)
			intermediate = accAdd(evaluator, intermediate, temp)
		}

		rotated := evaluator.RotateNew(intermediate, 256*8*i, rtkSet)
		result = accAdd(evaluator, result, rotated)
	}

	rotated128 := evaluator.RotateNew(result, 128, rtkSet)
	result = evaluator.AddNew(result, rotated128)
	rotated64 := evaluator.RotateNew(result, 64, rtkSet)
	result = evaluator.AddNew(result, rotated64)
	hook("conv2_lin", result)
	result = evaluator.AddNew(result, biasEncoding)
	hook("conv2_bias", result)

	maskMsg := mkckks.NewMessage(params)
	for i := 0; i < 128; i++ {
		for j := 0; j < 64; j++ {
			maskMsg.Value[i*256+j] = complex(1.0, 0)
		}
	}
	mask := common.EncodeMsgHP(hpMasks || common.HP("mask"), encryptor, params, maskMsg, params.Scale())
	result = evaluator.MulPtxtNew(result, mask)

	rotatedNeg64 := evaluator.RotateNew(result, -64, rtkSet)
	result = evaluator.AddNew(result, rotatedNeg64)
	rotatedNeg128 := evaluator.RotateNew(result, -128, rtkSet)
	result = evaluator.AddNew(result, rotatedNeg128)
	hook("conv2", result)

	return result, nil
}

func fc1Operation(input *mkckks.Ciphertext,
	weightEncodings [16]*mkckks.Ciphertext,
	biasEncoding *mkckks.Ciphertext,
	evaluator *measure.CountingEvaluator,
	encryptor *mkckks.Encryptor,
	pkSet *mkrlwe.PublicKeySet,
	rlkSet *mkrlwe.RelinearizationKeySet,
	rtkSet *mkrlwe.RotationKeySet,
	params mkckks.Parameters) (*mkckks.Ciphertext, error) {

	if input == nil || biasEncoding == nil {
		return nil, fmt.Errorf("input or bias is nil")
	}

	result := accStart(params, encryptor, pkSet)

	rotatedInputs := make([]*mkckks.Ciphertext, 4)
	inputHoisted := evaluator.HoistedForm(input)
	for i := 0; i < 4; i++ {
		rotatedInputs[i] = evaluator.RotateHoistedNew(input, 256*i, inputHoisted, rtkSet)
	}

	for i := 0; i < 4; i++ {
		intermediate := accStart(params, encryptor, pkSet)

		for j := 0; j < 4; j++ {
			weightIdx := i*4 + j
			temp := evaluator.MulRelinNew(rotatedInputs[j], weightEncodings[weightIdx], rlkSet)
			intermediate = accAdd(evaluator, intermediate, temp)
		}

		rotated := evaluator.RotateNew(intermediate, 256*4*i, rtkSet)
		result = accAdd(evaluator, result, rotated)
	}

	for _, shift := range []int{16384, 8192, 4096} {
		rotated := evaluator.RotateNew(result, shift, rtkSet)
		result = evaluator.AddNew(result, rotated)
	}

	for _, shift := range []int{32, 16, 8, 4, 2, 1} {
		rotated := evaluator.RotateNew(result, shift, rtkSet)
		result = evaluator.AddNew(result, rotated)
	}

	hook("fc1_lin", result)
	result = evaluator.AddNew(result, biasEncoding)
	hook("fc1_bias", result)

	maskMsg := mkckks.NewMessage(params)
	for i := 0; i < 512; i++ {
		maskMsg.Value[i*64] = complex(1.0, 0)
	}
	mask := common.EncodeMsgHP(hpMasks || common.HP("mask"), encryptor, params, maskMsg, params.Scale())
	result = evaluator.MulPtxtNew(result, mask)

	rotatedNeg1 := evaluator.RotateNew(result, -1, rtkSet)
	result = evaluator.AddNew(result, rotatedNeg1)
	hook("fc1", result)

	return result, nil
}

func fc2Operation(input *mkckks.Ciphertext,
	weightEncoding *mkckks.Ciphertext,
	biasEncoding *mkckks.Ciphertext,
	evaluator *measure.CountingEvaluator,
	encryptor *mkckks.Encryptor,
	rlkSet *mkrlwe.RelinearizationKeySet,
	rtkSet *mkrlwe.RotationKeySet,
	params mkckks.Parameters) (*mkckks.Ciphertext, error) {

	if input == nil || weightEncoding == nil || biasEncoding == nil {
		return nil, fmt.Errorf("one or more inputs are nil")
	}

	result := evaluator.MulRelinNew(input, weightEncoding, rlkSet)

	for shift := 64 * 32; shift >= 64; shift = shift / 2 {
		rotated := evaluator.RotateNew(result, shift, rtkSet)
		result = evaluator.AddNew(result, rotated)
	}

	maskMsg := mkckks.NewMessage(params)
	for i := 0; i < 5; i++ {
		maskMsg.Value[i*4096] = complex(1.0, 0)
		maskMsg.Value[i*4096+1] = complex(1.0, 0)
	}
	hook("fc2_lin", result)
	mask := common.EncodeMsgHP(hpMasks || common.HP("mask"), encryptor, params, maskMsg, params.Scale())
	result = evaluator.MulPtxtNew(result, mask)
	hook("fc2_masked", result)

	result = evaluator.AddNew(result, biasEncoding)
	hook("fc2", result)

	return result, nil
}

func encryptZero(params mkckks.Parameters, encryptor *mkckks.Encryptor, pkSet *mkrlwe.PublicKeySet, id string) *mkckks.Ciphertext {
	if zeroCounter != nil {
		zeroCounter.CountEncZero()
	}
	zeroMsg := mkckks.NewMessage(params)
	for i := 0; i < zeroMsg.Slots(); i++ {
		zeroMsg.Value[i] = complex(0.0, 0)
	}
	return encryptor.EncryptMsgNew(zeroMsg, pkSet.GetPublicKey(id))
}

/////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////// Memory management ////////////////////////////////////////////
/////////////////////////////////////////////////////////////////////////////////////////////////////

func (s *CSPServer) saveModelToDisk(ownerID string, model *common.EncryptedModel) error {
	storedModel := &common.StoredModel{
		Conv1Weights: make([][]byte, 6),
		Conv2Weights: make([][]byte, 64),
		FC1Weights:   make([][]byte, 16),
	}

	for i := 0; i < 6; i++ {
		bytes, err := ser.SerializeCiphertext(model.Conv1Weights[i])
		if err != nil {
			return fmt.Errorf("failed to serialize Conv1 weight %d: %v", i, err)
		}
		storedModel.Conv1Weights[i] = bytes
	}

	var err error
	if storedModel.Conv1Bias, err = ser.SerializeCiphertext(model.Conv1Bias); err != nil {
		return fmt.Errorf("failed to serialize Conv1 bias: %v", err)
	}

	for i := 0; i < 64; i++ {
		bytes, err := ser.SerializeCiphertext(model.Conv2Weights[i])
		if err != nil {
			return fmt.Errorf("failed to serialize Conv2 weight %d: %v", i, err)
		}
		storedModel.Conv2Weights[i] = bytes
	}

	if storedModel.Conv2Bias, err = ser.SerializeCiphertext(model.Conv2Bias); err != nil {
		return fmt.Errorf("failed to serialize Conv2 bias: %v", err)
	}

	for i := 0; i < 16; i++ {
		bytes, err := ser.SerializeCiphertext(model.FC1Weights[i])
		if err != nil {
			return fmt.Errorf("failed to serialize FC1 weight %d: %v", i, err)
		}
		storedModel.FC1Weights[i] = bytes
	}

	if storedModel.FC1Bias, err = ser.SerializeCiphertext(model.FC1Bias); err != nil {
		return fmt.Errorf("failed to serialize FC1 bias: %v", err)
	}

	if storedModel.FC2Weights, err = ser.SerializeCiphertext(model.FC2Weights); err != nil {
		return fmt.Errorf("failed to serialize FC2 weights: %v", err)
	}

	if storedModel.FC2Bias, err = ser.SerializeCiphertext(model.FC2Bias); err != nil {
		return fmt.Errorf("failed to serialize FC2 bias: %v", err)
	}

	modelPath := filepath.Join(s.storageDir, fmt.Sprintf("%s_model.gob", ownerID))
	file, err := os.Create(modelPath)
	if err != nil {
		return fmt.Errorf("failed to create model file: %v", err)
	}
	defer file.Close()

	encoder := gob.NewEncoder(file)
	if err := encoder.Encode(storedModel); err != nil {
		return fmt.Errorf("failed to encode model: %v", err)
	}

	return nil
}

func (s *CSPServer) loadModelGob(ownerID string) (*common.EncryptedModel, error) {
	modelPath := filepath.Join(s.storageDir, fmt.Sprintf("%s_model.gob", ownerID))
	file, err := os.Open(modelPath)
	if err != nil {
		return nil, fmt.Errorf("failed to open model file: %v", err)
	}
	defer file.Close()

	var storedModel common.StoredModel
	decoder := gob.NewDecoder(file)
	if err := decoder.Decode(&storedModel); err != nil {
		return nil, fmt.Errorf("failed to decode model: %v", err)
	}

	model := &common.EncryptedModel{
		Conv1Weights: [6]*mkckks.Ciphertext{},
		Conv2Weights: [64]*mkckks.Ciphertext{},
		FC1Weights:   [16]*mkckks.Ciphertext{},
	}

	for i := 0; i < 6; i++ {
		ct, err := ser.DeserializeCiphertext(storedModel.Conv1Weights[i], s.mkParams)
		if err != nil {
			return nil, fmt.Errorf("failed to deserialize Conv1 weight %d: %v", i, err)
		}
		model.Conv1Weights[i] = ct
	}

	if model.Conv1Bias, err = ser.DeserializeCiphertext(storedModel.Conv1Bias, s.mkParams); err != nil {
		return nil, fmt.Errorf("failed to deserialize Conv1 bias: %v", err)
	}

	for i := 0; i < 64; i++ {
		ct, err := ser.DeserializeCiphertext(storedModel.Conv2Weights[i], s.mkParams)
		if err != nil {
			return nil, fmt.Errorf("failed to deserialize Conv2 weight %d: %v", i, err)
		}
		model.Conv2Weights[i] = ct
	}

	if model.Conv2Bias, err = ser.DeserializeCiphertext(storedModel.Conv2Bias, s.mkParams); err != nil {
		return nil, fmt.Errorf("failed to deserialize Conv2 bias: %v", err)
	}

	for i := 0; i < 16; i++ {
		ct, err := ser.DeserializeCiphertext(storedModel.FC1Weights[i], s.mkParams)
		if err != nil {
			return nil, fmt.Errorf("failed to deserialize FC1 weight %d: %v", i, err)
		}
		model.FC1Weights[i] = ct
	}

	if model.FC1Bias, err = ser.DeserializeCiphertext(storedModel.FC1Bias, s.mkParams); err != nil {
		return nil, fmt.Errorf("failed to deserialize FC1 bias: %v", err)
	}

	if model.FC2Weights, err = ser.DeserializeCiphertext(storedModel.FC2Weights, s.mkParams); err != nil {
		return nil, fmt.Errorf("failed to deserialize FC2 weights: %v", err)
	}

	if model.FC2Bias, err = ser.DeserializeCiphertext(storedModel.FC2Bias, s.mkParams); err != nil {
		return nil, fmt.Errorf("failed to deserialize FC2 bias: %v", err)
	}

	return model, nil
}

func (s *CSPServer) saveKeysToDisk(ownerID string, pk []byte, rlk []byte, rtks [][]byte) error {
	keys := &common.StoredKeys{
		PublicKey:          pk,
		RelinearizationKey: rlk,
		RotationKeys:       rtks,
	}

	keysPath := filepath.Join(s.storageDir, fmt.Sprintf("%s_keys.gob", ownerID))
	file, err := os.Create(keysPath)
	if err != nil {
		return fmt.Errorf("failed to create keys file: %v", err)
	}
	defer file.Close()

	encoder := gob.NewEncoder(file)
	if err := encoder.Encode(keys); err != nil {
		return fmt.Errorf("failed to encode keys: %v", err)
	}

	return nil
}

func (s *CSPServer) loadKeysGob(ownerID string) (*common.StoredKeys, error) {
	keysPath := filepath.Join(s.storageDir, fmt.Sprintf("%s_keys.gob", ownerID))
	file, err := os.Open(keysPath)
	if err != nil {
		return nil, fmt.Errorf("failed to open keys file: %v", err)
	}
	defer file.Close()

	var keys common.StoredKeys
	decoder := gob.NewDecoder(file)
	if err := decoder.Decode(&keys); err != nil {
		return nil, fmt.Errorf("failed to decode keys: %v", err)
	}

	return &keys, nil
}

func (s *CSPServer) performInferenceWithKeys(input [6]*mkckks.Ciphertext, model *common.EncryptedModel, keys *ownerKeySet) *mkckks.Ciphertext {
	if s.DiagHook != nil {
		stageHook = func(stage string, ct *mkckks.Ciphertext) { s.DiagHook(s.diagOwner+"/"+stage, ct) }
		defer func() { stageHook = nil }()
	}
	if s.DiagAccFirst || s.AccFirst {
		accFirst = true
		defer func() { accFirst = false }()
	}
	if s.HighPrecEncode {
		hpMasks = true
		defer func() { hpMasks = false }()
	}
	return s.performInferenceW(input, model, keys, s.evaluator, s.encryptor, s.prof, s.diagOwner)
}

// performInferenceW evaluates one owner's model (NN3, or NN3Res when the model carries the residual block) with the
// given evaluator, encryptor and profiler. The request-level settings (stageHook, accFirst, hpMasks) are set by the
// caller and only read here.
func (s *CSPServer) performInferenceW(input [6]*mkckks.Ciphertext, model *common.EncryptedModel, keys *ownerKeySet,
	ev *measure.CountingEvaluator, enc *mkckks.Encryptor, prof *measure.Profiler, owner string) *mkckks.Ciphertext {
	conv1B, conv2B, fc1B, fc2B := model.Conv1Bias, model.Conv2Bias, model.FC1Bias, model.FC2Bias
	if alt, ok := s.DiagBiasAlt[owner]; s.DiagUseBiasAlt && ok {
		conv1B, conv2B, fc1B, fc2B = alt[0], alt[1], alt[2], alt[3]
	}
	end := prof.Begin("conv1", input[0])
	conv1Out, _ := conv1Operation(input, model.Conv1Weights, conv1B, ev, keys.rlkSet, keys.rtkSet)
	end(conv1Out)
	end = prof.Begin("square1", conv1Out)
	quad1Out := ev.MulRelinNew(conv1Out, conv1Out, keys.rlkSet)
	end(quad1Out)
	hook("square1", quad1Out)

	end = prof.Begin("conv2", quad1Out)
	conv2Out, _ := conv2Operation(quad1Out, model.Conv2Weights, conv2B, ev, enc, keys.pkSet, keys.rlkSet, keys.rtkSet, s.mkParams)
	end(conv2Out)
	end = prof.Begin("square2", conv2Out)
	quad2Out := ev.MulRelinNew(conv2Out, conv2Out, keys.rlkSet)
	end(quad2Out)
	hook("square2", quad2Out)

	if model.ResAW != nil {
		end = prof.Begin("res", quad2Out)
		quad2Out = resOperation(quad2Out, model, ev, enc, keys.pkSet, keys.rlkSet, keys.rtkSet, s.mkParams)
		end(quad2Out)
	}

	end = prof.Begin("fc1", quad2Out)
	fc1Out, _ := fc1Operation(quad2Out, model.FC1Weights, fc1B, ev, enc, keys.pkSet, keys.rlkSet, keys.rtkSet, s.mkParams)
	end(fc1Out)
	end = prof.Begin("square3", fc1Out)
	fc1Activated := ev.MulRelinNew(fc1Out, fc1Out, keys.rlkSet)
	end(fc1Activated)
	hook("square3", fc1Activated)

	end = prof.Begin("fc2", fc1Activated)
	result, _ := fc2Operation(fc1Activated, model.FC2Weights, fc2B, ev, enc, keys.rlkSet, keys.rtkSet, s.mkParams)
	end(result)

	return result
}

// ------------------------------------------------------------------------------------------- store dispatch
// Published store: <owner>_model.gob / <owner>_keys.gob (gob). Lean store (LeanStore): <owner>_model.bin /
// <owner>_keys.bin (length-prefixed records). NN3Res residual block: <owner>_res.bin (records) in both stores.

func (s *CSPServer) modelRecPath(ownerID string) string {
	return filepath.Join(s.storageDir, ownerID+"_model.bin")
}
func (s *CSPServer) keysRecPath(ownerID string) string {
	return filepath.Join(s.storageDir, ownerID+"_keys.bin")
}
func (s *CSPServer) resPath(ownerID string) string {
	return filepath.Join(s.storageDir, ownerID+"_res.bin")
}

func fileExists(p string) bool { _, err := os.Stat(p); return err == nil }

// loadModelFromDisk reads one owner's encrypted model (either store) and its residual block, and checks it against
// the served model.
func (s *CSPServer) loadModelFromDisk(ownerID string) (*common.EncryptedModel, error) {
	var model *common.EncryptedModel
	var err error
	if fileExists(s.modelRecPath(ownerID)) {
		model, err = s.loadModelRecords(ownerID)
	} else {
		model, err = s.loadModelGob(ownerID)
	}
	if err != nil {
		return nil, err
	}
	if fileExists(s.resPath(ownerID)) {
		rc := make([]*mkckks.Ciphertext, 0, resCiphertexts)
		if err := readRecords(s.resPath(ownerID), s.DropPageCache, func(i int, b []byte) error {
			ct, err := ser.DeserializeCiphertext(b, s.mkParams)
			if err != nil {
				return fmt.Errorf("residual ciphertext %d: %v", i, err)
			}
			rc = append(rc, ct)
			return nil
		}); err != nil {
			return nil, fmt.Errorf("failed to load the residual block of %s: %v", ownerID, err)
		}
		if len(rc) != resCiphertexts {
			return nil, fmt.Errorf("%s: %d residual ciphertexts on disk (expected %d)", ownerID, len(rc), resCiphertexts)
		}
		model.ResAW, model.ResBW, model.ResAB, model.ResBB = rc[:128], rc[128:256], rc[256], rc[257]
	}
	if (s.Model == modelNN3Res) != (model.ResAW != nil) {
		return nil, fmt.Errorf("owner %s: residual block enrolled = %v, but the CSP serves model %q", ownerID, model.ResAW != nil, s.Model)
	}
	return model, nil
}

func (s *CSPServer) loadKeysFromDisk(ownerID string) (*common.StoredKeys, error) {
	if !fileExists(s.keysRecPath(ownerID)) {
		return s.loadKeysGob(ownerID)
	}
	keys := &common.StoredKeys{}
	err := readRecords(s.keysRecPath(ownerID), s.DropPageCache, func(i int, b []byte) error {
		switch i {
		case 0:
			keys.PublicKey = b
		case 1:
			keys.RelinearizationKey = b
		default:
			keys.RotationKeys = append(keys.RotationKeys, b)
		}
		return nil
	})
	if err != nil {
		return nil, fmt.Errorf("failed to load keys of %s: %v", ownerID, err)
	}
	return keys, nil
}

// enrollLean (LeanStore): stores the base model and keys as received (each ciphertext is deserialized once as a
// validity check and dropped; no in-memory model, no gob message buffer).
func (s *CSPServer) enrollLean(req *pb.EnrollModelRequest) (*pb.EnrollModelResponse, error) {
	recs := make([][]byte, 0, 91)
	recs = append(recs, req.Conv1Weights...)
	recs = append(recs, req.Conv1Bias)
	recs = append(recs, req.Conv2Weights...)
	recs = append(recs, req.Conv2Bias)
	recs = append(recs, req.Fc1Weights...)
	recs = append(recs, req.Fc1Bias, req.Fc2Weights, req.Fc2Bias)
	for i, b := range recs {
		if _, err := ser.DeserializeCiphertext(b, s.mkParams); err != nil {
			return nil, fmt.Errorf("failed to deserialize model ciphertext %d of %s: %v", i, req.OwnerId, err)
		}
	}
	if err := writeRecords(s.modelRecPath(req.OwnerId), false, s.DropPageCache, recs...); err != nil {
		return nil, fmt.Errorf("failed to save model to disk: %v", err)
	}
	recs = nil
	if err := ser.AddPublicKeyFromBytes(s.pkSet, req.PublicKey, s.mkParams.Parameters); err != nil {
		return nil, fmt.Errorf("failed to add public key: %v", err)
	}
	if !s.SkipGlobalKeyCopies {
		if err := ser.AddRelinKeyFromBytes(s.rlkSet, req.RelinearizationKey, s.mkParams.Parameters); err != nil {
			return nil, fmt.Errorf("failed to add relinearization key: %v", err)
		}
		for _, rtkBytes := range req.RotationKeys {
			if err := ser.AddRotationKeyFromBytes(s.rtkSet, rtkBytes, s.mkParams.Parameters); err != nil {
				return nil, fmt.Errorf("failed to add rotation key: %v", err)
			}
		}
	}
	if err := writeRecords(s.keysRecPath(req.OwnerId), false, s.DropPageCache,
		append([][]byte{req.PublicKey, req.RelinearizationKey}, req.RotationKeys...)...); err != nil {
		return nil, fmt.Errorf("failed to save keys to disk: %v", err)
	}
	common.Probe("csp/" + req.OwnerId + "/base_model_and_keys_saved")
	return &pb.EnrollModelResponse{Success: true, Message: fmt.Sprintf("Successfully enrolled model for %s", req.OwnerId)}, nil
}

// writeRecords writes (or appends) length-prefixed records: 8-byte little-endian length + bytes.
func writeRecords(path string, appendMode, dropCache bool, recs ...[]byte) error {
	flag := os.O_CREATE | os.O_WRONLY | os.O_TRUNC
	if appendMode {
		flag = os.O_CREATE | os.O_WRONLY | os.O_APPEND
	}
	f, err := os.OpenFile(path, flag, 0o600)
	if err != nil {
		return err
	}
	w := bufio.NewWriterSize(f, 1<<20)
	var hdr [8]byte
	for _, b := range recs {
		binary.LittleEndian.PutUint64(hdr[:], uint64(len(b)))
		if _, err := w.Write(hdr[:]); err != nil {
			f.Close()
			return err
		}
		if _, err := w.Write(b); err != nil {
			f.Close()
			return err
		}
	}
	if err := w.Flush(); err != nil {
		f.Close()
		return err
	}
	if dropCache {
		common.DropCache(f)
	}
	return f.Close()
}

// readRecords calls fn for every record of path, in order, one record in memory at a time.
func readRecords(path string, dropCache bool, fn func(i int, b []byte) error) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer func() {
		if dropCache {
			common.DropCache(f)
		}
		f.Close()
	}()
	r := bufio.NewReaderSize(f, 1<<20)
	var hdr [8]byte
	for i := 0; ; i++ {
		if _, err := io.ReadFull(r, hdr[:]); err == io.EOF {
			return nil
		} else if err != nil {
			return err
		}
		b := make([]byte, binary.LittleEndian.Uint64(hdr[:]))
		if _, err := io.ReadFull(r, b); err != nil {
			return err
		}
		if err := fn(i, b); err != nil {
			return err
		}
	}
}

func (s *CSPServer) loadModelRecords(ownerID string) (*common.EncryptedModel, error) {
	cts := make([]*mkckks.Ciphertext, 0, 91)
	if err := readRecords(s.modelRecPath(ownerID), s.DropPageCache, func(i int, b []byte) error {
		ct, err := ser.DeserializeCiphertext(b, s.mkParams)
		if err != nil {
			return fmt.Errorf("model ciphertext %d: %v", i, err)
		}
		cts = append(cts, ct)
		return nil
	}); err != nil {
		return nil, fmt.Errorf("failed to load model of %s: %v", ownerID, err)
	}
	if len(cts) != 91 {
		return nil, fmt.Errorf("%s: %d model ciphertexts on disk (expected 91)", ownerID, len(cts))
	}
	m := &common.EncryptedModel{}
	copy(m.Conv1Weights[:], cts[0:6])
	m.Conv1Bias = cts[6]
	copy(m.Conv2Weights[:], cts[7:71])
	m.Conv2Bias = cts[71]
	copy(m.FC1Weights[:], cts[72:88])
	m.FC1Bias, m.FC2Weights, m.FC2Bias = cts[88], cts[89], cts[90]
	return m, nil
}

// releaseMemory after an owner's evaluation: runtime.GC() (published path) or, with LeanStore, a GC that also
// returns the freed pages to the OS.
func (s *CSPServer) releaseMemory() {
	if s.LeanStore {
		debug.FreeOSMemory()
	} else {
		runtime.GC()
	}
}

// loadOwner builds one owner's key set (the owner's keys from the store + the client's keys) and loads its model.
// fresh forces a per-owner key set holding the client's keys by reference (always used by concurrent workers, so that
// no worker adds keys to a shared set).
func (s *CSPServer) loadOwner(ownerID string, clientKeys *ownerKeySet, fresh bool) (*ownerKeySet, *common.EncryptedModel, error) {
	ownerKeys := newOwnerKeySet(s.mkParams)
	if clientPK := clientKeys.pkSet.GetPublicKey("client"); clientPK != nil {
		ownerKeys.pkSet.AddPublicKey(clientPK)
	}
	if s.SkipGlobalKeyCopies || fresh {
		// memory option: a fresh per-owner set holding the client's keys by reference, so this owner's keys
		// are released after its evaluation (sharing the client sets accumulates every owner's keys there
		// for the whole request: +rlk+rtks per owner)
		ownerKeys.rlkSet.AddRelinearizationKey(s.clientRLK)
		for _, rtk := range s.clientRTKs {
			ownerKeys.rtkSet.AddRotationKey(rtk)
		}
	} else {
		ownerKeys.rlkSet = clientKeys.rlkSet
		ownerKeys.rtkSet = clientKeys.rtkSet
	}
	model, err := s.loadModelFromDisk(ownerID)
	if err != nil {
		return nil, nil, fmt.Errorf("failed to load model for owner %s: %v", ownerID, err)
	}
	keys, err := s.loadKeysFromDisk(ownerID)
	if err != nil {
		return nil, nil, fmt.Errorf("failed to load keys for owner %s: %v", ownerID, err)
	}
	if err := ser.AddPublicKeyFromBytes(ownerKeys.pkSet, keys.PublicKey, s.mkParams.Parameters); err != nil {
		return nil, nil, fmt.Errorf("failed to add owner public key: %v", err)
	}
	if err := ser.AddRelinKeyFromBytes(ownerKeys.rlkSet, keys.RelinearizationKey, s.mkParams.Parameters); err != nil {
		return nil, nil, fmt.Errorf("failed to add owner relinearization key: %v", err)
	}
	for _, rtkBytes := range keys.RotationKeys {
		if err := ser.AddRotationKeyFromBytes(ownerKeys.rtkSet, rtkBytes, s.mkParams.Parameters); err != nil {
			return nil, nil, fmt.Errorf("failed to add owner rotation key: %v", err)
		}
	}
	return ownerKeys, model, nil
}

// ------------------------------------------------------------------------------- parallel owner evaluation

// forEachBounded runs fn(i) for i = 0..n-1 with at most workers calls in flight and waits for all of them.
func forEachBounded(n, workers int, fn func(i int)) {
	sem := make(chan struct{}, workers)
	var wg sync.WaitGroup
	for i := 0; i < n; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()
			fn(i)
		}(i)
	}
	wg.Wait()
}

// evaluateOwnersParallel evaluates the owners' models with up to workers concurrent workers. Each worker loads,
// evaluates and releases one owner's model and keys as the sequential path does, with its own evaluator,
// encryptor/encoder, profiler and copy of the input ciphertexts. The encrypted outputs are added afterwards in the
// sorted owner order (deterministic, identical to the sequential order).
func (s *CSPServer) evaluateOwnersParallel(encInput [6]*mkckks.Ciphertext, ownerIDs []string, clientKeys *ownerKeySet,
	workers int, tr *measure.CSPTrace, par *measure.ParallelTrace, t0 time.Time) (*mkckks.Ciphertext, float64, error) {
	type ownerRes struct {
		ct     *mkckks.Ciphertext
		ops    measure.OpCounts
		layers []measure.LayerProfile
		sched  measure.OwnerSchedule
		err    error
	}
	// request-level settings, read-only while the workers run (performInferenceW does not set them)
	if s.AccFirst || s.DiagAccFirst {
		accFirst = true
		defer func() { accFirst = false }()
	}
	if s.HighPrecEncode {
		hpMasks = true
		defer func() { hpMasks = false }()
	}
	results := make([]ownerRes, len(ownerIDs))
	forEachBounded(len(ownerIDs), workers, func(oi int) {
		ownerID := ownerIDs[oi]
		r := &results[oi]
		tl := time.Now()
		ownerKeys, model, err := s.loadOwner(ownerID, clientKeys, true)
		if err != nil {
			r.err = err
			return
		}
		loadMs := measure.Ms(time.Since(tl))
		common.Probe("csp/" + ownerID + "/loaded")
		var in [6]*mkckks.Ciphertext // worker-private copy of the client input
		for i := range encInput {
			in[i] = encInput[i].CopyNew()
		}
		ev := measure.NewCountingEvaluator(s.mkParams)
		enc := mkckks.NewEncryptor(s.mkParams)
		var prof *measure.Profiler
		if s.prof != nil {
			prof = &measure.Profiler{Ev: ev, Enabled: s.prof.Enabled, Detailed: s.prof.Detailed, Owner: ownerID}
		}
		ti := time.Now()
		r.ct = s.performInferenceW(in, model, ownerKeys, ev, enc, prof, ownerID)
		evalMs := measure.Ms(time.Since(ti))
		r.ops = ev.C
		if prof != nil {
			r.layers = prof.Layers
		}
		r.sched = measure.OwnerSchedule{Owner: ownerID, LoadStartMs: measure.Ms(tl.Sub(t0)), LoadMs: loadMs,
			EvalStartMs: measure.Ms(ti.Sub(t0)), EvalMs: evalMs}
		model, ownerKeys, in = nil, nil, [6]*mkckks.Ciphertext{}
		common.Probe("csp/" + ownerID + "/evaluated")
		s.releaseMemory()
	})
	var sum *mkckks.Ciphertext
	te := time.Now()
	for oi := range results {
		if results[oi].err != nil {
			return nil, 0, results[oi].err
		}
		if sum == nil {
			sum = results[oi].ct
		} else {
			sum = s.evaluator.AddNew(sum, results[oi].ct)
		}
		results[oi].ct = nil
	}
	sumMs := measure.Ms(time.Since(te))
	for oi := range results { // owner order: deterministic records
		s.evaluator.C = addOps(s.evaluator.C, results[oi].ops)
		if s.prof != nil {
			s.prof.Layers = append(s.prof.Layers, results[oi].layers...)
		}
		tr.ModelLoadPerOwnerMs[ownerIDs[oi]] = results[oi].sched.LoadMs
		tr.InferencePerOwnerMs[ownerIDs[oi]] = results[oi].sched.EvalMs
		par.PerOwner = append(par.PerOwner, results[oi].sched)
	}
	return sum, sumMs, nil
}

func addOps(a, b measure.OpCounts) measure.OpCounts {
	return measure.OpCounts{CtCtMul: a.CtCtMul + b.CtCtMul, CtSquare: a.CtSquare + b.CtSquare, CtPtMul: a.CtPtMul + b.CtPtMul,
		ConstMul: a.ConstMul + b.ConstMul, Rot: a.Rot + b.Rot, RotHoisted: a.RotHoisted + b.RotHoisted, Hoist: a.Hoist + b.Hoist,
		Add: a.Add + b.Add, Rescale: a.Rescale + b.Rescale, EncZero: a.EncZero + b.EncZero}
}

// verifySequential (diagnostic) re-evaluates every owner sequentially, with a fresh evaluator, on the same input,
// keys and model ciphertexts and compares the encrypted owner sum with par (exact-scale path: no randomness in the
// CSP circuit, so the two must be identical). Not counted in the trace's operation counts or times.
func (s *CSPServer) verifySequential(encInput [6]*mkckks.Ciphertext, ownerIDs []string, clientKeys *ownerKeySet, par *mkckks.Ciphertext) string {
	ev := measure.NewCountingEvaluator(s.mkParams)
	var sum *mkckks.Ciphertext
	for _, ownerID := range ownerIDs {
		ownerKeys, model, err := s.loadOwner(ownerID, clientKeys, true)
		if err != nil {
			return "error: " + err.Error()
		}
		r := s.performInferenceW(encInput, model, ownerKeys, ev, s.encryptor, nil, ownerID)
		if sum == nil {
			sum = r
		} else {
			sum = ev.AddNew(sum, r)
		}
		model, ownerKeys = nil, nil
		s.releaseMemory()
	}
	return CompareCiphertexts(par, sum)
}

// CompareCiphertexts compares two multi-key ciphertexts party by party (same parties, level, scale and every RNS
// coefficient). The serialized form is not canonical (parties are written in Go map order), so bytes are not compared.
func CompareCiphertexts(a, b *mkckks.Ciphertext) string {
	if a.Level() != b.Level() || a.Scale != b.Scale || len(a.Value) != len(b.Value) {
		return fmt.Sprintf("DIFFERENT level/scale/parties: %d/%g/%d vs %d/%g/%d", a.Level(), a.Scale, len(a.Value),
			b.Level(), b.Scale, len(b.Value))
	}
	ndiff, ncoef := 0, 0
	for id, pa := range a.Value {
		pb, ok := b.Value[id]
		if !ok {
			return "DIFFERENT: party " + id + " missing"
		}
		for j := 0; j <= a.Level(); j++ {
			for k := range pa.Coeffs[j] {
				ncoef++
				if pa.Coeffs[j][k] != pb.Coeffs[j][k] {
					ndiff++
				}
			}
		}
	}
	if ndiff == 0 {
		return fmt.Sprintf("identical: level %d, scale %g, %d parties, %d coefficients", a.Level(), a.Scale, len(a.Value), ncoef)
	}
	return fmt.Sprintf("DIFFERENT: %d of %d coefficients", ndiff, ncoef)
}

// ------------------------------------------------------------------------------------------- NN3Res block

// res1x1: 1x1 convolution 128 -> 128 on the conv2 layout (channel c in slots [256c, 256c+256): 64 positions x 4
// copies), channel-diagonal method with baby-step/giant-step:
//
//	Y = sum_{g<16} Rot(T_g, 2048 g),  T_g = sum_{b<8} D'_{8g+b} * Rot(X, 256 b),  D'_k = Rot(D_k, -2048 g) (owner)
//	  = Y0 + Rot(Y1, 16384),  Y0 = sum_{g<8} Rot(T_g, 2048 g),  Y1 = sum_{g<8} Rot(T_{g+8}, 2048 g)
//
// so only rotation offsets of RunnerRotations are used (7 hoisted baby steps, 14 giant steps, one 16384). The layout
// is preserved (no mask). 128 ciphertext-ciphertext products.
func res1x1(x *mkckks.Ciphertext, w []*mkckks.Ciphertext, bias *mkckks.Ciphertext, evaluator *measure.CountingEvaluator,
	encryptor *mkckks.Encryptor, pkSet *mkrlwe.PublicKeySet, rlkSet *mkrlwe.RelinearizationKeySet,
	rtkSet *mkrlwe.RotationKeySet, params mkckks.Parameters, tag string) *mkckks.Ciphertext {
	baby := make([]*mkckks.Ciphertext, 8)
	hx := evaluator.HoistedForm(x)
	for b := 0; b < 8; b++ {
		if b == 0 {
			baby[b] = x
		} else {
			baby[b] = evaluator.RotateHoistedNew(x, 256*b, hx, rtkSet)
		}
	}
	var halves [2]*mkckks.Ciphertext
	for half := 0; half < 2; half++ {
		acc := accStart(params, encryptor, pkSet)
		for g8 := 0; g8 < 8; g8++ {
			g := 8*half + g8
			inner := accStart(params, encryptor, pkSet)
			for b := 0; b < 8; b++ {
				inner = accAdd(evaluator, inner, evaluator.MulRelinNew(baby[b], w[8*g+b], rlkSet))
			}
			if g8 > 0 {
				inner = evaluator.RotateNew(inner, 2048*g8, rtkSet)
			}
			acc = accAdd(evaluator, acc, inner)
		}
		halves[half] = acc
	}
	out := evaluator.AddNew(halves[0], evaluator.RotateNew(halves[1], 16384, rtkSet))
	hook(tag+"_lin", out)
	out = evaluator.AddNew(out, bias)
	hook(tag, out)
	return out
}

// resOperation: h + conv_b(x^2(conv_a(h))). The skip branch (square2 output) is multiplied by the plaintext constant
// 1 encoded at ExactScales.SkipT (rescaled by two primes), so that both branches have exactly the scale of conv_b's
// output before they are added.
func resOperation(h *mkckks.Ciphertext, model *common.EncryptedModel, evaluator *measure.CountingEvaluator,
	encryptor *mkckks.Encryptor, pkSet *mkrlwe.PublicKeySet, rlkSet *mkrlwe.RelinearizationKeySet,
	rtkSet *mkrlwe.RotationKeySet, params mkckks.Parameters) *mkckks.Ciphertext {
	a := res1x1(h, model.ResAW, model.ResAB, evaluator, encryptor, pkSet, rlkSet, rtkSet, params, "res_a")
	sq := evaluator.MulRelinNew(a, a, rlkSet)
	hook("res_sq", sq)
	b := res1x1(sq, model.ResBW, model.ResBB, evaluator, encryptor, pkSet, rlkSet, rtkSet, params, "res_b")
	es := common.ComputeExactScales(params, true)
	one := mkckks.NewMessage(params)
	for i := range one.Value {
		one.Value[i] = complex(1, 0)
	}
	var pt *ckks.Plaintext
	if hpMasks {
		pt = common.EncodeMsgExact(params, one, es.SkipT, es.SkipMeta)
	} else {
		pt = common.EncodeMsgHP(false, encryptor, params, one, es.SkipMeta)
	}
	skip := evaluator.MulPtxtNew(h, pt)
	hook("res_skip", skip)
	if math.Abs(skip.Scale/b.Scale-1) > 1e-9 {
		panic(fmt.Sprintf("NN3Res skip scale %g vs conv_b %g", skip.Scale, b.Scale))
	}
	skip.Scale = b.Scale // float64 metadata equal up to rounding; the exact scales are equal by construction
	out := evaluator.AddNew(b, skip)
	hook("res", out)
	return out
}
