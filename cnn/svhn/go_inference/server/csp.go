package server

import (
	"context"
	"encoding/gob"
	"fmt"
	"net"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"sync"
	"time"

	"cnn/svhn/go_inference/common"
	pb "cnn/svhn/go_inference/proto"
	"secure-ensemble/pkg/encshare"
	"secure-ensemble/pkg/measure"
	ser "secure-ensemble/pkg/serialization"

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
}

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

	// Continuation of an enrollment whose message would exceed the gRPC 4 GiB limit (large profiles): no model,
	// only further rotation keys of an owner that already enrolled. Same keys, sent in a second message.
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

	var ensembleResult *mkckks.Ciphertext
	var ensembleMs float64
	for _, ownerID := range ownerIDs {
		tl := time.Now()
		ownerKeys := newOwnerKeySet(s.mkParams)
		if clientPK := clientKeys.pkSet.GetPublicKey("client"); clientPK != nil {
			ownerKeys.pkSet.AddPublicKey(clientPK)
		}
		if s.SkipGlobalKeyCopies {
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
			return nil, fmt.Errorf("failed to load model for owner %s: %v", ownerID, err)
		}
		keys, err := s.loadKeysFromDisk(ownerID)
		if err != nil {
			return nil, fmt.Errorf("failed to load keys for owner %s: %v", ownerID, err)
		}
		if err := ser.AddPublicKeyFromBytes(ownerKeys.pkSet, keys.PublicKey, s.mkParams.Parameters); err != nil {
			return nil, fmt.Errorf("failed to add owner public key: %v", err)
		}
		if err := ser.AddRelinKeyFromBytes(ownerKeys.rlkSet, keys.RelinearizationKey, s.mkParams.Parameters); err != nil {
			return nil, fmt.Errorf("failed to add owner relinearization key: %v", err)
		}
		for _, rtkBytes := range keys.RotationKeys {
			if err := ser.AddRotationKeyFromBytes(ownerKeys.rtkSet, rtkBytes, s.mkParams.Parameters); err != nil {
				return nil, fmt.Errorf("failed to add owner rotation key: %v", err)
			}
		}
		tr.ModelLoadPerOwnerMs[ownerID] = measure.Ms(time.Since(tl))

		ti := time.Now()
		if s.prof != nil {
			s.prof.Owner = ownerID
		}
		s.diagOwner = ownerID
		result := s.performInferenceWithKeys(encInput, model, ownerKeys)
		tr.InferencePerOwnerMs[ownerID] = measure.Ms(time.Since(ti))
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
		runtime.GC()
	}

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

func (s *CSPServer) loadModelFromDisk(ownerID string) (*common.EncryptedModel, error) {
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

func (s *CSPServer) loadKeysFromDisk(ownerID string) (*common.StoredKeys, error) {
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
	conv1B, conv2B, fc1B, fc2B := model.Conv1Bias, model.Conv2Bias, model.FC1Bias, model.FC2Bias
	if alt, ok := s.DiagBiasAlt[s.diagOwner]; s.DiagUseBiasAlt && ok {
		conv1B, conv2B, fc1B, fc2B = alt[0], alt[1], alt[2], alt[3]
	}
	end := s.prof.Begin("conv1", input[0])
	conv1Out, _ := conv1Operation(input, model.Conv1Weights, conv1B, s.evaluator, keys.rlkSet, keys.rtkSet)
	end(conv1Out)
	end = s.prof.Begin("square1", conv1Out)
	quad1Out := s.evaluator.MulRelinNew(conv1Out, conv1Out, keys.rlkSet)
	end(quad1Out)
	hook("square1", quad1Out)

	end = s.prof.Begin("conv2", quad1Out)
	conv2Out, _ := conv2Operation(quad1Out, model.Conv2Weights, conv2B, s.evaluator, s.encryptor, keys.pkSet, keys.rlkSet, keys.rtkSet, s.mkParams)
	end(conv2Out)
	end = s.prof.Begin("square2", conv2Out)
	quad2Out := s.evaluator.MulRelinNew(conv2Out, conv2Out, keys.rlkSet)
	end(quad2Out)
	hook("square2", quad2Out)

	end = s.prof.Begin("fc1", quad2Out)
	fc1Out, _ := fc1Operation(quad2Out, model.FC1Weights, fc1B, s.evaluator, s.encryptor, keys.pkSet, keys.rlkSet, keys.rtkSet, s.mkParams)
	end(fc1Out)
	end = s.prof.Begin("square3", fc1Out)
	fc1Activated := s.evaluator.MulRelinNew(fc1Out, fc1Out, keys.rlkSet)
	end(fc1Activated)
	hook("square3", fc1Activated)

	end = s.prof.Begin("fc2", fc1Activated)
	result, _ := fc2Operation(fc1Activated, model.FC2Weights, fc2B, s.evaluator, s.encryptor, keys.rlkSet, keys.rtkSet, s.mkParams)
	end(result)

	return result
}
