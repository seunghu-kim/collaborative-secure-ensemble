package dataowner

import (
	"context"
	"fmt"
	"logistic_regression/go_inference/exactlr"
	"net"
	"sync"
	"time"

	pb "logistic_regression/go_inference/proto"
	"secure-ensemble/pkg/encshare"
	"secure-ensemble/pkg/logistic"
	"secure-ensemble/pkg/measure"
	"secure-ensemble/pkg/serialization"

	"github.com/seunghu-kim/snu-mghe/mkckks"
	"github.com/seunghu-kim/snu-mghe/mkrlwe"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/protobuf/proto"
)

type DataOwnerTiming struct {
	KeyGeneration     time.Duration
	ModelEncryption   time.Duration
	PartialDecryption time.Duration
}

func (d *DataOwner) GetTiming() DataOwnerTiming {
	d.mu.RLock()
	defer d.mu.RUnlock()
	return d.timing
}

type DataOwner struct {
	// Basic info
	ownerID string
	dataSet string

	// Crypto components
	mkParams  mkckks.Parameters
	flooding  mkrlwe.FloodingConfig   // partial-decryption noise; legacy by default
	pkCache   encshare.PublicKeyCache // client public keys only (never zero encryptions)
	evaluator *mkckks.Evaluator
	encryptor *mkckks.Encryptor
	config    logistic.BatchConfig

	// Keys
	sk   *mkrlwe.SecretKey
	pk   *mkrlwe.PublicKey
	rlk  *mkrlwe.RelinearizationKey
	rtks map[int]*mkrlwe.RotationKey

	// CSP connection
	cspClient pb.CSPServiceClient
	timing    DataOwnerTiming
	mu        sync.RWMutex

	shares []measure.OwnerShareTrace // share responses since the last DrainShares (LR: soft + logit per query)
	enroll measure.OwnerSetup

	// Exact: encrypt the model for the LR-N15-D90 circuit (exactlr: 256-bit encoding, weights at 2^75, intercept
	// at 2^150). MaxDecryptions > 0: refuse share requests beyond that many with the current key (warm-up and
	// retries included); Decryptions counts every share computed with the current key.
	Exact          bool
	MaxDecryptions int
	Decryptions    int
}

// DrainShares returns and clears the owner-side traces of the share responses served so far.
func (d *DataOwner) DrainShares() []measure.OwnerShareTrace {
	d.mu.Lock()
	defer d.mu.Unlock()
	out := d.shares
	d.shares = nil
	return out
}

// EnrollTrace returns the one-time key generation / model enrolment cost.
func (d *DataOwner) EnrollTrace() measure.OwnerSetup {
	d.mu.RLock()
	defer d.mu.RUnlock()
	e := d.enroll
	e.Owner = d.ownerID
	e.KeyGenMs = measure.Ms(d.timing.KeyGeneration)
	e.ModelEncryptMs = measure.Ms(d.timing.ModelEncryption)
	return e
}

type DataOwnerServer struct {
	pb.UnimplementedDataOwnerServiceServer
	dataOwner *DataOwner
}

func NewDataOwnerServer(dataOwner *DataOwner) *DataOwnerServer {
	return &DataOwnerServer{
		dataOwner: dataOwner,
	}
}

func NewDataOwner(ownerID, dataSet string, params mkckks.Parameters, config logistic.BatchConfig, cspAddr string) (*DataOwner, error) {
	conn, err := grpc.DialContext(
		context.Background(),
		cspAddr,
		grpc.WithTransportCredentials(insecure.NewCredentials()),
	)
	if err != nil {
		return nil, fmt.Errorf("failed to connect to CSP: %v", err)
	}

	d := &DataOwner{
		ownerID:   ownerID,
		dataSet:   dataSet,
		mkParams:  params,
		flooding:  mkrlwe.LegacyFloodingConfig(),
		evaluator: mkckks.NewEvaluator(params),
		encryptor: mkckks.NewEncryptor(params),
		config:    config,
		cspClient: pb.NewCSPServiceClient(conn),
		rtks:      make(map[int]*mkrlwe.RotationKey),
	}

	return d, nil
}

func (d *DataOwner) GenerateKeys() error {
	d.mu.Lock()
	defer d.mu.Unlock()

	startTime := time.Now()

	kgen := mkckks.NewKeyGenerator(d.mkParams)
	d.sk, d.pk = kgen.GenKeyPair(d.ownerID)
	d.Decryptions = 0 // new key
	d.rlk = kgen.GenRelinearizationKey(d.sk)

	rotations := getRotations(d.config)
	for _, rot := range rotations {
		rtk := kgen.GenRotationKey(rot, d.sk)
		d.rtks[rot] = rtk
	}

	d.timing.KeyGeneration = time.Since(startTime)
	return nil
}

func (d *DataOwner) EnrollModel(weights, intercept []float64) error {
	d.mu.Lock()
	defer d.mu.Unlock()

	// fmt.Printf("[DataOwner %s] Starting model enrollment process...\n", d.ownerID)

	encryptStart := time.Now()
	if d.Exact {
		wv, bv := exactlr.ModelSlots(d.config, weights, intercept[0])
		encWeights := exactlr.EncryptBig(d.mkParams, d.encryptor, wv, exactlr.LogInScale, d.pk)
		encIntercept := exactlr.EncryptBig(d.mkParams, d.encryptor, bv, 2*exactlr.LogInScale, d.pk)
		d.timing.ModelEncryption = time.Since(encryptStart)
		return d.sendModel(encWeights, encIntercept)
	}
	weightMatrix := logistic.CreateWeightMatrix(weights, d.config.SampleCount)
	weightsBatched := logistic.CreateBatchedMatrix(weightMatrix, d.config)
	weightMsg := mkckks.NewMessage(d.mkParams)
	copy(weightMsg.Value, weightsBatched)
	encWeights := d.encryptor.EncryptMsgNew(weightMsg, d.pk)

	interceptMatrix := make([][]float64, d.config.FeatureDim)
	for k := range interceptMatrix {
		interceptMatrix[k] = make([]float64, d.config.SampleCount)
		for l := 0; l < d.config.SampleCount; l++ {
			interceptMatrix[k][l] = intercept[0]
		}
	}
	interceptBatched := logistic.CreateBatchedMatrix(interceptMatrix, d.config)
	interceptMsg := mkckks.NewMessage(d.mkParams)
	copy(interceptMsg.Value, interceptBatched)
	encIntercept := d.encryptor.EncryptMsgNew(interceptMsg, d.pk)
	d.timing.ModelEncryption = time.Since(encryptStart)
	return d.sendModel(encWeights, encIntercept)
}

// sendModel serializes and enrolls the encrypted model with the CSP (called with d.mu held).
func (d *DataOwner) sendModel(encWeights, encIntercept *mkckks.Ciphertext) error {
	serializationStart := time.Now().UnixNano()
	tser := time.Now()
	encWeightsBytes, err := serialization.SerializeCiphertext(encWeights)
	if err != nil {
		return fmt.Errorf("failed to serialize weights: %v", err)
	}
	encInterceptBytes, err := serialization.SerializeCiphertext(encIntercept)
	if err != nil {
		return fmt.Errorf("failed to serialize intercept: %v", err)
	}
	pkBytes, err := serialization.SerializePublicKey(d.pk)
	if err != nil {
		return fmt.Errorf("failed to serialize public key: %v", err)
	}
	rlkBytes, err := serialization.SerializeRelinearizationKey(d.rlk)
	if err != nil {
		return fmt.Errorf("failed to serialize relinearization key: %v", err)
	}
	allRtkBytes := make([][]byte, 0)
	for _, rtk := range d.rtks {
		rtkBytes, err := serialization.SerializeRotationKey(rtk)
		if err != nil {
			return fmt.Errorf("failed to serialize rotation key: %v", err)
		}
		allRtkBytes = append(allRtkBytes, rtkBytes)
	}

	req := &pb.EnrollModelRequest{
		OwnerId:                d.ownerID,
		EncryptedWeights:       encWeightsBytes,
		EncryptedIntercept:     encInterceptBytes,
		PublicKey:              pkBytes,
		RelinearizationKey:     rlkBytes,
		RotationKeys:           allRtkBytes,
		SerializationStartTime: serializationStart,
	}
	d.enroll.SerializeMs = measure.Ms(time.Since(tser))
	d.enroll.ReqBytes = int64(proto.Size(req))
	d.enroll.ModelBytes = int64(len(encWeightsBytes) + len(encInterceptBytes))
	d.enroll.KeyBytes = int64(len(pkBytes) + len(rlkBytes))
	for _, b := range allRtkBytes {
		d.enroll.KeyBytes += int64(len(b))
	}
	trpc := time.Now()
	_, err = d.cspClient.EnrollModel(context.Background(), req)
	d.enroll.EnrollRPCMs = measure.Ms(time.Since(trpc))
	if err != nil {
		return err
	}

	return nil
}

// PerformEncryptedPartialDecryptionShare answers a decryption request with the
// encrypted share (h0, h1) = (c_i*s_i + phi_i + r_i0, r_i1), (r_i0, r_i1) a fresh
// encryption of zero under the client public key carried by the request
// (forwarded by the CSP from the client's InferenceRequest; cached by hash).
// The raw share, phi_i and the zero encryption are not returned or logged.
// The raw-share RPC PerformPartialDecryptionShare is no longer implemented
// (UnimplementedDataOwnerServiceServer answers codes.Unimplemented).
func (d *DataOwner) PerformEncryptedPartialDecryptionShare(ctx context.Context, req *pb.PartialDecryptionRequest) (*pb.EncryptedPartialDecryptionShareResponse, error) {
	d.mu.RLock()
	sk, cfg := d.sk, d.flooding
	d.mu.RUnlock()
	if sk == nil {
		return nil, fmt.Errorf("data owner %s has no key", d.ownerID)
	}
	d.mu.Lock()
	if d.MaxDecryptions > 0 && d.Decryptions >= d.MaxDecryptions {
		d.mu.Unlock()
		return nil, fmt.Errorf("data owner %s: decryption limit %d per key reached", d.ownerID, d.MaxDecryptions)
	}
	d.Decryptions++
	d.mu.Unlock()
	start := time.Now()
	h0, h1, tm, err := encshare.OwnerRespond(d.mkParams, cfg, sk, req.EncryptedResult, req.ClientPublicKey, &d.pkCache)
	if err != nil {
		return nil, fmt.Errorf("encrypted share: %v", err)
	}
	elapsed := time.Since(start)
	resp := &pb.EncryptedPartialDecryptionShareResponse{
		PartyId: d.ownerID,
		H0:      h0,
		H1:      h1,
	}
	d.mu.Lock()
	d.timing.PartialDecryption = elapsed
	d.shares = append(d.shares, measure.OwnerShareTrace{HandlerMs: measure.Ms(elapsed), DeserializeMs: measure.Ms(tm.Deserialize),
		ShareMs: measure.Ms(tm.Share), ZeroEncMs: measure.Ms(tm.ZeroEnc), SerializeMs: measure.Ms(tm.Serialize),
		ReqBytes: int64(proto.Size(req)), RespBytes: int64(proto.Size(resp))})
	d.mu.Unlock()

	return resp, nil
}

func (s *DataOwnerServer) PerformEncryptedPartialDecryptionShare(ctx context.Context, req *pb.PartialDecryptionRequest) (*pb.EncryptedPartialDecryptionShareResponse, error) {
	return s.dataOwner.PerformEncryptedPartialDecryptionShare(ctx, req)
}

func (d *DataOwner) StartServer(address string) (func(), error) {
	listener, err := net.Listen("tcp", address)
	if err != nil {
		return nil, fmt.Errorf("failed to start listener: %v", err)
	}

	maxSize := 1024 * 1024 * 1024 * 4 // 4GB
	server := grpc.NewServer(
		grpc.MaxRecvMsgSize(maxSize),
		grpc.MaxSendMsgSize(maxSize),
	)

	pb.RegisterDataOwnerServiceServer(server, NewDataOwnerServer(d))

	// fmt.Printf("[DataOwner %s] Starting server on %s\n", d.ownerID, address)
	go func() {
		if err := server.Serve(listener); err != nil {
			fmt.Printf("[DataOwner %s] Server error: %v\n", d.ownerID, err)
		}
	}()
	cleanup := func() {
		// fmt.Printf("[DataOwner %s] Shutting down server...\n", d.ownerID)
		server.GracefulStop()
		listener.Close()
	}

	return cleanup, nil
}

// Helper function to get rotations based on config
func getRotations(config logistic.BatchConfig) []int {
	rotations := []int{}
	for i := 0; (1 << i) < config.FeaturePad; i++ {
		rotations = append(rotations, (1<<i)*config.SamplePad)
	}
	return rotations
}

// SetFloodingConfig replaces the noise distribution used for partial-decryption
// shares after validating it against the CKKS parameters. The default is
// mkrlwe.LegacyFloodingConfig() (Gaussian sigma = 3.2, bound = 19), i.e. the
// behaviour of the published experiments. Noise-free shares cannot be configured.
func (d *DataOwner) SetFloodingConfig(cfg mkrlwe.FloodingConfig) error {
	if err := cfg.Validate(d.mkParams.Parameters); err != nil {
		return err
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	d.flooding = cfg
	return nil
}

// FloodingConfig returns the current partial-decryption noise configuration.
func (d *DataOwner) FloodingConfig() mkrlwe.FloodingConfig {
	d.mu.RLock()
	defer d.mu.RUnlock()
	return d.flooding
}
