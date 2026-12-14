package dataowner

import (
	"context"
	"fmt"
	"math/big"
	"net"
	"runtime/debug"
	"sync"
	"time"

	"cnn/mnist/go_inference/common"
	pb "cnn/mnist/go_inference/proto"
	"secure-ensemble/pkg/encshare"
	"secure-ensemble/pkg/measure"
	ser "secure-ensemble/pkg/serialization"

	"github.com/seunghu-kim/snu-mghe/mkckks"
	"github.com/seunghu-kim/snu-mghe/mkrlwe"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/protobuf/proto"
)

type DataOwnerTiming struct {
	KeyGenStats           common.TimingStats
	ModelEncryptionStats  common.TimingStats
	PartialDecryptionTime time.Duration
}

type DataOwner struct {
	ownerID   string
	mkParams  mkckks.Parameters
	flooding  mkrlwe.FloodingConfig   // partial-decryption noise; legacy by default
	pkCache   encshare.PublicKeyCache // client public keys only (never zero encryptions)
	evaluator *mkckks.Evaluator
	encryptor *mkckks.Encryptor

	sk   *mkrlwe.SecretKey
	pk   *mkrlwe.PublicKey
	rlk  *mkrlwe.RelinearizationKey
	rtks map[int]*mkrlwe.RotationKey

	cspClient pb.CSPServiceClient
	timing    DataOwnerTiming
	mu        sync.RWMutex

	lastShare measure.OwnerShareTrace
	enroll    measure.OwnerSetup

	// Numerics options of the measurement runner (set before EnrollModel; default: the published path).
	// HighPrecEncode: encode the enrolled weights and biases with the 256-bit encoder (common.EncodeMsgHP).
	// ExactBiasScales (needs HighPrecEncode): encode the fc1 / fc2 bias at the exact rational scale of the
	// linear sum it is added to (common.ComputeExactScales, public profile and circuit only) instead of Delta.
	HighPrecEncode  bool
	ExactBiasScales bool
	// ReleaseEvalKeys (runner memory option): drop the owner's own relinearization and rotation keys after
	// they were sent to the CSP in EnrollModel (the owner never uses them again; the CSP keeps its copy).
	ReleaseEvalKeys bool
}

// LastShare returns the owner-side cost of the most recent share response.
func (d *DataOwner) LastShare() measure.OwnerShareTrace {
	d.mu.RLock()
	defer d.mu.RUnlock()
	return d.lastShare
}

// EnrollTrace returns the one-time key generation / model enrolment cost.
func (d *DataOwner) EnrollTrace() measure.OwnerSetup {
	d.mu.RLock()
	defer d.mu.RUnlock()
	e := d.enroll
	e.Owner = d.ownerID
	e.KeyGenMs = measure.Ms(d.timing.KeyGenStats.Mean)
	e.ModelEncryptMs = measure.Ms(d.timing.ModelEncryptionStats.Mean)
	return e
}

// DiagEncryptFC1BiasAtScale (diagnostics only) encrypts the fc1 bias, laid out as in EnrollModel, with the
// message encoded at the given scale. The plaintext is encoded at that scale (EncodeMsgNewScale) and then
// encrypted; mkckks EncryptMsgNewScale cannot be used, because EncryptMsg encodes at the default scale and
// overwrites the ciphertext scale with it.
func (d *DataOwner) DiagEncryptFC1BiasAtScale(fc1b []float64, scale float64) *mkckks.Ciphertext {
	msg := mkckks.NewMessage(d.mkParams)
	for i := 0; i < 8192; i++ {
		msg.Value[i] = complex(fc1b[i%64], 0)
	}
	pt := common.EncodeMsgHP(d.HighPrecEncode || common.HP("owner"), d.encryptor, d.mkParams, msg, scale)
	idset := mkrlwe.NewIDSet()
	idset.Add(d.pk.ID)
	ct := mkckks.NewCiphertext(d.mkParams, idset, d.mkParams.MaxLevel(), scale)
	d.encryptor.EncryptPtxt(pt, d.pk, ct)
	return ct
}

// DiagEncryptFC2BiasAtScale (diagnostics only): the fc2 bias with the slot layout of EnrollModel, encoded at
// the given scale and encrypted (see DiagEncryptFC1BiasAtScale).
func (d *DataOwner) DiagEncryptFC2BiasAtScale(fc2b []float64, scale float64) *mkckks.Ciphertext {
	paddedBias := make([]float64, 16)
	copy(paddedBias, fc2b)
	msg := mkckks.NewMessage(d.mkParams)
	for i := 0; i < 512; i++ {
		for j := 0; j < 16; j++ {
			msg.Value[i*16+j] = complex(paddedBias[j], 0)
		}
	}
	pt := common.EncodeMsgHP(d.HighPrecEncode || common.HP("owner"), d.encryptor, d.mkParams, msg, scale)
	idset := mkrlwe.NewIDSet()
	idset.Add(d.pk.ID)
	ct := mkckks.NewCiphertext(d.mkParams, idset, d.mkParams.MaxLevel(), scale)
	d.encryptor.EncryptPtxt(pt, d.pk, ct)
	return ct
}

func (d *DataOwner) GetOwnerID() string {
	return d.ownerID
}

type DataOwnerServer struct {
	pb.UnimplementedDataOwnerServiceServer
	dataOwner *DataOwner
}

func (d *DataOwner) GetTiming() DataOwnerTiming {
	d.mu.RLock()
	defer d.mu.RUnlock()
	return d.timing
}

func NewDataOwner(ownerID string, params mkckks.Parameters, cspAddr string) (*DataOwner, error) {
	maxSize := 1024 * 1024 * 1024 * 4
	conn, err := grpc.Dial(
		cspAddr,
		grpc.WithTransportCredentials(insecure.NewCredentials()),
		grpc.WithDefaultCallOptions(
			grpc.MaxCallRecvMsgSize(maxSize),
			grpc.MaxCallSendMsgSize(maxSize),
		),
	)
	if err != nil {
		return nil, fmt.Errorf("failed to connect to CSP: %v", err)
	}

	return &DataOwner{
		ownerID:   ownerID,
		mkParams:  params,
		flooding:  mkrlwe.LegacyFloodingConfig(),
		evaluator: mkckks.NewEvaluator(params),
		encryptor: mkckks.NewEncryptor(params),
		cspClient: pb.NewCSPServiceClient(conn),
		rtks:      make(map[int]*mkrlwe.RotationKey),
	}, nil
}

func (d *DataOwner) GenerateKeys() error {
	d.mu.Lock()
	defer d.mu.Unlock()

	startTime := time.Now()
	kgen := mkckks.NewKeyGenerator(d.mkParams)
	d.sk, d.pk = kgen.GenKeyPair(d.ownerID)
	d.rlk = kgen.GenRelinearizationKey(d.sk)

	rotations := []int{1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32,
		34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62, 64,
		128, 256, 512, 1024, 2048, 4096}
	for _, rot := range rotations {
		rtk := kgen.GenRotationKey(rot, d.sk)
		d.rtks[rot] = rtk
	}

	d.timing.KeyGenStats.AddSample(time.Since(startTime))
	return nil
}

func (d *DataOwner) EnrollModel(fc1w [][]float64, fc1b []float64, fc2w [][]float64, fc2b []float64) error {
	d.mu.Lock()
	defer d.mu.Unlock()

	encryptStart := time.Now()
	fc1WeightsCipher := make([]*mkckks.Ciphertext, 8)
	flattenedWeights := flattenMatrix(fc1w, 1024)

	for group := 0; group < 8; group++ {
		msg := mkckks.NewMessage(d.mkParams)
		valueIdx := 0
		for d := group * 8; d < (group+1)*8; d++ {
			diagonalVec := getDiagonalVector(flattenedWeights, 64, 1024, d)
			for _, val := range diagonalVec {
				msg.Value[valueIdx] = complex(val, 0)
				valueIdx++
			}
		}
		fc1WeightsCipher[group] = common.EncryptMsgHP(d.HighPrecEncode || common.HP("owner"), d.encryptor, d.mkParams, msg, d.pk)
	}

	fc1BiasMsg := mkckks.NewMessage(d.mkParams)
	for i := 0; i < 8192; i++ {
		fc1BiasMsg.Value[i] = complex(fc1b[i%64], 0)
	}
	var es common.ExactScales
	if d.ExactBiasScales {
		if !d.HighPrecEncode {
			return fmt.Errorf("ExactBiasScales needs HighPrecEncode")
		}
		es = common.ComputeExactScales(d.mkParams)
	}
	var encFC1Bias *mkckks.Ciphertext
	if d.ExactBiasScales {
		encFC1Bias = common.EncryptPtxtAt(d.encryptor, d.mkParams, common.EncodeMsgExact(d.mkParams, fc1BiasMsg, es.TA, es.SA), d.pk)
	} else {
		encFC1Bias = common.EncryptMsgHP(d.HighPrecEncode || common.HP("owner"), d.encryptor, d.mkParams, fc1BiasMsg, d.pk)
	}

	paddedMatrix := make([][]float64, 16)
	for i := 0; i < 16; i++ {
		paddedMatrix[i] = make([]float64, 64)
		if i < len(fc2w) {
			copy(paddedMatrix[i], fc2w[i])
		}
	}

	fc2WeightsMsg := mkckks.NewMessage(d.mkParams)
	diagonals := make([]complex128, 16*64)
	for d := 0; d < 16; d++ {
		for i := 0; i < 64; i++ {
			row := i % 16
			col := (i + d) % 64
			diagonals[d*64+i] = complex(paddedMatrix[row][col], 0)
		}
	}

	for i := 0; i < 8; i++ {
		copy(fc2WeightsMsg.Value[i*1024:i*1024+1024], diagonals)
	}
	encFC2Weights := common.EncryptMsgHP(d.HighPrecEncode || common.HP("owner"), d.encryptor, d.mkParams, fc2WeightsMsg, d.pk)

	paddedBias := make([]float64, 16)
	copy(paddedBias, fc2b)

	fc2BiasMsg := mkckks.NewMessage(d.mkParams)
	for i := 0; i < 512; i++ {
		for j := 0; j < 16; j++ {
			fc2BiasMsg.Value[i*16+j] = complex(paddedBias[j], 0)
		}
	}
	var encFC2Bias *mkckks.Ciphertext
	if d.ExactBiasScales {
		encFC2Bias = common.EncryptPtxtAt(d.encryptor, d.mkParams, common.EncodeMsgExact(d.mkParams, fc2BiasMsg, es.TB, es.SB), d.pk)
	} else {
		encFC2Bias = common.EncryptMsgHP(d.HighPrecEncode || common.HP("owner"), d.encryptor, d.mkParams, fc2BiasMsg, d.pk)
	}
	d.timing.ModelEncryptionStats.AddSample(time.Since(encryptStart))

	serializationStart := time.Now().UnixNano()
	tser := time.Now()
	fc1WeightsBytes := make([][]byte, 8)
	for i := 0; i < 8; i++ {
		bytes, err := ser.SerializeCiphertext(fc1WeightsCipher[i])
		if err != nil {
			return fmt.Errorf("failed to serialize FC1 weight %d: %v", i, err)
		}
		fc1WeightsBytes[i] = bytes
	}

	fc1BiasBytes, err := ser.SerializeCiphertext(encFC1Bias)
	if err != nil {
		return fmt.Errorf("failed to serialize FC1 bias: %v", err)
	}

	fc2WeightsBytes, err := ser.SerializeCiphertext(encFC2Weights)
	if err != nil {
		return fmt.Errorf("failed to serialize FC2 weights: %v", err)
	}

	fc2BiasBytes, err := ser.SerializeCiphertext(encFC2Bias)
	if err != nil {
		return fmt.Errorf("failed to serialize FC2 bias: %v", err)
	}

	pkBytes, err := ser.SerializePublicKey(d.pk)
	if err != nil {
		return fmt.Errorf("failed to serialize public key: %v", err)
	}

	rlkBytes, err := ser.SerializeRelinearizationKey(d.rlk)
	if err != nil {
		return fmt.Errorf("failed to serialize relinearization key: %v", err)
	}

	allRtkBytes := make([][]byte, 0, len(d.rtks))
	for _, rtk := range d.rtks {
		rtkBytes, err := ser.SerializeRotationKey(rtk)
		if err != nil {
			return fmt.Errorf("failed to serialize rotation key: %v", err)
		}
		allRtkBytes = append(allRtkBytes, rtkBytes)
	}

	req := &pb.EnrollModelRequest{
		OwnerId:                d.ownerID,
		Fc1Weights:             fc1WeightsBytes,
		Fc1Bias:                fc1BiasBytes,
		Fc2Weights:             fc2WeightsBytes,
		Fc2Bias:                fc2BiasBytes,
		PublicKey:              pkBytes,
		RelinearizationKey:     rlkBytes,
		RotationKeys:           allRtkBytes,
		SerializationStartTime: serializationStart,
	}
	d.enroll.SerializeMs = measure.Ms(time.Since(tser))
	d.enroll.ReqBytes = int64(proto.Size(req))
	d.enroll.ModelBytes = int64(len(fc1BiasBytes) + len(fc2WeightsBytes) + len(fc2BiasBytes))
	for _, b := range fc1WeightsBytes {
		d.enroll.ModelBytes += int64(len(b))
	}
	d.enroll.KeyBytes = int64(len(pkBytes) + len(rlkBytes))
	for _, b := range allRtkBytes {
		d.enroll.KeyBytes += int64(len(b))
	}
	trpc := time.Now()
	_, err = d.cspClient.EnrollModel(context.Background(), req)
	d.enroll.EnrollRPCMs = measure.Ms(time.Since(trpc))
	if err == nil && d.ReleaseEvalKeys {
		req, allRtkBytes, rlkBytes = nil, nil, nil
		d.rlk, d.rtks = nil, map[int]*mkrlwe.RotationKey{}
		debug.FreeOSMemory()
	}

	return err
}

func flattenMatrix(matrix [][]float64, padCols int) []float64 {
	rows := len(matrix)
	flattened := make([]float64, rows*padCols)
	for i := 0; i < rows; i++ {
		for j := 0; j < len(matrix[i]); j++ {
			flattened[i*padCols+j] = matrix[i][j]
		}
	}
	return flattened
}

func getDiagonalVector(matrix []float64, rows, cols, diagonalIndex int) []float64 {
	diagonalVec := make([]float64, cols)
	for i := 0; i < cols; i++ {
		row := i % rows
		index := row*cols + ((i + diagonalIndex) % cols)
		if index < len(matrix) {
			diagonalVec[i] = matrix[index]
		}
	}
	return diagonalVec
}

func (d *DataOwner) StartServer(address string) (func(), error) {
	maxSize := 1024 * 1024 * 1024 * 4
	server := grpc.NewServer(
		grpc.MaxRecvMsgSize(maxSize),
		grpc.MaxSendMsgSize(maxSize),
	)

	pb.RegisterDataOwnerServiceServer(server, &DataOwnerServer{dataOwner: d})

	listener, err := net.Listen("tcp", address)
	if err != nil {
		return nil, fmt.Errorf("failed to start listener: %v", err)
	}

	go func() {
		if err := server.Serve(listener); err != nil {
			fmt.Printf("[DataOwner %s] Server error: %v\n", d.ownerID, err)
		}
	}()

	cleanup := func() {
		server.GracefulStop()
		listener.Close()
	}

	return cleanup, nil
}

// PerformEncryptedPartialDecryptionShare answers a decryption request with the
// encrypted share (h0, h1) = (c_i*s_i + phi_i + r_i0, r_i1), (r_i0, r_i1) a fresh
// encryption of zero under the client public key carried by the request
// (forwarded by the CSP from the client's InferenceRequest; cached by hash).
// The raw share, phi_i and the zero encryption are not returned or logged.
// The raw-share RPC PerformPartialDecryptionShare is no longer implemented
// (UnimplementedDataOwnerServiceServer answers codes.Unimplemented).
func (d *DataOwner) PerformEncryptedPartialDecryptionShare(ctx context.Context, req *pb.PartialDecryptionRequest) (*pb.EncryptedPartialDecryptionShareResponse, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	sk, cfg := d.sk, d.flooding
	if sk == nil {
		return nil, fmt.Errorf("data owner %s has no key", d.ownerID)
	}
	start := time.Now()
	h0, h1, tm, err := encshare.OwnerRespond(d.mkParams, cfg, sk, req.EncryptedResult, req.ClientPublicKey, &d.pkCache)
	if err != nil {
		return nil, fmt.Errorf("encrypted share: %v", err)
	}
	elapsed := time.Since(start)
	d.timing.PartialDecryptionTime = elapsed

	resp := &pb.EncryptedPartialDecryptionShareResponse{
		PartyId: d.ownerID,
		H0:      h0,
		H1:      h1,
	}
	d.lastShare = measure.OwnerShareTrace{HandlerMs: measure.Ms(elapsed), DeserializeMs: measure.Ms(tm.Deserialize),
		ShareMs: measure.Ms(tm.Share), ZeroEncMs: measure.Ms(tm.ZeroEnc), SerializeMs: measure.Ms(tm.Serialize),
		ReqBytes: int64(proto.Size(req)), RespBytes: int64(proto.Size(resp))}
	return resp, nil
}

func (s *DataOwnerServer) PerformEncryptedPartialDecryptionShare(ctx context.Context, req *pb.PartialDecryptionRequest) (*pb.EncryptedPartialDecryptionShareResponse, error) {
	return s.dataOwner.PerformEncryptedPartialDecryptionShare(ctx, req)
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

// DiagEncryptBiasAtExactScale (diagnostics only): the fc1 (which=1) or fc2 (which=2) bias with the slot layout of
// EnrollModel, encoded at the exact rational scale T (256-bit, common.EncodeMsgExact) and encrypted; the
// ciphertext carries the float64 metadata scale meta (the metadata of the linear sum it is added to).
func (d *DataOwner) DiagEncryptBiasAtExactScale(which int, bias []float64, T *big.Float, meta float64) *mkckks.Ciphertext {
	msg := mkckks.NewMessage(d.mkParams)
	switch which {
	case 1:
		for i := 0; i < 8192; i++ {
			msg.Value[i] = complex(bias[i%64], 0)
		}
	case 2:
		padded := make([]float64, 16)
		copy(padded, bias)
		for i := 0; i < 512; i++ {
			for j := 0; j < 16; j++ {
				msg.Value[i*16+j] = complex(padded[j], 0)
			}
		}
	default:
		panic("DiagEncryptBiasAtExactScale: which must be 1 or 2")
	}
	return common.EncryptPtxtAt(d.encryptor, d.mkParams, common.EncodeMsgExact(d.mkParams, msg, T, meta), d.pk)
}
