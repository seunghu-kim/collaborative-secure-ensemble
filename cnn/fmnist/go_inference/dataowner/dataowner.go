package dataowner

import (
	"context"
	"fmt"
	"net"
	"runtime/debug"
	"sync"
	"time"

	"cnn/fmnist/go_inference/common"
	pb "cnn/fmnist/go_inference/proto"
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
	KeyGenStats            common.TimingStats
	ModelEncryptionStats   common.TimingStats
	PartialDecryptionStats common.TimingStats
}

type DataOwner struct {
	ownerID   string
	mkParams  mkckks.Parameters
	flooding  mkrlwe.FloodingConfig   // partial-decryption noise; legacy by default
	pkCache   encshare.PublicKeyCache // client public keys only (never zero encryptions)
	evaluator *mkckks.Evaluator
	encryptor *mkckks.Encryptor
	decryptor *mkckks.Decryptor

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
	// HighPrecEncode: 256-bit encoder for weights and biases. ExactBiasScales (needs HighPrecEncode): the conv,
	// fc1 and fc2 biases at the exact rational scales of their linear sums (common.ComputeExactScales).
	// ReleaseEvalKeys: drop the owner's relinearization / rotation keys after EnrollModel sent them.
	HighPrecEncode  bool
	ExactBiasScales bool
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

type DataOwnerServer struct {
	pb.UnimplementedDataOwnerServiceServer
	dataOwner *DataOwner
}

func (d *DataOwner) GetOwnerID() string {
	return d.ownerID
}

func (d *DataOwner) GetTiming() DataOwnerTiming {
	d.mu.RLock()
	defer d.mu.RUnlock()
	return d.timing
}

func NewDataOwner(ownerID string, params mkckks.Parameters, cspAddr string) (*DataOwner, error) {
	maxSize := 1024 * 1024 * 1024 * 8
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
		decryptor: mkckks.NewDecryptor(params),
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

func (d *DataOwner) EnrollModel(convW [][]float64, convB []float64, fc1w [][]float64, fc1b []float64,
	fc2w [][]float64, fc2b []float64) error {
	d.mu.Lock()
	defer d.mu.Unlock()

	encryptStart := time.Now()
	hp := d.HighPrecEncode || common.HP("owner")
	var es common.ExactScales
	if d.ExactBiasScales {
		if !d.HighPrecEncode {
			return fmt.Errorf("ExactBiasScales needs HighPrecEncode")
		}
		es = common.ComputeExactScales(d.mkParams)
	}
	encBias := func(k int, msg *mkckks.Message) *mkckks.Ciphertext {
		if d.ExactBiasScales {
			return common.EncryptPtxtAt(d.encryptor, d.mkParams, common.EncodeMsgExact(d.mkParams, msg, es.T[k], es.Meta[k]), d.pk)
		}
		return common.EncryptMsgHP(hp, d.encryptor, d.mkParams, msg, d.pk)
	}
	encConvWeights := encryptConvWeights(d.mkParams, d.encryptor, convW, d.pk, hp)
	convBiasMsg := mkckks.NewMessage(d.mkParams)
	copy(convBiasMsg.Value, encodeConvBias(convB))
	encConvBias := encBias(0, convBiasMsg)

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
		fc1WeightsCipher[group] = common.EncryptMsgHP(hp, d.encryptor, d.mkParams, msg, d.pk)
	}

	fc1BiasMsg := mkckks.NewMessage(d.mkParams)
	for i := 0; i < 8192; i++ {
		fc1BiasMsg.Value[i] = complex(fc1b[i%64], 0)
	}
	encFC1Bias := encBias(1, fc1BiasMsg)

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
	encFC2Weights := common.EncryptMsgHP(hp, d.encryptor, d.mkParams, fc2WeightsMsg, d.pk)

	paddedBias := make([]float64, 16)
	copy(paddedBias, fc2b)

	fc2BiasMsg := mkckks.NewMessage(d.mkParams)
	for i := 0; i < 512; i++ {
		for j := 0; j < 16; j++ {
			fc2BiasMsg.Value[i*16+j] = complex(paddedBias[j], 0)
		}
	}
	encFC2Bias := encBias(2, fc2BiasMsg)
	d.timing.ModelEncryptionStats.AddSample(time.Since(encryptStart))

	serializationStart := time.Now().UnixNano()
	tser := time.Now()

	convWeightsBytes, err := ser.SerializeCiphertext(encConvWeights)
	if err != nil {
		return fmt.Errorf("failed to serialize conv weights: %v", err)
	}

	convBiasBytes, err := ser.SerializeCiphertext(encConvBias)
	if err != nil {
		return fmt.Errorf("failed to serialize conv bias: %v", err)
	}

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
		ConvWeights:            convWeightsBytes,
		ConvBias:               convBiasBytes,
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
	d.enroll.ModelBytes = int64(len(convWeightsBytes) + len(convBiasBytes) + len(fc1BiasBytes) + len(fc2WeightsBytes) + len(fc2BiasBytes))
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
		req = nil
		d.rlk, d.rtks = nil, map[int]*mkrlwe.RotationKey{}
		debug.FreeOSMemory()
	}

	return err
}

func (d *DataOwner) StartServer(address string) (func(), error) {
	maxSize := 1024 * 1024 * 1024 * 8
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

func encryptConvWeights(mkParams mkckks.Parameters, encryptor *mkckks.Encryptor, kernels [][]float64, pk *mkrlwe.PublicKey, hp bool) *mkckks.Ciphertext {
	msg := mkckks.NewMessage(mkParams)
	encoded := encodeKernel(kernels)
	copy(msg.Value, encoded)
	return common.EncryptMsgHP(hp, encryptor, mkParams, msg, pk)
}

func encryptConvBias(mkParams mkckks.Parameters, encryptor *mkckks.Encryptor, bias []float64, pk *mkrlwe.PublicKey) *mkckks.Ciphertext {
	msg := mkckks.NewMessage(mkParams)
	encoded := encodeConvBias(bias)
	copy(msg.Value, encoded)
	return encryptor.EncryptMsgNew(msg, pk)
}

func encodeKernel(kernels [][]float64) []complex128 {
	if len(kernels) != 4 || len(kernels[0]) != 4 {
		panic("Expected 4 kernels, each with 4 values")
	}

	result := make([]complex128, 8192)

	A_values := make([]float64, 4)
	B_values := make([]float64, 4)
	C_values := make([]float64, 4)
	D_values := make([]float64, 4)

	for i := 0; i < 4; i++ {
		A_values[i] = kernels[i][0]
		B_values[i] = kernels[i][1]
		C_values[i] = kernels[i][2]
		D_values[i] = kernels[i][3]
	}

	positions := [][]float64{A_values, B_values, C_values, D_values}
	for pos, values := range positions {
		startIdx := pos * 1024
		for i := 0; i < 4; i++ {
			value := values[i]
			for j := 0; j < 196; j++ {
				result[startIdx+i*196+j] = complex(value, 0)
			}
		}
	}

	copy(result[4096:], result[:4096])
	return result
}

func encodeConvBias(biasValues []float64) []complex128 {
	if len(biasValues) != 4 {
		panic("Expected 4 bias values")
	}

	result := make([]complex128, 8192)

	for i, bias := range biasValues {
		startIdx := i * 196
		for j := 0; j < 196; j++ {
			result[j+startIdx] = complex(bias, 0)
		}
	}

	for i := 1; i < 8; i++ {
		copy(result[i*1024:(i+1)*1024], result[:1024])
	}

	return result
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
	d.timing.PartialDecryptionStats.AddSample(elapsed)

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

// EncodeKernel / EncodeConvBias (diagnostics) expose the conv slot layouts of EnrollModel.
func EncodeKernel(kernels [][]float64) []complex128 { return encodeKernel(kernels) }
func EncodeConvBias(bias []float64) []complex128    { return encodeConvBias(bias) }
