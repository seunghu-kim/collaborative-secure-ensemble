package dataowner

import (
	"context"
	"fmt"
	"net"
	"runtime"
	"sync"
	"time"

	"cnn/cifar10/go_inference/common"
	pb "cnn/cifar10/go_inference/proto"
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
	ownerID string
	// LeanMemory (CSP memory option --csp-memory lean): release the serialized base model as soon as it is sent.
	LeanMemory bool
	mkParams   mkckks.Parameters
	flooding   mkrlwe.FloodingConfig   // partial-decryption noise; legacy by default
	pkCache    encshare.PublicKeyCache // client public keys only (never zero encryptions)
	evaluator  *mkckks.Evaluator
	encryptor  *mkckks.Encryptor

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
	// ExactBiasScales (needs HighPrecEncode): encode the conv1 / conv2 / fc1 / fc2 bias at the exact rational
	// scale of the linear sum it is added to (common.ComputeExactScales: public profile and circuit only).
	HighPrecEncode  bool
	ExactBiasScales bool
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

func (d *DataOwner) ClearKeys() {
	d.mu.Lock()
	defer d.mu.Unlock()

	d.pk = nil
	d.rlk = nil
	d.rtks = nil
	d.encryptor = nil
	d.evaluator = nil
	runtime.GC()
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

	rotations := []int{16384, 256, 512, 768, 1024, 1280, 1536, 1792, 2048, 4096, 6144, 8192, 10240, 12288, 14336,
		64, 128, 32640, 32704, 3072, 1, 2, 4, 8, 16, 32, 32767}

	for _, rot := range rotations {
		rtk := kgen.GenRotationKey(rot, d.sk)
		d.rtks[rot] = rtk
	}

	d.timing.KeyGenStats.AddSample(time.Since(startTime))
	return nil
}

func (d *DataOwner) GetOwnerID() string {
	return d.ownerID
}

func (d *DataOwner) GetTiming() DataOwnerTiming {
	d.mu.RLock()
	defer d.mu.RUnlock()
	return d.timing
}

type DataOwnerServer struct {
	pb.UnimplementedDataOwnerServiceServer
	dataOwner *DataOwner
}

func (d *DataOwner) EnrollModel(modelParams *common.ModelParams) error {
	d.mu.Lock()
	defer d.mu.Unlock()

	encryptStart := time.Now()
	encryptor := mkckks.NewEncryptor(d.mkParams)

	var conv1WeightsEnc [6]*mkckks.Ciphertext
	encodedConv1Weights := encodeConv1Weight(modelParams.ConvParams.Conv1.Weight)
	for i := 0; i < 6; i++ {
		msg := mkckks.NewMessage(d.mkParams)
		for j := range encodedConv1Weights[i] {
			msg.Value[j] = complex(encodedConv1Weights[i][j], 0)
		}
		conv1WeightsEnc[i] = common.EncryptMsgHP(d.HighPrecEncode || common.HP("owner"), encryptor, d.mkParams, msg, d.pk)
	}

	common.Probe(d.ownerID + "/enroll_start")
	conv1BiasMsg := mkckks.NewMessage(d.mkParams)
	copy(conv1BiasMsg.Value, encodeConv1Bias(modelParams.ConvParams.Conv1.Bias))
	var es common.ExactScales
	if d.ExactBiasScales {
		if !d.HighPrecEncode {
			return fmt.Errorf("ExactBiasScales needs HighPrecEncode")
		}
		es = common.ComputeExactScales(d.mkParams, modelParams.ResParams != nil)
	}
	encBias := func(k int, msg *mkckks.Message) *mkckks.Ciphertext {
		if d.ExactBiasScales {
			return common.EncryptPtxtAt(encryptor, d.mkParams, common.EncodeMsgExact(d.mkParams, msg, es.T[k], es.Meta[k]), d.pk)
		}
		return common.EncryptMsgHP(d.HighPrecEncode || common.HP("owner"), encryptor, d.mkParams, msg, d.pk)
	}
	conv1BiasEnc := encBias(0, conv1BiasMsg)

	var conv2WeightsEnc [64]*mkckks.Ciphertext
	encodedConv2Weights := encodeConv2Weights(modelParams.ConvParams.Conv2.Weight)
	for i := 0; i < 64; i++ {
		msg := mkckks.NewMessage(d.mkParams)
		copy(msg.Value, encodedConv2Weights[i])
		conv2WeightsEnc[i] = common.EncryptMsgHP(d.HighPrecEncode || common.HP("owner"), encryptor, d.mkParams, msg, d.pk)
	}

	conv2BiasMsg := mkckks.NewMessage(d.mkParams)
	copy(conv2BiasMsg.Value, encodeConv2Bias(modelParams.ConvParams.Conv2.Bias))
	conv2BiasEnc := encBias(1, conv2BiasMsg)

	var fc1WeightsEnc [16]*mkckks.Ciphertext
	encodedFC1Weights := encodeFC1Weights(modelParams.ClassifierParams.FC1.Weight)
	for i := 0; i < 16; i++ {
		msg := mkckks.NewMessage(d.mkParams)
		copy(msg.Value, encodedFC1Weights[i])
		fc1WeightsEnc[i] = common.EncryptMsgHP(d.HighPrecEncode || common.HP("owner"), encryptor, d.mkParams, msg, d.pk)
	}

	fc1BiasMsg := mkckks.NewMessage(d.mkParams)
	copy(fc1BiasMsg.Value, encodeFC1Bias(modelParams.ClassifierParams.FC1.Bias))
	fc1BiasEnc := encBias(2, fc1BiasMsg)

	fc2WeightsMsg := mkckks.NewMessage(d.mkParams)
	copy(fc2WeightsMsg.Value, encodeFC2Weight(modelParams.ClassifierParams.FC2.Weight))
	fc2WeightsEnc := common.EncryptMsgHP(d.HighPrecEncode || common.HP("owner"), encryptor, d.mkParams, fc2WeightsMsg, d.pk)

	fc2BiasMsg := mkckks.NewMessage(d.mkParams)
	copy(fc2BiasMsg.Value, encodeFC2Bias(modelParams.ClassifierParams.FC2.Bias))
	fc2BiasEnc := encBias(3, fc2BiasMsg)

	common.Probe(d.ownerID + "/nn3_weights_encrypted")
	var resW, resB [][]byte // NN3Res: the residual ciphertexts are encrypted and sent after the base enrolment

	common.Probe(d.ownerID + "/res_weights_encrypted_serialized")
	d.timing.ModelEncryptionStats.AddSample(time.Since(encryptStart))
	tser := time.Now()

	conv1WeightsBytes := make([][]byte, 6)
	for i := 0; i < 6; i++ {
		bytes, err := ser.SerializeCiphertext(conv1WeightsEnc[i])
		if err != nil {
			return fmt.Errorf("failed to serialize Conv1 weight %d: %v", i, err)
		}
		conv1WeightsBytes[i] = bytes
		conv1WeightsEnc[i] = nil
	}

	conv1BiasBytes, err := ser.SerializeCiphertext(conv1BiasEnc)
	if err != nil {
		return fmt.Errorf("failed to serialize Conv1 bias: %v", err)
	}
	conv1BiasEnc = nil

	conv2WeightsBytes := make([][]byte, 64)
	for i := 0; i < 64; i++ {
		bytes, err := ser.SerializeCiphertext(conv2WeightsEnc[i])
		if err != nil {
			return fmt.Errorf("failed to serialize Conv2 weight %d: %v", i, err)
		}
		conv2WeightsBytes[i] = bytes
		conv2WeightsEnc[i] = nil
	}

	conv2BiasBytes, err := ser.SerializeCiphertext(conv2BiasEnc)
	if err != nil {
		return fmt.Errorf("failed to serialize Conv2 bias: %v", err)
	}
	conv2BiasEnc = nil

	fc1WeightsBytes := make([][]byte, 16)
	for i := 0; i < 16; i++ {
		bytes, err := ser.SerializeCiphertext(fc1WeightsEnc[i])
		if err != nil {
			return fmt.Errorf("failed to serialize FC1 weight %d: %v", i, err)
		}
		fc1WeightsBytes[i] = bytes
		fc1WeightsEnc[i] = nil
	}

	fc1BiasBytes, err := ser.SerializeCiphertext(fc1BiasEnc)
	if err != nil {
		return fmt.Errorf("failed to serialize FC1 bias: %v", err)
	}
	fc1BiasEnc = nil

	fc2WeightsBytes, err := ser.SerializeCiphertext(fc2WeightsEnc)
	if err != nil {
		return fmt.Errorf("failed to serialize FC2 weights: %v", err)
	}
	fc2WeightsEnc = nil

	fc2BiasBytes, err := ser.SerializeCiphertext(fc2BiasEnc)
	if err != nil {
		return fmt.Errorf("failed to serialize FC2 bias: %v", err)
	}
	fc2BiasEnc = nil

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
		OwnerId:            d.ownerID,
		Conv1Weights:       conv1WeightsBytes,
		Conv1Bias:          conv1BiasBytes,
		Conv2Weights:       conv2WeightsBytes, // NN3Res: residual ciphertexts follow in continuation messages
		Conv2Bias:          conv2BiasBytes,
		Fc1Weights:         fc1WeightsBytes,
		Fc1Bias:            fc1BiasBytes,
		Fc2Weights:         fc2WeightsBytes,
		Fc2Bias:            fc2BiasBytes,
		PublicKey:          pkBytes,
		RelinearizationKey: rlkBytes,
		RotationKeys:       allRtkBytes,
		RequestStartTime:   time.Now().UnixNano(),
	}
	d.enroll.SerializeMs = measure.Ms(time.Since(tser))
	d.enroll.ReqBytes = int64(proto.Size(req))
	for _, g := range [][][]byte{conv1WeightsBytes, conv2WeightsBytes, fc1WeightsBytes, resW, resB,
		{conv1BiasBytes, conv2BiasBytes, fc1BiasBytes, fc2WeightsBytes, fc2BiasBytes}} {
		for _, b := range g {
			d.enroll.ModelBytes += int64(len(b))
		}
	}
	d.enroll.KeyBytes = int64(len(pkBytes) + len(rlkBytes))
	for _, b := range allRtkBytes {
		d.enroll.KeyBytes += int64(len(b))
	}
	common.Probe(d.ownerID + "/model_and_keys_serialized")
	trpc := time.Now()
	// gRPC frames carry a uint32 length (4 GiB). Large profiles: send the rotation keys in further
	// messages (the CSP appends them to this owner's keys); the content is unchanged.
	const maxMsg = 3 << 30
	var rest [][]byte
	if d.enroll.ReqBytes > maxMsg {
		rest, req.RotationKeys = req.RotationKeys, nil
	}
	_, err = d.cspClient.EnrollModel(context.Background(), req)
	common.Probe(d.ownerID + "/base_enrolment_sent")
	if d.LeanMemory { // the serialized base model is no longer needed
		req.Conv1Weights, req.Conv1Bias, req.Conv2Weights, req.Conv2Bias = nil, nil, nil, nil
		req.Fc1Weights, req.Fc1Bias, req.Fc2Weights, req.Fc2Bias = nil, nil, nil, nil
		conv1WeightsBytes, conv2WeightsBytes, fc1WeightsBytes = nil, nil, nil
		conv1BiasBytes, conv2BiasBytes, fc1BiasBytes, fc2WeightsBytes, fc2BiasBytes = nil, nil, nil, nil, nil
	}
	// NN3Res: the residual-block ciphertexts (conv_a 128, conv_b 128, bias a, bias b; ~4.6 GB at N16-R24A) are
	// encrypted, serialized and sent in messages of ~512 MiB as they are produced (the whole model exceeds the gRPC
	// 4 GiB frame, and the owner never holds the whole residual block). Encryption time is part of EnrollRPCMs here.
	if modelParams.ResParams != nil && err == nil {
		var chunk [][]byte
		size := 0
		flush := func() error {
			if len(chunk) == 0 {
				return nil
			}
			creq := &pb.EnrollModelRequest{OwnerId: d.ownerID, Conv2Weights: chunk, RequestStartTime: time.Now().UnixNano()}
			d.enroll.ReqBytes += int64(proto.Size(creq))
			_, e := d.cspClient.EnrollModel(context.Background(), creq)
			d.enroll.ExtraRPCs++
			chunk, size = nil, 0
			return e
		}
		err = d.encryptRes(modelParams.ResParams, encryptor, func(by []byte) error {
			d.enroll.ModelBytes += int64(len(by))
			chunk = append(chunk, by)
			size += len(by)
			if size >= 512<<20 {
				return flush()
			}
			return nil
		})
		if err == nil {
			err = flush()
		}
	}
	common.Probe(d.ownerID + "/residual_sent")
	for len(rest) > 0 && err == nil {
		var chunk [][]byte
		size := 0
		for len(rest) > 0 && (len(chunk) == 0 || size+len(rest[0]) < 1<<30) {
			size += len(rest[0])
			chunk, rest = append(chunk, rest[0]), rest[1:]
		}
		_, err = d.cspClient.EnrollModel(context.Background(), &pb.EnrollModelRequest{OwnerId: d.ownerID,
			RotationKeys: chunk, RequestStartTime: time.Now().UnixNano()})
		d.enroll.ExtraRPCs++
	}
	d.enroll.EnrollRPCMs = measure.Ms(time.Since(trpc))
	req = nil

	runtime.GC()
	common.Probe(d.ownerID + "/enrolment_done")

	return err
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

////////////////////////////////////////////////////////////////////////
///////////////////////////// Conv1 Encoding ////////////////////////////
////////////////////////////////////////////////////////////////////////

func encodeConv1Weight(weights [][][][]float64) [][]float64 {
	encodings := make([][]float64, 6)
	for i := range encodings {
		encodings[i] = make([]float64, 32768)
	}

	for in := 0; in < 3; in++ {
		for h := 0; h < 2; h++ {
			encIdx := in*2 + h
			pos := 0
			for w := 0; w < 2; w++ {
				for out := 0; out < 64; out++ {
					val := weights[out][in][h][w]
					for j := 0; j < 256; j++ {
						encodings[encIdx][pos] = val
						pos++
					}
				}
			}
		}
	}
	return encodings
}

func encodeConv1Bias(bias []float64) []complex128 {
	result := make([]complex128, 32768)
	pos := 0

	for k := 0; k < 2; k++ {
		for i := 0; i < 64; i++ {
			biasVal := bias[i]
			for j := 0; j < 256; j++ {
				result[pos] = complex(biasVal, 0)
				pos++
			}
		}
	}
	return result
}

// //////////////////////////////////////////////////////////////////////
// /////////////////////////// Conv2 Encoding ////////////////////////////
// //////////////////////////////////////////////////////////////////////

func encodeConv2Weights(weights [][][][]float64) [][]complex128 {
	if len(weights) != 128 || len(weights[0]) != 64 || len(weights[0][0]) != 2 || len(weights[0][0][0]) != 2 {
		panic(fmt.Sprintf("Conv2: Expected weight shape (128,64,2,2), got (%d,%d,%d,%d)",
			len(weights), len(weights[0]), len(weights[0][0]), len(weights[0][0][0])))
	}

	encodings := make([][]complex128, 64)

	for patternIdx := 0; patternIdx < 64; patternIdx++ {
		encoding := make([]complex128, 32768)
		pos := 0
		for outCh := 1; outCh <= 128; outCh++ {
			inCh := ((outCh - 1 + patternIdx) % 64) + 1

			for h := 0; h < 2; h++ {
				for w := 0; w < 2; w++ {
					value := weights[outCh-1][inCh-1][h][w]
					for i := 0; i < 64; i++ {
						encoding[pos+i] = complex(value, 0)
					}
					pos += 64
				}
			}
		}

		if pos != 32768 {
			panic(fmt.Sprintf("Invalid encoding length for pattern %d: got %d, expected 32768", patternIdx, pos))
		}

		groupIdx := patternIdx / 8
		rotation := -(groupIdx * 8 * 256)
		encodings[patternIdx] = rotateVector(encoding, rotation)
	}

	if len(encodings) != 64 {
		panic(fmt.Sprintf("Invalid number of encodings: got %d, expected 64", len(encodings)))
	}

	return encodings
}

func encodeConv2Bias(bias []float64) []complex128 {
	result := make([]complex128, 32768)

	for i := 0; i < 128; i++ {
		biasVal := bias[i]
		startIdx := i * 256
		for j := 0; j < 256; j++ {
			result[startIdx+j] = complex(biasVal, 0)
		}
	}
	return result
}

// //////////////////////////////////////////////////////////////////////
// /////////////////////////// FC1 Encoding //////////////////////////////
// //////////////////////////////////////////////////////////////////////
func encodeFC1Weights(weights [][]float64) [][]complex128 {
	if len(weights) != 64 || len(weights[0]) != 8192 {
		panic("Expected weights dimension: 64x8192")
	}

	encodings := make([][]complex128, 16)
	for i := range encodings {
		encodings[i] = make([]complex128, 32768)
	}

	for shift := 0; shift < 16; shift++ {
		pos := 0

		for block := 0; block < 8; block++ {
			blockStartCol := (block*1024 + shift*64) % 8192

			for patternIdx := 0; patternIdx < 16; patternIdx++ {

				startRow := (patternIdx * 4) % 64
				colOffset := (patternIdx * 64) % 8192
				startCol := (blockStartCol + colOffset) % 8192

				for row := startRow; row < startRow+4; row++ {

					for colIdx := 0; colIdx < 64; colIdx++ {
						col := (startCol + colIdx) % 8192
						encodings[shift][pos] = complex(weights[row][col], 0)
						pos++
					}
				}
			}
		}
		groupIdx := shift / 4
		rotation := -(groupIdx * 256 * 4)

		encodings[shift] = rotateVector(encodings[shift], rotation)
	}

	return encodings
}

func encodeFC1Bias(bias []float64) []complex128 {
	if len(bias) != 64 {
		panic(fmt.Sprintf("Incorrect bias length: %d", len(bias)))
	}

	pattern := make([]complex128, 4096)
	for i, b := range bias {
		for j := 0; j < 64; j++ {
			pattern[i*64+j] = complex(b, 0)
		}
	}

	result := make([]complex128, 32768)
	for i := 0; i < 8; i++ {
		copy(result[i*4096:(i+1)*4096], pattern)
	}

	return result
}

// //////////////////////////////////////////////////////////////////////
// /////////////////////////// FC2 Encoding //////////////////////////////
// //////////////////////////////////////////////////////////////////////
func encodeFC2Weight(weights [][]float64) []complex128 {
	if len(weights) != 10 || len(weights[0]) != 64 {
		panic("FC2: Expected weight shape (10, 64)")
	}
	result := make([]complex128, 32768)
	pos := 0

	for blockIdx := 0; blockIdx < 5; blockIdx++ {
		row1 := blockIdx * 2
		row2 := row1 + 1

		for col := 0; col < 64; col++ {
			result[pos] = complex(weights[row1][col], 0)
			result[pos+1] = complex(weights[row2][col], 0)
			pos += 64
		}
	}

	return result
}

func encodeFC2Bias(bias []float64) []complex128 {
	if len(bias) != 10 {
		panic(fmt.Sprintf("Incorrect bias length: %d", len(bias)))
	}

	result := make([]complex128, 32768)

	for i := 0; i < 10; i += 2 {
		blockStart := (i / 2) * 4096

		result[blockStart] = complex(bias[i], 0)
		result[blockStart+1] = complex(bias[i+1], 0)
	}

	return result
}

// ////////////////////////////////////////////////////////////////
// /////////////////////////// Utility ////////////////////////////
// ////////////////////////////////////////////////////////////////
func rotateVector(vec []complex128, rotation int) []complex128 {
	n := len(vec)
	result := make([]complex128, n)

	rotation = -rotation

	rotation = rotation % n
	if rotation < 0 {
		rotation = n + rotation
	}

	for i := 0; i < n; i++ {
		newPos := (i + rotation) % n
		result[newPos] = vec[i]
	}

	return result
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

// PlainModel holds the slot vectors that EnrollModel encrypts (diagnostics only).
type PlainModel struct {
	Conv1W [6][]complex128
	Conv1B []complex128
	Conv2W [64][]complex128
	Conv2B []complex128
	FC1W   [16][]complex128
	FC1B   []complex128
	FC2W   []complex128
	FC2B   []complex128
	ResW   [][]complex128 // NN3Res: 128 conv_a then 128 conv_b diagonal encodings (nil for NN3)
	ResAB  []complex128
	ResBB  []complex128
}

// PlainEncodings returns the exact messages EnrollModel encodes and encrypts, with the same
// layout functions (parameter pilots that need the plaintext reference of the CSP circuit).
func PlainEncodings(m *common.ModelParams) *PlainModel {
	p := &PlainModel{}
	c1 := encodeConv1Weight(m.ConvParams.Conv1.Weight)
	for i := 0; i < 6; i++ {
		p.Conv1W[i] = make([]complex128, len(c1[i]))
		for j, v := range c1[i] {
			p.Conv1W[i][j] = complex(v, 0)
		}
	}
	p.Conv1B = encodeConv1Bias(m.ConvParams.Conv1.Bias)
	c2 := encodeConv2Weights(m.ConvParams.Conv2.Weight)
	copy(p.Conv2W[:], c2)
	p.Conv2B = encodeConv2Bias(m.ConvParams.Conv2.Bias)
	f1 := encodeFC1Weights(m.ClassifierParams.FC1.Weight)
	copy(p.FC1W[:], f1)
	p.FC1B = encodeFC1Bias(m.ClassifierParams.FC1.Bias)
	p.FC2W = encodeFC2Weight(m.ClassifierParams.FC2.Weight)
	p.FC2B = encodeFC2Bias(m.ClassifierParams.FC2.Bias)
	if m.ResParams != nil {
		p.ResW = append(encodeRes1x1Weights(m.ResParams.ConvA.Weight), encodeRes1x1Weights(m.ResParams.ConvB.Weight)...)
		p.ResAB = encodeResBias(m.ResParams.ConvA.Bias)
		p.ResBB = encodeResBias(m.ResParams.ConvB.Bias)
	}
	return p
}

// DiagEncryptBiasesAtScales (diagnostics only): the conv1, conv2, fc1 and fc2 biases with the slot layout
// of EnrollModel, each encoded at the given scale (EncodeMsgNewScale; EncryptMsgNewScale would encode at
// the default scale) and encrypted under the owner key at the top level. Call before ClearKeys.
func (d *DataOwner) DiagEncryptBiasesAtScales(m *common.ModelParams, scales [4]float64) [4]*mkckks.Ciphertext {
	d.mu.Lock()
	defer d.mu.Unlock()
	p := PlainEncodings(m)
	var out [4]*mkckks.Ciphertext
	for k, v := range [][]complex128{p.Conv1B, p.Conv2B, p.FC1B, p.FC2B} {
		msg := mkckks.NewMessage(d.mkParams)
		copy(msg.Value, v)
		pt := common.EncodeMsgHP(d.HighPrecEncode || common.HP("owner"), d.encryptor, d.mkParams, msg, scales[k])
		idset := mkrlwe.NewIDSet()
		idset.Add(d.pk.ID)
		ct := mkckks.NewCiphertext(d.mkParams, idset, d.mkParams.MaxLevel(), scales[k])
		d.encryptor.EncryptPtxt(pt, d.pk, ct)
		out[k] = ct
	}
	return out
}

// ------------------------------------------------------------------------------------------------------ NN3Res
// encodeRes1x1Weights: channel-diagonal encodings of a 1x1 conv 128->128 for the slot layout after conv2
// (channel c in slots [256c, 256c+256), 64 positions x 4 copies). Diagonal k (k = 8g + b, b < 8, g < 16): slot block
// c' holds W[c'][(c'+k) mod 128]; the CSP computes sum_k D_k * rot_{256k}(x) as
// sum_g rot_{2048g}( sum_b rot_{-2048g}(D_{8g+b}) * rot_{256b}(x) ), so the owner pre-rotates D_k by -2048g
// (rotateVector(v, r) = left rotation by r, as encodeConv2Weights).
func encodeRes1x1Weights(weights [][][][]float64) [][]complex128 {
	if len(weights) != 128 || len(weights[0]) != 128 || len(weights[0][0]) != 1 || len(weights[0][0][0]) != 1 {
		panic(fmt.Sprintf("Res 1x1: expected weight shape (128,128,1,1), got (%d,%d,%d,%d)",
			len(weights), len(weights[0]), len(weights[0][0]), len(weights[0][0][0])))
	}
	out := make([][]complex128, 128)
	for k := 0; k < 128; k++ {
		d := make([]complex128, 32768)
		for c := 0; c < 128; c++ {
			v := complex(weights[c][(c+k)%128][0][0], 0)
			for j := 0; j < 256; j++ {
				d[c*256+j] = v
			}
		}
		out[k] = rotateVector(d, -2048*(k/8))
	}
	return out
}

func encodeResBias(bias []float64) []complex128 {
	if len(bias) != 128 {
		panic(fmt.Sprintf("Res 1x1: expected 128 biases, got %d", len(bias)))
	}
	return encodeConv2Bias(bias) // same layout: block c filled with bias[c]
}

// encryptRes encrypts the residual block and hands each serialized ciphertext to emit. The diagonal weights are
// encoded at Delta and encrypted directly at the level at which they are used (conv_a: the square2 level, conv_b:
// the level of the residual square), since a ciphertext-ciphertext product is evaluated at the lower of the two
// levels; the scale is unchanged. Biases at the exact conv_a / conv_b output scales when ExactBiasScales.
func (d *DataOwner) encryptRes(rp *common.ResParams, encryptor *mkckks.Encryptor, emit func([]byte) error) error {
	es := common.ComputeExactScales(d.mkParams, true) // levels (and exact bias scales when ExactBiasScales)
	for k, cv := range []common.Conv2Params{rp.ConvA, rp.ConvB} {
		for _, v := range encodeRes1x1Weights(cv.Weight) {
			msg := mkckks.NewMessage(d.mkParams)
			copy(msg.Value, v)
			pt := common.EncodeMsgHP(d.HighPrecEncode || common.HP("owner"), encryptor, d.mkParams, msg, d.mkParams.Scale())
			idset := mkrlwe.NewIDSet()
			idset.Add(d.pk.ID)
			ct := mkckks.NewCiphertext(d.mkParams, idset, es.ResInLevel[k], pt.Scale) // encrypted at the level of use
			encryptor.EncryptPtxt(pt, d.pk, ct)
			by, e := ser.SerializeCiphertext(ct)
			if e != nil {
				return e
			}
			if e := emit(by); e != nil {
				return e
			}
		}
	}
	for k, cv := range []common.Conv2Params{rp.ConvA, rp.ConvB} {
		msg := mkckks.NewMessage(d.mkParams)
		copy(msg.Value, encodeResBias(cv.Bias))
		var ct *mkckks.Ciphertext
		if d.ExactBiasScales {
			ct = common.EncryptPtxtAt(encryptor, d.mkParams, common.EncodeMsgExact(d.mkParams, msg, es.ResT[k], es.ResMeta[k]), d.pk)
		} else {
			ct = common.EncryptMsgHP(d.HighPrecEncode || common.HP("owner"), encryptor, d.mkParams, msg, d.pk)
		}
		by, e := ser.SerializeCiphertext(ct)
		if e != nil {
			return e
		}
		if e := emit(by); e != nil {
			return e
		}
	}
	return nil
}
