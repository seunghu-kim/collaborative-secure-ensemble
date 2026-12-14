package client

import (
	"context"
	"encoding/csv"
	"fmt"
	"os"
	"runtime"
	"runtime/debug"
	"strconv"
	"sync"
	"time"

	"cnn/cifar10/go_inference/common"
	pb "cnn/cifar10/go_inference/proto"
	"secure-ensemble/pkg/measure"
	ser "secure-ensemble/pkg/serialization"

	"github.com/seunghu-kim/snu-mghe/mkckks"
	"github.com/seunghu-kim/snu-mghe/mkrlwe"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/protobuf/proto"
)

type ClientTiming struct {
	KeyGenStats          common.TimingStats
	DataEncryptionStats  common.TimingStats
	DecryptionStats      common.TimingStats
	TotalDecryptionStats common.TimingStats
}

type Client struct {
	clientID  string
	mkParams  mkckks.Parameters
	evaluator *mkckks.Evaluator
	encryptor *mkckks.Encryptor
	decryptor *mkckks.Decryptor

	sk   *mkrlwe.SecretKey
	pk   *mkrlwe.PublicKey
	rlk  *mkrlwe.RelinearizationKey
	rtks map[int]*mkrlwe.RotationKey

	cspClient pb.CSPServiceClient
	mu        sync.RWMutex
	timing    ClientTiming

	// SendKeysPerQuery = true (default, legacy) sends pk/rlk/rotation keys with
	// every request; RegisterKeys switches to one-time key registration.
	SendKeysPerQuery bool
	last             measure.ClientTrace

	// ReuseEncryptedInput (diagnostics only): a request whose input equals the previous one resends the
	// previous input ciphertexts (serialized) instead of encrypting again, so two CSP variants see the
	// same encrypted input.
	ReuseEncryptedInput bool
	// Numerics options of the measurement runner. HighPrecEncode: encode the input with the 256-bit encoder.
	// ExactOutScale (needs HighPrecEncode): compute the exact output scale from the public profile and circuit
	// (common.ComputeExactScales), check the received level and float64 metadata, and decode in 256-bit at it.
	HighPrecEncode bool
	ExactOutScale  bool
	// Res: the owners' models are NN3Res (the exact output scale and level are those of the NN3Res circuit).
	Res   bool
	exact *common.ExactScales
	// ReleaseEvalKeys (runner memory option, setup key mode only): drop the client's own relinearization and
	// rotation keys after RegisterKeys sent them to the CSP (they are not used again).
	ReleaseEvalKeys bool
	keysReleased    bool
	lastInput       []float64
	lastInputBytes  [][]byte
}

// LastTrace returns the client-side measurements of the most recent query.
func (c *Client) LastTrace() measure.ClientTrace {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.last
}

func (c *Client) serializeKeys() (pk, rlk []byte, rtks [][]byte, n int64, err error) {
	if pk, err = ser.SerializePublicKey(c.pk); err != nil {
		return
	}
	if rlk, err = ser.SerializeRelinearizationKey(c.rlk); err != nil {
		return
	}
	n = int64(len(pk) + len(rlk))
	for _, rtk := range c.rtks {
		b, e := ser.SerializeRotationKey(rtk)
		if e != nil {
			err = e
			return
		}
		rtks = append(rtks, b)
		n += int64(len(b))
	}
	return
}

// RegisterKeys sends the client's evaluation keys once (a request without
// input) and stops sending them with each query. It returns the one-time cost.
func (c *Client) RegisterKeys() (measure.ClientSetup, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	pk, rlk, rtks, n, err := c.serializeKeys()
	if err != nil {
		return measure.ClientSetup{}, err
	}
	// Large profiles (e.g. N16-R24A, 4.7 GB of client evaluation keys): a key registration above 3 GiB would exceed
	// the gRPC 4 GiB frame, so the rotation keys are sent in further messages below 1 GiB each (first message: pk,
	// rlk and the first rotation keys; then rotation keys only). Smaller registrations are one message, as before.
	first, rest := rtks, [][]byte(nil)
	size := len(pk) + len(rlk)
	total := size
	for _, b := range rtks {
		total += len(b)
	}
	if total > 3<<30 {
		for i, b := range rtks {
			if i > 0 && size+len(b) >= 1<<30 {
				first, rest = rtks[:i], rtks[i:]
				break
			}
			size += len(b)
		}
	}
	req := &pb.InferenceRequest{ClientId: c.clientID, PublicKey: pk, RelinearizationKey: rlk, RotationKeys: first,
		RequestStartTime: time.Now().UnixNano()}
	st := measure.ClientSetup{ReqBytes: int64(proto.Size(req)), KeyBytes: n, KeyMode: "setup"}
	t := time.Now()
	if _, err := c.cspClient.RequestInference(context.Background(), req); err != nil {
		return st, fmt.Errorf("key registration failed: %v", err)
	}
	for len(rest) > 0 {
		var chunk [][]byte
		size = 0
		for len(rest) > 0 && (len(chunk) == 0 || size+len(rest[0]) < 1<<30) {
			size += len(rest[0])
			chunk, rest = append(chunk, rest[0]), rest[1:]
		}
		creq := &pb.InferenceRequest{ClientId: c.clientID, RotationKeys: chunk, RequestStartTime: time.Now().UnixNano()}
		st.ReqBytes += int64(proto.Size(creq))
		if _, err := c.cspClient.RequestInference(context.Background(), creq); err != nil {
			return st, fmt.Errorf("key registration (rotation-key continuation) failed: %v", err)
		}
	}
	st.RegisterMs = measure.Ms(time.Since(t))
	c.SendKeysPerQuery = false
	if c.ReleaseEvalKeys {
		req, pk, rlk, rtks = nil, nil, nil, nil
		c.rlk, c.rtks, c.keysReleased = nil, map[int]*mkrlwe.RotationKey{}, true
		debug.FreeOSMemory()
	}
	return st, nil
}

func (c *Client) GetTiming() ClientTiming {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.timing
}

func NewClient(clientID string, params mkckks.Parameters, cspAddr string) (*Client, error) {
	maxSize := 1024 * 1024 * 1024 * 4
	opts := []grpc.DialOption{
		grpc.WithTransportCredentials(insecure.NewCredentials()),
		grpc.WithDefaultCallOptions(
			grpc.MaxCallRecvMsgSize(maxSize),
			grpc.MaxCallSendMsgSize(maxSize),
		),
	}
	conn, err := grpc.Dial(cspAddr, opts...)
	if err != nil {
		return nil, fmt.Errorf("failed to connect to CSP: %v", err)
	}

	return &Client{
		clientID:  clientID,
		mkParams:  params,
		evaluator: mkckks.NewEvaluator(params),
		encryptor: mkckks.NewEncryptor(params),
		decryptor: mkckks.NewDecryptor(params),
		cspClient: pb.NewCSPServiceClient(conn),
		rtks:      make(map[int]*mkrlwe.RotationKey),

		SendKeysPerQuery: true,
	}, nil
}

func (c *Client) GenerateKeys() error {
	c.mu.Lock()
	defer c.mu.Unlock()

	startTime := time.Now()
	kgen := mkckks.NewKeyGenerator(c.mkParams)
	c.sk, c.pk = kgen.GenKeyPair(c.clientID)
	c.rlk = kgen.GenRelinearizationKey(c.sk)

	rotations := []int{16384, 256, 512, 768, 1024, 1280, 1536, 1792, 2048, 4096, 6144, 8192, 10240, 12288, 14336,
		64, 128, 32640, 32704, 3072, 1, 2, 4, 8, 16, 32, 32767}

	for _, rot := range rotations {
		rtk := kgen.GenRotationKey(rot, c.sk)
		c.rtks[rot] = rtk
	}

	c.timing.KeyGenStats.AddSample(time.Since(startTime))
	return nil
}

func (c *Client) LoadTestData(index int) ([]float64, int, error) {
	file, err := os.Open("../data/cifar10_test.csv")
	if err != nil {
		return nil, 0, fmt.Errorf("failed to open test data: %v", err)
	}
	defer file.Close()

	reader := csv.NewReader(file)
	if _, err := reader.Read(); err != nil {
		return nil, 0, fmt.Errorf("failed to skip header: %v", err)
	}

	for i := 0; i < index; i++ {
		if _, err := reader.Read(); err != nil {
			return nil, 0, fmt.Errorf("failed to skip to sample %d: %v", index, err)
		}
	}

	record, err := reader.Read()
	if err != nil {
		return nil, 0, fmt.Errorf("failed to read sample: %v", err)
	}

	label, err := strconv.Atoi(record[len(record)-1])
	if err != nil {
		return nil, 0, fmt.Errorf("failed to parse label: %v", err)
	}

	image := [3][32][32]float64{}
	idx := 0
	for c := 0; c < 3; c++ {
		for i := 0; i < 32; i++ {
			for j := 0; j < 32; j++ {
				val, err := strconv.ParseFloat(record[idx], 64)
				if err != nil {
					return nil, 0, fmt.Errorf("failed to parse pixel value: %v", err)
				}
				image[c][i][j] = val
				idx++
			}
		}
	}

	encodedImage := encodeImage(image) // Using existing cifar10 encoding function

	flattenedImage := make([]float64, 0)
	for _, vec := range encodedImage {
		flattenedImage = append(flattenedImage, vec...)
	}

	return flattenedImage, label, nil
}

func (c *Client) RequestInference(input []float64) ([]float64, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	tAll := time.Now()
	var tr measure.ClientTrace

	reuse := c.ReuseEncryptedInput && c.lastInputBytes != nil && sameInput(c.lastInput, input)
	encryptStart := time.Now()
	var encInput [6]*mkckks.Ciphertext
	if !reuse {
		var err error
		encInput, err = c.encryptInput(input)
		if err != nil {
			return nil, fmt.Errorf("failed to encrypt input: %v", err)
		}
	}
	c.timing.DataEncryptionStats.AddSample(time.Since(encryptStart))
	tr.EncodeEncryptMs = measure.Ms(time.Since(encryptStart))

	ts := time.Now()
	req := &pb.InferenceRequest{ClientId: c.clientID}
	if c.SendKeysPerQuery && c.keysReleased {
		return nil, fmt.Errorf("evaluation keys were released after registration; cannot send them per query")
	}
	if c.SendKeysPerQuery {
		pkBytes, rlkBytes, allRtkBytes, n, err := c.serializeKeys()
		if err != nil {
			return nil, fmt.Errorf("failed to serialize keys: %v", err)
		}
		req.PublicKey, req.RelinearizationKey, req.RotationKeys = pkBytes, rlkBytes, allRtkBytes
		tr.ReqKeyBytes = n
	}

	encInputBytes := make([][]byte, 6)
	for i := 0; i < 6; i++ {
		if reuse {
			encInputBytes[i] = c.lastInputBytes[i]
			tr.ReqInputBytes += int64(len(encInputBytes[i]))
			continue
		}
		bytes, err := ser.SerializeCiphertext(encInput[i])
		if err != nil {
			return nil, fmt.Errorf("failed to serialize encrypted input: %v", err)
		}
		encInputBytes[i] = bytes
		tr.ReqInputBytes += int64(len(bytes))
		encInput[i] = nil
	}
	if c.ReuseEncryptedInput && !reuse {
		c.lastInput, c.lastInputBytes = append([]float64(nil), input...), encInputBytes
	}
	runtime.GC()
	req.EncryptedInput = encInputBytes
	req.RequestStartTime = time.Now().UnixNano()
	tr.SerializeMs = measure.Ms(time.Since(ts))
	tr.ReqBytes = int64(proto.Size(req))

	tr0 := time.Now()
	resp, err := c.cspClient.RequestInference(context.Background(), req)
	if err != nil {
		return nil, fmt.Errorf("inference request failed: %v", err)
	}
	tr.RPCWallMs = measure.Ms(time.Since(tr0))
	tr.RespBytes = int64(proto.Size(resp))

	decryptStart := time.Now()
	c.timing.TotalDecryptionStats.AddSample(time.Duration(decryptStart.UnixNano() - resp.DecryptionProtocolStartTime))

	encResult, err := ser.DeserializeCiphertext(resp.EncryptedResult, c.mkParams)
	if err != nil {
		return nil, fmt.Errorf("failed to deserialize result: %v", err)
	}
	tr.DeserializeMs = measure.Ms(time.Since(decryptStart))
	tr.OutLevel, tr.OutLogScale = encResult.Level(), measure.LogScale(encResult)

	td := time.Now()
	skSet := mkrlwe.NewSecretKeySet()
	skSet.AddSecretKey(c.sk)
	scores := make([]float64, 10)
	if c.ExactOutScale {
		if !c.HighPrecEncode {
			return nil, fmt.Errorf("ExactOutScale needs HighPrecEncode")
		}
		if c.exact == nil {
			es := common.ComputeExactScales(c.mkParams, c.Res)
			c.exact = &es
		}
		if encResult.Level() != c.exact.OutLevel || encResult.Scale != c.exact.Meta[3] {
			return nil, fmt.Errorf("exact output scale: received level %d scale %.17g, expected level %d metadata %.17g",
				encResult.Level(), encResult.Scale, c.exact.OutLevel, c.exact.Meta[3])
		}
		vals := common.DecodeExact(c.mkParams, c.decryptor.DecryptToPtxt(encResult, skSet), encResult.Level(), encResult.Scale, c.exact.T[3])
		for i := 0; i < 5; i++ {
			scores[i*2] = vals[i*4096]
			scores[i*2+1] = vals[i*4096+1]
		}
	} else {
		result := c.decryptor.Decrypt(encResult, skSet)
		for i := 0; i < 5; i++ {
			scores[i*2] = real(result.Value[i*4096])
			scores[i*2+1] = real(result.Value[i*4096+1])
		}
	}
	c.timing.DecryptionStats.AddSample(time.Since(decryptStart))

	encResult = nil
	skSet = nil
	tr.DecryptMs = measure.Ms(time.Since(td))
	tr.TotalMs = measure.Ms(time.Since(tAll))
	c.last = tr
	runtime.GC()

	return scores, nil
}

// EncodeInput maps a normalised CHW image (3*32*32 values, channel-major as in
// the query file and in <ds>_test.csv) to the packed input of RequestInference;
// it is exactly what LoadTestData does after parsing a CSV row.
func EncodeInput(chw []float64) ([]float64, error) {
	if len(chw) != 3*32*32 {
		return nil, fmt.Errorf("expected 3072 values, got %d", len(chw))
	}
	image := [3][32][32]float64{}
	idx := 0
	for ch := 0; ch < 3; ch++ {
		for i := 0; i < 32; i++ {
			for j := 0; j < 32; j++ {
				image[ch][i][j] = chw[idx]
				idx++
			}
		}
	}
	flat := make([]float64, 0)
	for _, vec := range encodeImage(image) {
		flat = append(flat, vec...)
	}
	return flat, nil
}

func (c *Client) encryptInput(input []float64) ([6]*mkckks.Ciphertext, error) {
	var encryptedInput [6]*mkckks.Ciphertext

	for i := 0; i < 6; i++ {
		msg := mkckks.NewMessage(c.mkParams)
		start := i * len(input) / 6
		end := (i + 1) * len(input) / 6

		for j, val := range input[start:end] {
			msg.Value[j] = complex(val, 0)
		}

		encryptedInput[i] = common.EncryptMsgHP(c.HighPrecEncode || common.HP("input"), c.encryptor, c.mkParams, msg, c.pk)
	}

	return encryptedInput, nil
}

////////////////////////////////////////////////////////////////////////
///////////////////////////// Image Encoding ////////////////////////////
////////////////////////////////////////////////////////////////////////

func createVectorsFromImage(image [32][32]float64) [][]float64 {
	vectors := make([][]float64, 16)
	for i := range vectors {
		vectors[i] = make([]float64, 64)
	}

	vectorIdx := 0
	for startRow := 0; startRow < 4; startRow++ {
		for startCol := 0; startCol < 4; startCol++ {
			vec := vectors[vectorIdx]
			idx := 0
			for i := 0; i < 32; i += 4 {
				for j := 0; j < 32; j += 4 {
					vec[idx] = image[(startRow+i)%32][(startCol+j)%32]
					idx++
				}
			}
			vectorIdx++
		}
	}
	return vectors
}

func encodeChannel(vectors [][]float64) [][]float64 {
	enc1FirstHalf := make([]float64, 0)
	enc1SecondHalf := make([]float64, 0)
	enc2FirstHalf := make([]float64, 0)
	enc2SecondHalf := make([]float64, 0)

	firstGroup := []int{0, 2, 8, 10}   // Vec1,Vec3,Vec9,Vec11
	secondGroup := []int{1, 3, 9, 11}  // Vec2,Vec4,Vec10,Vec12
	thirdGroup := []int{4, 6, 12, 14}  // Vec5,Vec7,Vec13,Vec15
	fourthGroup := []int{5, 7, 13, 15} // Vec6,Vec8,Vec14,Vec16

	for i := 0; i < 64; i++ {
		for _, idx := range firstGroup {
			enc1FirstHalf = append(enc1FirstHalf, vectors[idx]...)
		}
		for _, idx := range secondGroup {
			enc1SecondHalf = append(enc1SecondHalf, vectors[idx]...)
		}
		for _, idx := range thirdGroup {
			enc2FirstHalf = append(enc2FirstHalf, vectors[idx]...)
		}
		for _, idx := range fourthGroup {
			enc2SecondHalf = append(enc2SecondHalf, vectors[idx]...)
		}
	}

	encoding1 := append(enc1FirstHalf, enc1SecondHalf...)
	encoding2 := append(enc2FirstHalf, enc2SecondHalf...)

	return [][]float64{encoding1, encoding2}
}

func encodeImage(image [3][32][32]float64) [][]float64 {
	result := make([][]float64, 6)

	for channel := 0; channel < 3; channel++ {
		vectors := createVectorsFromImage(image[channel])
		channelEncodings := encodeChannel(vectors)
		copy(result[channel*2:(channel+1)*2], channelEncodings)
	}

	return result
}

func sameInput(a, b []float64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
