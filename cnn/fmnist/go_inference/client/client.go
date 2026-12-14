package client

import (
	"context"
	"encoding/csv"
	"fmt"
	"os"
	"runtime/debug"
	"strconv"
	"sync"
	"time"

	"cnn/fmnist/go_inference/common"
	pb "cnn/fmnist/go_inference/proto"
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

	// Numerics options of the measurement runner: HighPrecEncode (256-bit input encoding), ExactOutScale (decode at
	// the exact output scale from common.ComputeExactScales after checking level and metadata), ReleaseEvalKeys
	// (drop the own relinearization / rotation keys after RegisterKeys; setup key mode only).
	HighPrecEncode  bool
	ExactOutScale   bool
	ReleaseEvalKeys bool
	keysReleased    bool
	exact           *common.ExactScales

	cspClient pb.CSPServiceClient
	mu        sync.RWMutex
	timing    ClientTiming

	// SendKeysPerQuery = true (default, legacy) sends pk/rlk/rotation keys with
	// every request; RegisterKeys switches to one-time key registration.
	SendKeysPerQuery bool
	last             measure.ClientTrace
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
	req := &pb.InferenceRequest{ClientId: c.clientID, PublicKey: pk, RelinearizationKey: rlk, RotationKeys: rtks,
		SerializationStartTime: time.Now().UnixNano()}
	st := measure.ClientSetup{ReqBytes: int64(proto.Size(req)), KeyBytes: n, KeyMode: "setup"}
	t := time.Now()
	if _, err := c.cspClient.RequestInference(context.Background(), req); err != nil {
		return st, fmt.Errorf("key registration failed: %v", err)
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

func NewClient(clientID string, params mkckks.Parameters, cspAddr string) (*Client, error) {
	maxSize := 1024 * 1024 * 1024 * 8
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

func (c *Client) GetTiming() ClientTiming {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.timing
}

func (c *Client) GenerateKeys() error {
	c.mu.Lock()
	defer c.mu.Unlock()

	startTime := time.Now()
	kgen := mkckks.NewKeyGenerator(c.mkParams)
	c.sk, c.pk = kgen.GenKeyPair(c.clientID)
	c.rlk = kgen.GenRelinearizationKey(c.sk)

	rotations := []int{1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32,
		34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62, 64,
		128, 256, 512, 1024, 2048, 4096}
	for _, rot := range rotations {
		rtk := kgen.GenRotationKey(rot, c.sk)
		c.rtks[rot] = rtk
	}

	c.timing.KeyGenStats.AddSample(time.Since(startTime))
	return nil
}

func (c *Client) LoadTestData(index int) ([]float64, int, error) {
	file, err := os.Open("../data/fmnist_test.csv")
	if err != nil {
		return nil, 0, fmt.Errorf("failed to open test data: %v", err)
	}
	defer file.Close()

	reader := csv.NewReader(file)
	records, err := reader.ReadAll()
	if err != nil {
		return nil, 0, fmt.Errorf("failed to read CSV: %v", err)
	}

	if index >= len(records) {
		return nil, 0, fmt.Errorf("index out of range: %d", index)
	}

	input := make([]float64, 784)
	label, err := strconv.Atoi(records[index][len(records[index])-1])
	if err != nil {
		return nil, 0, fmt.Errorf("failed to parse label: %v", err)
	}

	for i := 0; i < 784; i++ {
		val, err := strconv.ParseFloat(records[index][i], 64)
		if err != nil {
			return nil, 0, fmt.Errorf("failed to parse input value: %v", err)
		}
		input[i] = val
	}

	return input, label, nil
}

func (c *Client) RequestInference(input []float64) ([]float64, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	tAll := time.Now()
	var tr measure.ClientTrace

	encryptStart := time.Now()
	encInput, err := c.encryptInput(input)
	if err != nil {
		return nil, fmt.Errorf("failed to encrypt input: %v", err)
	}
	c.timing.DataEncryptionStats.AddSample(time.Since(encryptStart))
	tr.EncodeEncryptMs = measure.Ms(time.Since(encryptStart))

	serializationStart := time.Now().UnixNano()
	ts := time.Now()
	req := &pb.InferenceRequest{ClientId: c.clientID, SerializationStartTime: serializationStart}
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

	encInputBytes, err := ser.SerializeCiphertext(encInput)
	if err != nil {
		return nil, fmt.Errorf("failed to serialize encrypted input: %v", err)
	}
	req.EncryptedInput = encInputBytes
	tr.SerializeMs = measure.Ms(time.Since(ts))
	tr.ReqInputBytes = int64(len(encInputBytes))
	tr.ReqBytes = int64(proto.Size(req))

	tr0 := time.Now()
	resp, err := c.cspClient.RequestInference(context.Background(), req)
	if err != nil {
		return nil, fmt.Errorf("inference request failed: %v", err)
	}
	tr.RPCWallMs = measure.Ms(time.Since(tr0))
	tr.RespBytes = int64(proto.Size(resp))

	td := time.Now()
	encResult, err := ser.DeserializeCiphertext(resp.EncryptedResult, c.mkParams)
	if err != nil {
		return nil, fmt.Errorf("failed to deserialize result: %v", err)
	}
	tr.DeserializeMs = measure.Ms(time.Since(td))
	tr.OutLevel, tr.OutLogScale = encResult.Level(), measure.LogScale(encResult)

	decryptStart := time.Now()
	skSet := mkrlwe.NewSecretKeySet()
	skSet.AddSecretKey(c.sk)
	scores := make([]float64, 10)
	if c.ExactOutScale {
		if !c.HighPrecEncode {
			return nil, fmt.Errorf("ExactOutScale needs HighPrecEncode")
		}
		if c.exact == nil {
			es := common.ComputeExactScales(c.mkParams)
			c.exact = &es
		}
		if encResult.Level() != c.exact.OutLevel || encResult.Scale != c.exact.Meta[2] {
			return nil, fmt.Errorf("exact output scale: received level %d scale %.17g, expected level %d metadata %.17g",
				encResult.Level(), encResult.Scale, c.exact.OutLevel, c.exact.Meta[2])
		}
		vals := common.DecodeExact(c.mkParams, c.decryptor.DecryptToPtxt(encResult, skSet), encResult.Level(), encResult.Scale, c.exact.T[2])
		copy(scores, vals[:10])
	} else {
		result := c.decryptor.Decrypt(encResult, skSet)
		for i := 0; i < 10; i++ {
			scores[i] = real(result.Value[i])
		}
	}
	c.timing.DecryptionStats.AddSample(time.Since(decryptStart))
	c.timing.TotalDecryptionStats.AddSample(time.Since(time.Unix(0, resp.DecryptionProtocolStartTime)))
	tr.DecryptMs = measure.Ms(time.Since(decryptStart))
	tr.TotalMs = measure.Ms(time.Since(tAll))
	c.last = tr
	return scores, nil
}

func (c *Client) encryptInput(input []float64) (*mkckks.Ciphertext, error) {
	msg := mkckks.NewMessage(c.mkParams)
	encoded := encodeImage(input)
	copy(msg.Value, encoded)
	return common.EncryptMsgHP(c.HighPrecEncode || common.HP("input"), c.encryptor, c.mkParams, msg, c.pk), nil
}

func encodeImage(pixels []float64) []complex128 {
	if len(pixels) != 784 {
		panic("Image must be 784 pixels")
	}

	img := make([][]float64, 28)
	for i := range img {
		img[i] = make([]float64, 28)
		for j := 0; j < 28; j++ {
			img[i][j] = pixels[i*28+j]
		}
	}

	A := make([]float64, 196)
	B := make([]float64, 196)
	C := make([]float64, 196)
	D := make([]float64, 196)
	idx := 0
	for i := 0; i < 28; i += 2 {
		for j := 0; j < 28; j += 2 {
			A[idx] = img[i][j]     // top-left
			B[idx] = img[i][j+1]   // top-right
			C[idx] = img[i+1][j]   // bottom-left
			D[idx] = img[i+1][j+1] // bottom-right
			idx++
		}
	}

	result := make([]complex128, 8192)
	vectors := [][]float64{A, B, C, D}
	for vecIdx, vec := range vectors {
		baseOffset := vecIdx * 1024
		for i := 0; i < 196; i++ {
			for j := 0; j < 4; j++ {
				result[baseOffset+i+j*196] = complex(vec[i], 0)
			}
		}
	}

	copy(result[4096:], result[:4096])
	return result
}

// EncodeImage (diagnostics) exposes the input slot layout of encryptInput.
func EncodeImage(pixels []float64) []complex128 { return encodeImage(pixels) }
