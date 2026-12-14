package client

import (
	"context"
	"fmt"
	"logistic_regression/go_inference/exactlr"
	"sync"
	"time"

	pb "logistic_regression/go_inference/proto"
	"secure-ensemble/pkg/logistic"
	"secure-ensemble/pkg/measure"
	"secure-ensemble/pkg/serialization"

	"github.com/seunghu-kim/snu-mghe/mkckks"
	"github.com/seunghu-kim/snu-mghe/mkrlwe"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/protobuf/proto"
)

type ClientTiming struct {
	KeyGeneration             time.Duration
	DataEncryption            time.Duration
	SoftVotingDecryption      time.Duration
	LogitSoftVotingDecryption time.Duration
	TotalDecryptionTime       time.Duration
}

type Client struct {
	clientID     string
	dataSet      string
	mkParams     mkckks.Parameters
	config       logistic.BatchConfig
	dataOwnerIDs []string // For partial decryption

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

	// Exact: encode the input for the LR-N15-D90 circuit (exactlr, 256-bit encoding at 2^75).
	// MaxDecryptions > 0: refuse to decrypt more output ciphertexts than that with the current key (a request
	// with two results counts 2); Decryptions counts them.
	Exact          bool
	MaxDecryptions int
	Decryptions    int
}

// LastTrace returns the client-side measurements of the most recent request.
func (c *Client) LastTrace() measure.ClientTrace {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.last
}

func (c *Client) serializeKeys() (pk, rlk []byte, rtks [][]byte, n int64, err error) {
	if pk, err = serialization.SerializePublicKey(c.pk); err != nil {
		return
	}
	if rlk, err = serialization.SerializeRelinearizationKey(c.rlk); err != nil {
		return
	}
	n = int64(len(pk) + len(rlk))
	for _, rtk := range c.rtks {
		b, e := serialization.SerializeRotationKey(rtk)
		if e != nil {
			err = e
			return
		}
		rtks = append(rtks, b)
		n += int64(len(b))
	}
	return
}

// RegisterKeys sends the client's evaluation keys once (a request without data)
// and stops sending them with each request. It returns the one-time cost.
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
	return st, nil
}

func (c *Client) GetTiming() ClientTiming {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.timing
}

func NewClient(clientID, dataSet string, params mkckks.Parameters, config logistic.BatchConfig,
	dataOwnerIDs []string, cspAddr string) (*Client, error) {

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
		clientID:     clientID,
		dataSet:      dataSet,
		mkParams:     params,
		config:       config,
		dataOwnerIDs: dataOwnerIDs,
		evaluator:    mkckks.NewEvaluator(params),
		encryptor:    mkckks.NewEncryptor(params),
		decryptor:    mkckks.NewDecryptor(params),
		cspClient:    pb.NewCSPServiceClient(conn),
		rtks:         make(map[int]*mkrlwe.RotationKey),

		SendKeysPerQuery: true,
	}, nil
}

func (c *Client) GenerateKeys() error {
	c.mu.Lock()
	defer c.mu.Unlock()

	startTime := time.Now()

	kgen := mkckks.NewKeyGenerator(c.mkParams)
	c.sk, c.pk = kgen.GenKeyPair(c.clientID)
	c.Decryptions = 0 // new key
	c.rlk = kgen.GenRelinearizationKey(c.sk)

	rotations := getRotations(c.config)
	for _, rot := range rotations {
		rtk := kgen.GenRotationKey(rot, c.sk)
		c.rtks[rot] = rtk
	}

	c.timing.KeyGeneration = time.Since(startTime)
	return nil
}

func (c *Client) RequestInference(testData [][]float64) (*mkckks.Message, *mkckks.Message, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	tAll := time.Now()
	var tr measure.ClientTrace

	encryptStart := time.Now()
	testDataBatched := logistic.CreateBatchedMatrix(testData, c.config)
	var encTestData *mkckks.Ciphertext
	if c.Exact {
		encTestData = exactlr.EncryptBig(c.mkParams, c.encryptor, testDataBatched, exactlr.LogInScale, c.pk)
	} else {
		testDataMsg := mkckks.NewMessage(c.mkParams)
		copy(testDataMsg.Value, testDataBatched)
		encTestData = c.encryptor.EncryptMsgNew(testDataMsg, c.pk)
	}
	c.timing.DataEncryption = time.Since(encryptStart)
	tr.EncodeEncryptMs = measure.Ms(time.Since(encryptStart))

	transferStart := time.Now()
	req := &pb.InferenceRequest{ClientId: c.clientID, SerializationStartTime: transferStart.UnixNano()}
	if c.SendKeysPerQuery {
		pkBytes, rlkBytes, allRtkBytes, n, err := c.serializeKeys()
		if err != nil {
			return nil, nil, fmt.Errorf("failed to serialize keys: %v", err)
		}
		req.PublicKey, req.RelinearizationKey, req.RotationKeys = pkBytes, rlkBytes, allRtkBytes
		tr.ReqKeyBytes = n
	}
	encDataBytes, err := serialization.SerializeCiphertext(encTestData)
	if err != nil {
		return nil, nil, fmt.Errorf("failed to serialize test data: %v", err)
	}
	req.EncryptedData = encDataBytes
	tr.SerializeMs = measure.Ms(time.Since(transferStart))
	tr.ReqInputBytes = int64(len(encDataBytes))
	tr.ReqBytes = int64(proto.Size(req))

	tr0 := time.Now()
	resp, err := c.cspClient.RequestInference(context.Background(), req)
	if err != nil {
		return nil, nil, fmt.Errorf("inference request failed: %v", err)
	}
	tr.RPCWallMs = measure.Ms(time.Since(tr0))
	tr.RespBytes = int64(proto.Size(resp))

	td := time.Now()
	softVoting, logitSoftVoting, _, err := serialization.DeserializeVotingResults(resp.EncryptedResult, c.mkParams)
	if err != nil {
		return nil, nil, fmt.Errorf("failed to deserialize voting results: %v", err)
	}
	tr.DeserializeMs = measure.Ms(time.Since(td))
	out := logitSoftVoting
	if out == nil {
		out = softVoting
	}
	if out == nil {
		return nil, nil, fmt.Errorf("response holds no result")
	}
	tr.OutLevel, tr.OutLogScale = out.Level(), measure.LogScale(out)
	nres := 0
	for _, r := range []*mkckks.Ciphertext{softVoting, logitSoftVoting} {
		if r != nil {
			nres++
		}
	}
	if c.MaxDecryptions > 0 && c.Decryptions+nres > c.MaxDecryptions {
		return nil, nil, fmt.Errorf("client decryption limit %d per key reached", c.MaxDecryptions)
	}
	c.Decryptions += nres
	skSet := mkrlwe.NewSecretKeySet()
	skSet.AddSecretKey(c.sk)
	var softResult, logitResult *mkckks.Message
	softStart := time.Now()
	if softVoting != nil {
		softResult = c.decryptor.Decrypt(softVoting, skSet)
	}
	c.timing.SoftVotingDecryption = time.Since(softStart)
	logitStart := time.Now()
	if logitSoftVoting != nil {
		logitResult = c.decryptor.Decrypt(logitSoftVoting, skSet)
	}
	c.timing.LogitSoftVotingDecryption = time.Since(logitStart)
	tr.DecryptMs = measure.Ms(time.Since(softStart)) // all results of the request
	// encrypted predictions ready at the CSP -> final results at the client, measured directly (same host clock)
	totalDecryptionTime := time.Duration(time.Now().UnixNano() - resp.DecryptionStartTime)
	c.timing.TotalDecryptionTime = totalDecryptionTime
	tr.TotalDecryptionMs = measure.Ms(totalDecryptionTime)
	tr.TotalMs = measure.Ms(time.Since(tAll))
	c.last = tr
	return softResult, logitResult, nil
}

// Helper function to get rotations based on config
func getRotations(config logistic.BatchConfig) []int {
	rotations := []int{}
	for i := 0; (1 << i) < config.FeaturePad; i++ {
		rotations = append(rotations, (1<<i)*config.SamplePad)
	}
	return rotations
}
