// common/types.go
package common

import (
	"github.com/seunghu-kim/snu-mghe/mkckks"
	"github.com/seunghu-kim/snu-mghe/mkrlwe"
)

type EncryptedModel struct {
	Conv1Weights [6]*mkckks.Ciphertext
	Conv1Bias    *mkckks.Ciphertext
	Conv2Weights [64]*mkckks.Ciphertext
	Conv2Bias    *mkckks.Ciphertext
	FC1Weights   [16]*mkckks.Ciphertext
	FC1Bias      *mkckks.Ciphertext
	FC2Weights   *mkckks.Ciphertext
	FC2Bias      *mkckks.Ciphertext
	// NN3Res: one residual block of two 1x1 convolutions after square2 (nil for NN3).
	ResAW []*mkckks.Ciphertext // 128 channel-diagonal weight ciphertexts (conv_a)
	ResAB *mkckks.Ciphertext
	ResBW []*mkckks.Ciphertext // 128 (conv_b)
	ResBB *mkckks.Ciphertext
}

type CryptoKeys struct {
	Params mkckks.Parameters
	SKSet  *mkrlwe.SecretKeySet
	PKSet  *mkrlwe.PublicKeySet
	RLKSet *mkrlwe.RelinearizationKeySet
	RTKSet *mkrlwe.RotationKeySet
}

type ConvParams struct {
	Conv1 Conv1Params `json:"conv1"`
	Conv2 Conv2Params `json:"conv2"`
}

type Conv1Params struct {
	Weight [][][][]float64 `json:"weight"`
	Bias   []float64       `json:"bias"`
}

type Conv2Params struct {
	Weight [][][][]float64 `json:"weight"`
	Bias   []float64       `json:"bias"`
}

type ClassifierParams struct {
	FC1 FC1Params `json:"fc1"`
	FC2 FC2Params `json:"fc2"`
}

type FC1Params struct {
	Weight [][]float64 `json:"weight"`
	Bias   []float64   `json:"bias"`
}

type FC2Params struct {
	Weight [][]float64 `json:"weight"`
	Bias   []float64   `json:"bias"`
}

type ModelParams struct {
	ConvParams       ConvParams       `json:"conv_params"`
	ClassifierParams ClassifierParams `json:"classifier_params"`
	ResParams        *ResParams       `json:"res_params,omitempty"` // NN3Res only
}

// ResParams: h + conv_b(x^2(conv_a(h))), conv_a/conv_b 1x1 128->128 (weight [128][128][1][1]).
type ResParams struct {
	ConvA Conv2Params `json:"conv_a"`
	ConvB Conv2Params `json:"conv_b"`
}

type StoredModel struct {
	Conv1Weights [][]byte
	Conv1Bias    []byte
	Conv2Weights [][]byte
	Conv2Bias    []byte
	FC1Weights   [][]byte
	FC1Bias      []byte
	FC2Weights   []byte
	FC2Bias      []byte
	ResW         [][]byte // NN3Res: conv_a 128 then conv_b 128
	ResB         [][]byte // NN3Res: conv_a bias, conv_b bias
}

type StoredKeys struct {
	PublicKey          []byte
	RelinearizationKey []byte
	RotationKeys       [][]byte
}
