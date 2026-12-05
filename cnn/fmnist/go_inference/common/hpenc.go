package common

import (
	"fmt"
	"math/big"
	"sync"

	"github.com/ldsec/lattigo/v2/ckks"
	"github.com/ldsec/lattigo/v2/ring"
	"github.com/seunghu-kim/snu-mghe/mkckks"
	"github.com/seunghu-kim/snu-mghe/mkrlwe"
)

// HighPrecEncode (diagnostics only, default false) switches the plaintext encoding of the client input, the
// owner weights/biases (incl. the matched-scale diagnostic biases) and the CSP plaintext masks from the
// Lattigo v2.3 float64 encoder (complex128 FFT) to its EncoderBigComplex with HighPrecBits of precision.
// Slot values, slot layout, scales, levels and the circuit are unchanged; only the slot->coefficient
// transform and the rounding to integers are done in high precision. It is a process-wide switch meant for
// single-process pilots (cmd/floodpilot), where client, owners and CSP share one process.
var HighPrecEncode bool

// HighPrecParts restricts HighPrecEncode to some plaintext sources ("input": client input, "owner": owner
// weights and biases, "mask": CSP masks). nil means all.
var HighPrecParts map[string]bool

func hp(part string) bool { return HighPrecEncode && (HighPrecParts == nil || HighPrecParts[part]) }

// HighPrecBits is the big.Float precision of the high-precision encoder.
const HighPrecBits = 256

var hpMu sync.Mutex
var hpCache = map[string]ckks.EncoderBigComplex{}

// HP reports whether the process-wide diagnostic switch selects the high-precision encoder for part.
func HP(part string) bool { return hp(part) }

// EncodeMsg encodes msg at the top level and the given scale, with the encoder chosen by the process-wide
// diagnostic switch (HighPrecEncode / HighPrecParts). See EncodeMsgHP.
func EncodeMsg(part string, enc *mkckks.Encryptor, params mkckks.Parameters, msg *mkckks.Message, scale float64) *ckks.Plaintext {
	return EncodeMsgHP(hp(part), enc, params, msg, scale)
}

// EncodeMsgHP encodes msg at the top level and the given scale. With high=false it calls exactly the mkckks
// encoder used before (EncodeMsgNew at the default scale, EncodeMsgNewScale otherwise); with high=true the
// Lattigo v2.3 EncoderBigComplex (HighPrecBits) does the slot->coefficient transform and the rounding.
func EncodeMsgHP(high bool, enc *mkckks.Encryptor, params mkckks.Parameters, msg *mkckks.Message, scale float64) *ckks.Plaintext {
	if !high {
		if scale == params.Scale() {
			return enc.EncodeMsgNew(msg)
		}
		return enc.EncodeMsgNewScale(msg, scale)
	}
	vals := make([]*ring.Complex, len(msg.Value))
	for i, v := range msg.Value {
		vals[i] = ring.NewComplex(new(big.Float).SetPrec(HighPrecBits).SetFloat64(real(v)),
			new(big.Float).SetPrec(HighPrecBits).SetFloat64(imag(v)))
	}
	return encodeBig(params, vals, scale)
}

// EncryptMsg: see EncryptMsgHP (encoder chosen by the process-wide diagnostic switch).
func EncryptMsg(part string, enc *mkckks.Encryptor, params mkckks.Parameters, msg *mkckks.Message, pk *mkrlwe.PublicKey) *mkckks.Ciphertext {
	return EncryptMsgHP(hp(part), enc, params, msg, pk)
}

// EncryptMsgHP encrypts msg at the top level and the default scale under pk. With high=false it is exactly
// enc.EncryptMsgNew.
func EncryptMsgHP(high bool, enc *mkckks.Encryptor, params mkckks.Parameters, msg *mkckks.Message, pk *mkrlwe.PublicKey) *mkckks.Ciphertext {
	if !high {
		return enc.EncryptMsgNew(msg, pk)
	}
	return EncryptPtxtAt(enc, params, EncodeMsgHP(true, enc, params, msg, params.Scale()), pk)
}

// EncryptPtxtAt encrypts an encoded plaintext into a fresh top-level ciphertext with the plaintext's scale.
func EncryptPtxtAt(enc *mkckks.Encryptor, params mkckks.Parameters, pt *ckks.Plaintext, pk *mkrlwe.PublicKey) *mkckks.Ciphertext {
	idset := mkrlwe.NewIDSet()
	idset.Add(pk.ID)
	ct := mkckks.NewCiphertext(params, idset, params.MaxLevel(), pt.Scale)
	enc.EncryptPtxt(pt, pk, ct)
	return ct
}

// EncodeMsgExact (diagnostics only) encodes msg at an exact rational scale T while the plaintext keeps the
// float64 metadata scale meta: every slot value is multiplied by T/meta in HighPrecBits precision before the
// 256-bit slot->coefficient transform and the rounding (the encoder multiplies by meta), so the integer
// coefficients are round(T * IFFT(values)). Always uses the high-precision encoder.
func EncodeMsgExact(params mkckks.Parameters, msg *mkckks.Message, T *big.Float, meta float64) *ckks.Plaintext {
	f := new(big.Float).SetPrec(HighPrecBits).Quo(T, new(big.Float).SetPrec(HighPrecBits).SetFloat64(meta))
	vals := make([]*ring.Complex, len(msg.Value))
	for i, v := range msg.Value {
		re := new(big.Float).SetPrec(HighPrecBits).SetFloat64(real(v))
		im := new(big.Float).SetPrec(HighPrecBits).SetFloat64(imag(v))
		vals[i] = ring.NewComplex(re.Mul(re, f), im.Mul(im, f))
	}
	return encodeBig(params, vals, meta)
}

func encodeBig(params mkckks.Parameters, vals []*ring.Complex, scale float64) *ckks.Plaintext {
	cp, err := ckks.NewParameters(params.Parameters.Parameters, params.LogSlots(), params.Scale())
	if err != nil {
		panic(err)
	}
	pt := ckks.NewPlaintext(cp, params.MaxLevel(), scale)
	key := fmt.Sprint(params.N(), params.LogSlots(), params.RingQ().Modulus)
	hpMu.Lock()
	be, ok := hpCache[key]
	if !ok {
		be = ckks.NewEncoderBigComplex(cp, HighPrecBits)
		hpCache[key] = be
	}
	be.Encode(pt, vals, params.LogSlots())
	hpMu.Unlock()
	// EncoderBigComplex.Encode leaves the coefficient-domain result flagged as NTT (NewPlaintext's default);
	// the float64 Encode flags it as coefficient domain, which is what EncryptPtxt / MulPtxtNew expect.
	pt.Value.IsNTT = false
	// Lattigo v2.3 scaleUpVecExactBigFloat adds q_j to the (already non-negative, Euclidean) big.Int.Mod result
	// of every negative coefficient, leaving it in [q_j, 2 q_j). Decryption (CRT) does not notice, but the
	// automorphisms / key switching of the input ciphertext do. Reduce to [0, q_j).
	for j, qj := range params.RingQ().Modulus[:pt.Level()+1] {
		for i, c := range pt.Value.Coeffs[j] {
			if c >= qj {
				pt.Value.Coeffs[j][i] = c - qj
			}
		}
	}
	return pt
}

// DecodeExactBig (diagnostics only) decodes a decrypted coefficient-domain polynomial at the exact rational
// scale T (256-bit FFT; the result is the slot value coefficients / T). Returns the real parts.
func DecodeExactBig(params mkckks.Parameters, poly *ring.Poly, level int, meta float64, T *big.Float) []*big.Float {
	cp, err := ckks.NewParameters(params.Parameters.Parameters, params.LogSlots(), params.Scale())
	if err != nil {
		panic(err)
	}
	pt := ckks.NewPlaintext(cp, level, meta)
	for j := 0; j <= level; j++ {
		copy(pt.Value.Coeffs[j], poly.Coeffs[j])
	}
	params.RingQ().NTTLvl(level, pt.Value, pt.Value) // the big decoder starts with an inverse NTT
	key := fmt.Sprint(params.N(), params.LogSlots(), params.RingQ().Modulus)
	hpMu.Lock()
	be, ok := hpCache[key]
	if !ok {
		be = ckks.NewEncoderBigComplex(cp, HighPrecBits)
		hpCache[key] = be
	}
	vals := be.Decode(pt, params.LogSlots()) // divides by meta
	hpMu.Unlock()
	f := new(big.Float).SetPrec(HighPrecBits).Quo(new(big.Float).SetPrec(HighPrecBits).SetFloat64(meta), T)
	out := make([]*big.Float, len(vals))
	for i, v := range vals {
		out[i] = new(big.Float).SetPrec(HighPrecBits).Mul(v.Real(), f)
	}
	return out
}

// DecodeExact is DecodeExactBig rounded to float64.
func DecodeExact(params mkckks.Parameters, poly *ring.Poly, level int, meta float64, T *big.Float) []float64 {
	v := DecodeExactBig(params, poly, level, meta, T)
	out := make([]float64, len(v))
	for i := range v {
		out[i], _ = v[i].Float64()
	}
	return out
}
