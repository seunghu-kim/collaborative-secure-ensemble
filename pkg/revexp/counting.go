// Package revexp holds the measurement infrastructure for the revision
// experiments: an operation-counting evaluator, a per-layer profiler, query
// traces (time / payload bytes per protocol stage) and a resumable runner that
// executes the real encrypted-share protocol on fixed official test indices.
package revexp

import (
	"github.com/ldsec/lattigo/v2/ckks"
	"github.com/seunghu-kim/snu-mghe/mkckks"
	"github.com/seunghu-kim/snu-mghe/mkrlwe"
)

// OpCounts counts homomorphic operations issued through a CountingEvaluator.
// All counts are directly measured (incremented per call), never estimated.
type OpCounts struct {
	CtCtMul    int64 `json:"ct_ct_mul"`    // MulRelinNew with two distinct ciphertexts (relinearised, rescaled)
	CtSquare   int64 `json:"ct_square"`    // MulRelinNew(x, x): ciphertext squaring (also ct x ct)
	CtPtMul    int64 `json:"ct_pt_mul"`    // MulPtxtNew (plaintext mask/weight, rescaled)
	ConstMul   int64 `json:"const_mul"`    // MultByConst
	Rot        int64 `json:"rot"`          // RotateNew (key-switched rotation)
	RotHoisted int64 `json:"rot_hoisted"`  // RotateHoistedNew (rotation on a hoisted decomposition)
	Hoist      int64 `json:"hoist"`        // HoistedForm (gadget decomposition shared by hoisted rotations)
	Add        int64 `json:"add"`          // AddNew
	Rescale    int64 `json:"rescale_call"` // explicit Rescale calls (muls rescale internally, not counted here)
	EncZero    int64 `json:"enc_zero"`     // fresh public-key encryptions of zero made by the CSP
}

func (a OpCounts) Sub(b OpCounts) OpCounts {
	return OpCounts{a.CtCtMul - b.CtCtMul, a.CtSquare - b.CtSquare, a.CtPtMul - b.CtPtMul, a.ConstMul - b.ConstMul,
		a.Rot - b.Rot, a.RotHoisted - b.RotHoisted, a.Hoist - b.Hoist, a.Add - b.Add, a.Rescale - b.Rescale,
		a.EncZero - b.EncZero}
}

func (a OpCounts) Plus(b OpCounts) OpCounts {
	return OpCounts{a.CtCtMul + b.CtCtMul, a.CtSquare + b.CtSquare, a.CtPtMul + b.CtPtMul, a.ConstMul + b.ConstMul,
		a.Rot + b.Rot, a.RotHoisted + b.RotHoisted, a.Hoist + b.Hoist, a.Add + b.Add, a.Rescale + b.Rescale,
		a.EncZero + b.EncZero}
}

// CountingEvaluator embeds *mkckks.Evaluator and counts the operations the
// CSP issues. It is not safe for concurrent use (neither is the evaluator).
type CountingEvaluator struct {
	*mkckks.Evaluator
	C OpCounts
	// AddLog (diagnostics only; nil by default) is called for every AddNew with the operands'
	// scales and levels, so scale/level alignment of additions can be observed.
	AddLog func(scaleA, scaleB float64, levelA, levelB int)
}

func NewCountingEvaluator(params mkckks.Parameters) *CountingEvaluator {
	return &CountingEvaluator{Evaluator: mkckks.NewEvaluator(params)}
}

func (e *CountingEvaluator) MulRelinNew(op0, op1 *mkckks.Ciphertext, rlk *mkrlwe.RelinearizationKeySet) *mkckks.Ciphertext {
	if op0 == op1 {
		e.C.CtSquare++
	} else {
		e.C.CtCtMul++
	}
	return e.Evaluator.MulRelinNew(op0, op1, rlk)
}

func (e *CountingEvaluator) MulPtxtNew(ct *mkckks.Ciphertext, pt *ckks.Plaintext) *mkckks.Ciphertext {
	e.C.CtPtMul++
	return e.Evaluator.MulPtxtNew(ct, pt)
}

func (e *CountingEvaluator) MultByConst(ct *mkckks.Ciphertext, c interface{}, out *mkckks.Ciphertext) {
	e.C.ConstMul++
	e.Evaluator.MultByConst(ct, c, out)
}

func (e *CountingEvaluator) RotateNew(ct *mkckks.Ciphertext, k int, rtk *mkrlwe.RotationKeySet) *mkckks.Ciphertext {
	e.C.Rot++
	return e.Evaluator.RotateNew(ct, k, rtk)
}

func (e *CountingEvaluator) RotateHoistedNew(ct *mkckks.Ciphertext, k int, h *mkrlwe.HoistedCiphertext, rtk *mkrlwe.RotationKeySet) *mkckks.Ciphertext {
	e.C.RotHoisted++
	return e.Evaluator.RotateHoistedNew(ct, k, h, rtk)
}

func (e *CountingEvaluator) HoistedForm(ct *mkckks.Ciphertext) *mkrlwe.HoistedCiphertext {
	e.C.Hoist++
	return e.Evaluator.HoistedForm(ct)
}

func (e *CountingEvaluator) AddNew(a, b *mkckks.Ciphertext) *mkckks.Ciphertext {
	if e.AddLog != nil {
		e.AddLog(a.Scale, b.Scale, a.Level(), b.Level())
	}
	e.C.Add++
	return e.Evaluator.AddNew(a, b)
}

func (e *CountingEvaluator) Rescale(ct *mkckks.Ciphertext, minScale float64, out *mkckks.Ciphertext) error {
	e.C.Rescale++
	return e.Evaluator.Rescale(ct, minScale, out)
}

// CountEncZero records one CSP-side encryption of zero.
func (e *CountingEvaluator) CountEncZero() { e.C.EncZero++ }
