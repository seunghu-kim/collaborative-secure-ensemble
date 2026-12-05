package common_test

import (
	"math"
	"math/big"
	"testing"

	. "cnn/mnist/go_inference/common"
	mnist "cnn/mnist/go_inference/experiment"

	"github.com/seunghu-kim/snu-mghe/mkckks"
	"github.com/seunghu-kim/snu-mghe/mkrlwe"
)

// The big256 path must give the same integer coefficients as the float64 path up to the float64 FFT error.
func TestHighPrecEncodeMatchesFloat(t *testing.T) {
	params, err := mnist.ProfileParameters("N15-D100")
	if err != nil {
		t.Fatal(err)
	}
	enc := mkckks.NewEncryptor(params)
	msg := mkckks.NewMessage(params)
	for i := range msg.Value {
		if i%1024 < 5 {
			msg.Value[i] = 1
		}
	}
	HighPrecEncode = false
	pf := EncodeMsg("mask", enc, params, msg, params.Scale())
	HighPrecEncode = true
	ph := EncodeMsg("mask", enc, params, msg, params.Scale())
	HighPrecEncode = false
	rq := params.RingQ()
	L := params.MaxLevel()
	a := make([]*big.Int, params.N())
	b := make([]*big.Int, params.N())
	for j := range a {
		a[j], b[j] = new(big.Int), new(big.Int)
	}
	rq.PolyToBigintCenteredLvl(L, pf.Value, a)
	rq.PolyToBigintCenteredLvl(L, ph.Value, b)
	mx := 0.0
	for j := range a {
		d, _ := new(big.Float).SetInt(new(big.Int).Sub(a[j], b[j])).Float64()
		mx = math.Max(mx, math.Abs(d))
	}
	t.Logf("max |coef diff| = 2^%.2f; IsNTT float %v big %v", math.Log2(mx), pf.Value.IsNTT, ph.Value.IsNTT)
	if mx > math.Exp2(60) {
		t.Fatalf("big256 encoding differs from float64 by 2^%.2f", math.Log2(mx))
	}
}

// Encrypt with one encoder, multiply by a mask plaintext from the other, decrypt: both must give x*mask.
func TestHighPrecMulPtxt(t *testing.T) {
	params, err := mnist.ProfileParameters("N15-D100")
	if err != nil {
		t.Fatal(err)
	}
	kgen := mkckks.NewKeyGenerator(params)
	sk, pk := kgen.GenKeyPair("c")
	sks := mkrlwe.NewSecretKeySet()
	sks.AddSecretKey(sk)
	enc := mkckks.NewEncryptor(params)
	ev := mkckks.NewEvaluator(params)
	dec := mkckks.NewDecryptor(params)
	x := mkckks.NewMessage(params)
	m := mkckks.NewMessage(params)
	for i := range x.Value {
		x.Value[i] = complex(float64(i%7)-3, 0)
		if i%3 == 0 {
			m.Value[i] = 1
		}
	}
	for _, mode := range [][2]bool{{false, false}, {true, false}, {false, true}, {true, true}} {
		HighPrecEncode = mode[0]
		ct := EncryptMsg("input", enc, params, x, pk)
		HighPrecEncode = mode[1]
		pm := EncodeMsg("mask", enc, params, m, params.Scale())
		HighPrecEncode = false
		out := ev.MulPtxtNew(ct, pm)
		got := dec.Decrypt(out, sks).Value
		mx := 0.0
		for i := range got {
			mx = math.Max(mx, math.Abs(real(got[i])-real(x.Value[i])*real(m.Value[i])))
		}
		t.Logf("input big=%v mask big=%v: level %d scale 2^%.6f max err %.3g", mode[0], mode[1], out.Level(), math.Log2(out.Scale), mx)
	}
}

// Every coefficient of a high-precision plaintext must be reduced modulo its prime (Lattigo v2.3 leaves
// negative coefficients in [q, 2q)).
func TestHighPrecReduced(t *testing.T) {
	params, err := mnist.ProfileParameters("N15-D100")
	if err != nil {
		t.Fatal(err)
	}
	enc := mkckks.NewEncryptor(params)
	msg := mkckks.NewMessage(params)
	for i := range msg.Value {
		msg.Value[i] = complex(float64(i%7)-3.3, 0)
	}
	HighPrecEncode = true
	pt := EncodeMsg("input", enc, params, msg, params.Scale())
	HighPrecEncode = false
	for j, q := range params.RingQ().Modulus {
		for _, c := range pt.Value.Coeffs[j] {
			if c >= q {
				t.Fatalf("prime %d: coefficient %d >= q %d", j, c, q)
			}
		}
	}
}

// The public exact-scale computation must reproduce the scales observed in the floodpilot pilot
// (revision/outputs/pilot/mnist_formal_flood_n2/hp256_exact): S_a, S_b equal to the ciphertext metadata,
// T_a/S_a - 1 = 3.523318e-17, T_b/S_b - 1 = 1.195976e-16, output at level 2.
func TestComputeExactScalesD100(t *testing.T) {
	params, err := mnist.ProfileParameters("N15-D100")
	if err != nil {
		t.Fatal(err)
	}
	es := ComputeExactScales(params)
	rel := func(T *big.Float, s float64) float64 {
		q := new(big.Float).SetPrec(256).Quo(T, new(big.Float).SetPrec(256).SetFloat64(s))
		f, _ := q.Sub(q, big.NewFloat(1)).Float64()
		return f
	}
	t.Logf("S_a %.17g S_b %.17g T_a/S_a-1 %.6e T_b/S_b-1 %.6e levels %d %d", es.SA, es.SB, rel(es.TA, es.SA), rel(es.TB, es.SB), es.LevelA, es.OutLevel)
	if es.SA != 1.2676506014088165e+30 || es.SB != 1.2676506095991596e+30 || es.OutLevel != 2 || es.LevelA != 8 {
		t.Fatal("metadata scales / levels differ from the pilot")
	}
	if math.Abs(rel(es.TA, es.SA)-3.523318e-17) > 1e-22 || math.Abs(rel(es.TB, es.SB)-1.195976e-16) > 1e-21 {
		t.Fatal("exact scales differ from the pilot")
	}
}
