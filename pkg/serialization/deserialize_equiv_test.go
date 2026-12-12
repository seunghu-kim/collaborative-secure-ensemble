package serialization

import (
	"bytes"
	"encoding/gob"
	"math"
	"testing"

	"github.com/ldsec/lattigo/v2/ckks"
	"github.com/ldsec/lattigo/v2/ring"
	"github.com/ldsec/lattigo/v2/rlwe"
	"github.com/seunghu-kim/snu-mghe/mkckks"
	"github.com/seunghu-kim/snu-mghe/mkrlwe"
)

// The deserializers allocate every polynomial once. These tests compare them with the previous implementation
// (preallocate with mkrlwe.New*/mkckks.NewCiphertext, then decode with DecodePolyNew / UnmarshalBinary), kept here
// as the reference: same IDs, rotation index, flags, levels, scale and coefficients.

func testParams(t *testing.T) mkckks.Parameters {
	lit := ckks.ParametersLiteral{LogN: 10, LogSlots: 9, Q: ring.GenerateNTTPrimesQ(40, 1<<11, 4),
		P: ring.GenerateNTTPrimesP(61, 1<<11, 2), Scale: math.Exp2(40), Sigma: rlwe.DefaultSigma}
	p, err := ckks.NewParametersFromLiteral(lit)
	if err != nil {
		t.Fatal(err)
	}
	mk := mkckks.NewParameters(p)
	mk.AddCRS(1)
	return mk
}

func samePoly(t *testing.T, what string, a, b *ring.Poly) {
	t.Helper()
	if a.IsNTT != b.IsNTT || a.IsMForm != b.IsMForm || len(a.Coeffs) != len(b.Coeffs) {
		t.Fatalf("%s: flags/levels differ", what)
	}
	for i := range a.Coeffs {
		for j := range a.Coeffs[i] {
			if a.Coeffs[i][j] != b.Coeffs[i][j] {
				t.Fatalf("%s: coefficient %d,%d differs", what, i, j)
			}
		}
	}
}

func samePolyQP(t *testing.T, what string, a, b rlwe.PolyQP) {
	t.Helper()
	samePoly(t, what+".Q", a.Q, b.Q)
	samePoly(t, what+".P", a.P, b.P)
}

func TestDeserializeKeysUnchanged(t *testing.T) {
	params := testParams(t)
	kg := mkckks.NewKeyGenerator(params)
	sk, pk := kg.GenKeyPair("p0")
	rlk := kg.GenRelinearizationKey(sk)
	rtk := kg.GenRotationKey(1, sk)

	b, _ := SerializePublicKey(pk)
	got, err := DeserializePublicKey(b, params.Parameters)
	if err != nil {
		t.Fatal(err)
	}
	var pkb PublicKeyBytes
	gob.NewDecoder(bytes.NewBuffer(b)).Decode(&pkb)
	ref := mkrlwe.NewPublicKey(params.Parameters, pkb.ID)
	pt := 0
	for i := 0; i < 2; i++ {
		inc, _ := ref.Value[i].DecodePolyNew(pkb.Value[pt:])
		pt += inc
	}
	if got.ID != ref.ID {
		t.Fatal("pk id")
	}
	for i := 0; i < 2; i++ {
		samePolyQP(t, "pk", got.Value[i], ref.Value[i])
	}

	b, _ = SerializeRelinearizationKey(rlk)
	gotR, err := DeserializeRelinearizationKey(b, params.Parameters)
	if err != nil {
		t.Fatal(err)
	}
	var rb RelinearizationKeyBytes
	gob.NewDecoder(bytes.NewBuffer(b)).Decode(&rb)
	refR := mkrlwe.NewRelinearizationKey(params.Parameters, rb.ID)
	for i := 0; i < 3; i++ {
		pt := 0
		for j := range refR.Value[i].Value {
			inc, _ := refR.Value[i].Value[j].DecodePolyNew(rb.Value[i][pt:])
			pt += inc
		}
		if len(gotR.Value[i].Value) != len(refR.Value[i].Value) {
			t.Fatal("rlk digits")
		}
		for j := range refR.Value[i].Value {
			samePolyQP(t, "rlk", gotR.Value[i].Value[j], refR.Value[i].Value[j])
		}
	}
	if gotR.ID != refR.ID {
		t.Fatal("rlk id")
	}

	b, _ = SerializeRotationKey(rtk)
	gotT, err := DeserializeRotationKey(b, params.Parameters)
	if err != nil {
		t.Fatal(err)
	}
	var tb RotationKeyBytes
	gob.NewDecoder(bytes.NewBuffer(b)).Decode(&tb)
	refT := mkrlwe.NewRotationKey(params.Parameters, tb.RotIdx, tb.ID)
	pt = 0
	for i := range refT.Value.Value {
		inc, _ := refT.Value.Value[i].DecodePolyNew(tb.Value[pt:])
		pt += inc
	}
	if gotT.ID != refT.ID || gotT.RotIdx != refT.RotIdx || len(gotT.Value.Value) != len(refT.Value.Value) {
		t.Fatal("rtk id/rot/digits")
	}
	for i := range refT.Value.Value {
		samePolyQP(t, "rtk", gotT.Value.Value[i], refT.Value.Value[i])
	}
}

func TestDeserializeCiphertextUnchanged(t *testing.T) {
	params := testParams(t)
	kg := mkckks.NewKeyGenerator(params)
	_, pk := kg.GenKeyPair("p0")
	enc := mkckks.NewEncryptor(params)
	msg := mkckks.NewMessage(params)
	for i := range msg.Value {
		msg.Value[i] = complex(float64(i%7)-3, 0)
	}
	for _, lvl := range []int{params.MaxLevel(), 1} {
		idset := mkrlwe.NewIDSet()
		idset.Add("p0")
		ct := mkckks.NewCiphertext(params, idset, lvl, params.Scale())
		enc.EncryptMsg(msg, pk, ct)
		b, err := SerializeCiphertext(ct)
		if err != nil {
			t.Fatal(err)
		}
		got, err := DeserializeCiphertext(b, params)
		if err != nil {
			t.Fatal(err)
		}
		// reference: previous implementation
		var cb CiphertextBytes
		gob.NewDecoder(bytes.NewBuffer(b)).Decode(&cb)
		rid := mkrlwe.NewIDSet()
		for _, id := range cb.IDSet {
			rid.Add(id)
		}
		first := new(ring.Poly)
		first.UnmarshalBinary(cb.PolyBytes["0"])
		ref := mkckks.NewCiphertext(params, rid, first.Level(), cb.Scale)
		for id, pb := range cb.PolyBytes {
			p := new(ring.Poly)
			p.UnmarshalBinary(pb)
			ref.Value[id] = p
		}
		if got.Scale != ref.Scale || got.Level() != ref.Level() || len(got.Value) != len(ref.Value) {
			t.Fatalf("level %d: scale/level/parties differ", lvl)
		}
		for id := range ref.Value {
			samePoly(t, "ct["+id+"]", got.Value[id], ref.Value[id])
		}
	}
}
