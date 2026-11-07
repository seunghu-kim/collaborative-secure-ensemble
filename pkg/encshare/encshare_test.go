package encshare

// Serialization round-trip of (h_i0, h_i1): exact coefficients, RNS row count,
// domain flags. pkg/go.mod has no replace for snu-mghe, so run from an app
// module, e.g. (cd logistic_regression/go_inference && go test secure-ensemble/pkg/encshare).

import (
	"bytes"
	"encoding/gob"
	"testing"

	"secure-ensemble/pkg/serialization"

	"github.com/seunghu-kim/snu-mghe/mkckks"
	"github.com/seunghu-kim/snu-mghe/mkrlwe"
	"github.com/ldsec/lattigo/v2/ckks"
	"github.com/ldsec/lattigo/v2/ring"
	"github.com/ldsec/lattigo/v2/rlwe"
)

func params(t *testing.T) mkckks.Parameters {
	p, err := ckks.NewParametersFromLiteral(ckks.ParametersLiteral{
		LogN: 14, LogSlots: 13, // same literal as the data-owner RPC tests
		Q:     []uint64{0x2000000002b0001, 0x800000020001, 0x800000280001},
		P:     []uint64{0x800000df0001, 0x800000f80001},
		Scale: 1 << 47, Sigma: rlwe.DefaultSigma,
	})
	if err != nil {
		t.Fatal(err)
	}
	return mkckks.NewParameters(p)
}

func TestShareSerializationRoundTrip(t *testing.T) {
	pr := params(t)
	kgen := mkckks.NewKeyGenerator(pr)
	sk, pk := kgen.GenKeyPair("owner0")
	_, pkC := kgen.GenKeyPair("client")
	enc, eval := mkckks.NewEncryptor(pr), mkckks.NewEvaluator(pr)
	msg := mkckks.NewMessage(pr)
	ct := eval.AddNew(enc.EncryptMsgNew(msg, pk), enc.EncryptMsgNew(msg, pkC))
	// (sub-maximal levels are covered by snu-mghe/mkckks/encrypted_share_test.go)
	level := ct.Level()
	dec, _ := mkckks.NewDecryptorWithFlooding(pr, mkrlwe.LegacyFloodingConfig())
	sh, err := dec.GenEncryptedShare(ct, sk, pkC)
	if err != nil {
		t.Fatal(err)
	}
	b0, _ := serialization.SerializePoly(sh.H0)
	b1, _ := serialization.SerializePoly(sh.H1)
	got, err := DeserializeShare(Response{H0: b0, H1: b1}, pr.RingQ(), level, false)
	if err != nil {
		t.Fatal(err)
	}
	for k, pair := range [][2]*ring.Poly{{sh.H0, got.H0}, {sh.H1, got.H1}} {
		if len(pair[1].Coeffs) != level+1 {
			t.Fatalf("poly %d: %d rows after round trip, want %d", k, len(pair[1].Coeffs), level+1)
		}
		for i := 0; i <= level; i++ {
			for j := range pair[0].Coeffs[i] {
				if pair[0].Coeffs[i][j] != pair[1].Coeffs[i][j] {
					t.Fatalf("poly %d coefficient (%d,%d) changed", k, i, j)
				}
			}
		}
	}
	// response bytes = 2 polys of (level+1) rows: 2 * (4 + (l+1)*N*8) + gob framing
	t.Logf("level %d, N %d: |h0|=%d |h1|=%d bytes (payload %d each)", level, pr.N(), len(b0), len(b1), 4+(level+1)*pr.N()*8)

	tamper := func(b []byte, f func(raw []byte)) []byte {
		var pb serialization.PolyBytes
		_ = gob.NewDecoder(bytes.NewReader(b)).Decode(&pb)
		f(pb.Value)
		var buf bytes.Buffer
		_ = gob.NewEncoder(&buf).Encode(pb)
		return buf.Bytes()
	}
	bad := map[string][]byte{
		"NTT flag":   tamper(b0, func(r []byte) { r[2] = 1 }),
		"MForm flag": tamper(b0, func(r []byte) { r[3] = 1 }),
		"unreduced":  tamper(b0, func(r []byte) { copy(r[4:12], []byte{0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff}) }),
	}
	for name, b := range bad {
		if _, err := DeserializeShare(Response{H0: b, H1: b1}, pr.RingQ(), level, false); err == nil {
			t.Errorf("%s accepted", name)
		}
	}
	if _, err := DeserializeShare(Response{H0: b0, H1: b1}, pr.RingQ(), level+1, false); err == nil {
		t.Error("wrong level accepted")
	}
}
