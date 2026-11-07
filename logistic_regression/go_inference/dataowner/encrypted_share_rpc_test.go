package dataowner

// R1-3 v4 regression tests for the data-owner decryption RPCs:
//   - the raw-share RPC PerformPartialDecryptionShare is no longer served;
//   - PerformEncryptedPartialDecryptionShare returns only (party_id, h0, h1),
//     with h_i at the ciphertext level, fresh per request, and the aggregate
//     (c0 + h0, cC + h1) decrypts correctly with the client key alone.
// Implementation tests only; not evidence of a security property.

import (
	"context"
	"math"
	"testing"
	"time"

	pb "logistic_regression/go_inference/proto"
	"secure-ensemble/pkg/encshare"
	"secure-ensemble/pkg/serialization"

	"github.com/seunghu-kim/snu-mghe/mkckks"
	"github.com/seunghu-kim/snu-mghe/mkrlwe"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
)

func TestRawShareRPCDisabled(t *testing.T) {
	_, client := startOwner(t)
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	resp, err := client.PerformPartialDecryptionShare(ctx, &pb.PartialDecryptionRequest{PartyId: "owner0", EncryptedResult: []byte("x")})
	if err == nil {
		t.Fatalf("raw-share RPC answered: %v", resp)
	}
	if status.Code(err) != codes.Unimplemented {
		t.Fatalf("raw-share RPC returned %v, want codes.Unimplemented", err)
	}
}

func TestEncryptedShareRPC(t *testing.T) {
	owner, client := startOwner(t)
	params := owner.mkParams
	kgen := mkckks.NewKeyGenerator(params)
	owner.sk, owner.pk = kgen.GenKeyPair(owner.ownerID) // owner key only; rotation keys not needed here
	skC, pkC := kgen.GenKeyPair("client")

	// ct = Enc_pk_owner(m) + Enc_pkC(m') has components {"0", owner, client}
	enc := mkckks.NewEncryptor(params)
	m1, m2 := mkckks.NewMessage(params), mkckks.NewMessage(params)
	for i := range m1.Value {
		m1.Value[i] = complex(0.25*math.Sin(float64(i)), 0)
		m2.Value[i] = complex(0.5, 0)
	}
	ct := (mkckks.NewEvaluator(params)).AddNew(enc.EncryptMsgNew(m1, owner.pk), enc.EncryptMsgNew(m2, pkC))
	ctBytes, err := serialization.SerializeCiphertext(ct)
	if err != nil {
		t.Fatal(err)
	}
	pkBytes, err := serialization.SerializePublicKey(pkC)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	req := &pb.PartialDecryptionRequest{PartyId: owner.ownerID, EncryptedResult: ctBytes, ClientPublicKey: pkBytes}
	r1, err := client.PerformEncryptedPartialDecryptionShare(ctx, req)
	if err != nil {
		t.Fatal(err)
	}
	r2, err := client.PerformEncryptedPartialDecryptionShare(ctx, req)
	if err != nil {
		t.Fatal(err)
	}

	// the response message carries exactly party_id, h0, h1
	fields := r1.ProtoReflect().Descriptor().Fields()
	if fields.Len() != 3 || fields.ByName("party_id") == nil || fields.ByName("h0") == nil || fields.ByName("h1") == nil {
		t.Fatalf("unexpected response fields: %v", fields)
	}
	if r1.PartyId != owner.ownerID || len(r1.H0) == 0 || len(r1.H1) == 0 {
		t.Fatal("incomplete response")
	}
	level := ct.Level()
	s1, err := encshare.DeserializeShare(encshare.Response{H0: r1.H0, H1: r1.H1}, params.RingQ(), level, ct.Value["0"].IsNTT)
	if err != nil {
		t.Fatal(err)
	}
	s2, err := encshare.DeserializeShare(encshare.Response{H0: r2.H0, H1: r2.H1}, params.RingQ(), level, ct.Value["0"].IsNTT)
	if err != nil {
		t.Fatal(err)
	}
	same := true
	for j := range s1.H1.Coeffs[0] {
		if s1.H1.Coeffs[0][j] != s2.H1.Coeffs[0][j] {
			same = false
			break
		}
	}
	if same {
		t.Fatal("two requests returned the same h1: zero encryption reused")
	}
	// strict level check: a share at a different level is rejected
	if _, err := encshare.DeserializeShare(encshare.Response{H0: r1.H0, H1: r1.H1}, params.RingQ(), level-1, ct.Value["0"].IsNTT); err == nil {
		t.Fatal("share accepted at the wrong level")
	}

	out, err := encshare.Aggregate(params, ct, map[string]encshare.Response{owner.ownerID: {H0: r1.H0, H1: r1.H1}}, "client")
	if err != nil {
		t.Fatal(err)
	}
	skSet := mkrlwe.NewSecretKeySet()
	skSet.AddSecretKey(skC)
	got := mkckks.NewDecryptor(params).Decrypt(out, skSet)
	maxErr := 0.0
	for i := range got.Value {
		maxErr = math.Max(maxErr, math.Abs(real(got.Value[i])-real(m1.Value[i]+m2.Value[i])))
	}
	if maxErr > 1e-6 {
		t.Fatalf("client decryption error %g", maxErr)
	}

	// a request without the client key is refused
	if _, err := client.PerformEncryptedPartialDecryptionShare(ctx, &pb.PartialDecryptionRequest{PartyId: owner.ownerID, EncryptedResult: ctBytes}); err == nil {
		t.Fatal("request without client public key answered")
	}
	// a client key equal to the owner's own ID is refused
	ownPk, _ := serialization.SerializePublicKey(owner.pk)
	if _, err := client.PerformEncryptedPartialDecryptionShare(ctx, &pb.PartialDecryptionRequest{PartyId: owner.ownerID, EncryptedResult: ctBytes, ClientPublicKey: ownPk}); err == nil {
		t.Fatal("owner key accepted as client key")
	}
}
