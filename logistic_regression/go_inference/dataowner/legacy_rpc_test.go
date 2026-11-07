package dataowner

// Regression tests: the legacy noise-free PerformPartialDecryption RPC must not
// be reachable through gRPC, and the share RPC must refuse invalid flooding.

import (
	"context"
	"math"
	"net"
	"testing"
	"time"

	pb "logistic_regression/go_inference/proto"
	"secure-ensemble/pkg/logistic"

	"github.com/seunghu-kim/snu-mghe/mkckks"
	"github.com/seunghu-kim/snu-mghe/mkrlwe"
	"github.com/ldsec/lattigo/v2/ckks"
	"github.com/ldsec/lattigo/v2/rlwe"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/status"
)

func testParams(t *testing.T) mkckks.Parameters {
	p, err := ckks.NewParametersFromLiteral(ckks.ParametersLiteral{
		LogN: 14, LogSlots: 13,
		Q:     []uint64{0x2000000002b0001, 0x800000020001, 0x800000280001},
		P:     []uint64{0x800000df0001, 0x800000f80001},
		Scale: 1 << 47, Sigma: rlwe.DefaultSigma,
	})
	if err != nil {
		t.Fatal(err)
	}
	return mkckks.NewParameters(p)
}

func startOwner(t *testing.T) (*DataOwner, pb.DataOwnerServiceClient) {
	params := testParams(t)
	owner, err := NewDataOwner("owner0", "heart_disease", params, logistic.BatchConfig{FeatureDim: 13, SampleCount: 61, FeaturePad: 16, SamplePad: 64}, "127.0.0.1:1")
	if err != nil {
		t.Fatal(err)
	}
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	srv := grpc.NewServer()
	pb.RegisterDataOwnerServiceServer(srv, NewDataOwnerServer(owner))
	go srv.Serve(lis)
	t.Cleanup(srv.Stop)
	conn, err := grpc.Dial(lis.Addr().String(), grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { conn.Close() })
	return owner, pb.NewDataOwnerServiceClient(conn)
}

func TestLegacyPartialDecryptionRPCDisabled(t *testing.T) {
	_, client := startOwner(t)
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	resp, err := client.PerformPartialDecryption(ctx, &pb.PartialDecryptionRequest{PartyId: "owner0", EncryptedResult: []byte("x")})
	if err == nil {
		t.Fatalf("legacy noise-free RPC answered: %v", resp)
	}
	if status.Code(err) != codes.Unimplemented {
		t.Fatalf("legacy RPC returned %v, want codes.Unimplemented", err)
	}
}

func TestFloodingConfigDefaultsAndValidation(t *testing.T) {
	owner, _ := startOwner(t)
	if got := owner.FloodingConfig(); got != mkrlwe.LegacyFloodingConfig() {
		t.Fatalf("default flooding %v, want legacy", got)
	}
	for _, bad := range []mkrlwe.FloodingConfig{
		{},
		{Distribution: mkrlwe.FloodingGaussianWide, Sigma: math.NaN(), Bound: 10},
		{Distribution: mkrlwe.FloodingGaussianLegacy, Sigma: 1 << 30, Bound: 1 << 31},
	} {
		if err := owner.SetFloodingConfig(bad); err == nil {
			t.Errorf("SetFloodingConfig accepted %+v", bad)
		}
	}
	if owner.FloodingConfig() != mkrlwe.LegacyFloodingConfig() {
		t.Fatal("rejected configuration modified the owner state")
	}
	good := mkrlwe.WideGaussianFloodingConfig(30, 6)
	if err := owner.SetFloodingConfig(good); err != nil || owner.FloodingConfig() != good {
		t.Fatalf("SetFloodingConfig(%v): %v", good, err)
	}
	// exact discrete Gaussian (CKS20), untruncated; an explicit tail cut is refused
	exact := mkrlwe.ExactDiscreteGaussianFloodingConfigPow2(45)
	if err := owner.SetFloodingConfig(exact); err != nil || owner.FloodingConfig() != exact {
		t.Fatalf("SetFloodingConfig(%v): %v", exact, err)
	}
	cut := exact
	cut.Bound = 6 << 45
	if err := owner.SetFloodingConfig(cut); err == nil || owner.FloodingConfig() != exact {
		t.Fatalf("SetFloodingConfig accepted a truncated exact Gaussian")
	}
}
