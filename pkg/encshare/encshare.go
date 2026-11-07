// Package encshare wires the encrypted partial-decryption response (R1-3 v4)
// into the applications: data owners return
//
//	h_i0 = c_i*s_i + phi_i + r_i0,  h_i1 = r_i1,  (r_i0, r_i1) <- Enc_pkC(0) fresh per request,
//
// and the CSP returns (c0 + sum_i h_i0, cC + sum_i h_i1) to the client.
// The raw share d_i, the noise phi_i, the zero encryption (r_i0, r_i1) and its
// randomness never leave OwnerRespond; only the two serialized polynomials do.
// See snu-mghe/mkrlwe/encrypted_share.go for the algebra and representation.
package encshare

import (
	"bytes"
	"crypto/sha256"
	"encoding/gob"
	"fmt"
	"math/bits"
	"sync"
	"time"

	"secure-ensemble/pkg/serialization"

	"github.com/seunghu-kim/snu-mghe/mkckks"
	"github.com/seunghu-kim/snu-mghe/mkrlwe"
	"github.com/ldsec/lattigo/v2/ring"
)

// PublicKeyCache caches deserialized client public keys by the SHA-256 of
// their serialization. Only public keys are cached, never zero encryptions.
// The zero value is ready to use.
type PublicKeyCache struct {
	mu sync.Mutex
	m  map[[32]byte]*mkrlwe.PublicKey
}

func NewPublicKeyCache() *PublicKeyCache {
	return &PublicKeyCache{m: map[[32]byte]*mkrlwe.PublicKey{}}
}

// Get returns the public key serialized in data, deserializing it on first use.
func (c *PublicKeyCache) Get(data []byte, params mkrlwe.Parameters) (*mkrlwe.PublicKey, error) {
	if len(data) == 0 {
		return nil, fmt.Errorf("encshare: request carries no client public key")
	}
	h := sha256.Sum256(data)
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.m == nil {
		c.m = map[[32]byte]*mkrlwe.PublicKey{}
	}
	if pk, ok := c.m[h]; ok {
		return pk, nil
	}
	pk, err := serialization.DeserializePublicKey(data, params)
	if err != nil {
		return nil, fmt.Errorf("encshare: client public key: %v", err)
	}
	c.m[h] = pk
	return pk, nil
}

// ClientKeyID returns the party ID recorded in a serialized public key.
func ClientKeyID(data []byte) (string, error) {
	var pkb serialization.PublicKeyBytes
	if err := gob.NewDecoder(bytes.NewReader(data)).Decode(&pkb); err != nil {
		return "", fmt.Errorf("encshare: client public key: %v", err)
	}
	if pkb.ID == "" || pkb.ID == "0" {
		return "", fmt.Errorf("encshare: invalid client key ID %q", pkb.ID)
	}
	return pkb.ID, nil
}

// OwnerTiming splits the owner-side cost of one response.
type OwnerTiming struct {
	Deserialize time.Duration // evaluated ciphertext + (cached) client key
	Share       time.Duration // c_i*s_i + phi_i
	ZeroEnc     time.Duration // fresh Enc_pkC(0) and addition
	Serialize   time.Duration
}

// OwnerRespond is the complete data-owner handler body: it deserializes the
// evaluated ciphertext, computes the flooded share with cfg, re-encrypts it
// under the client key carried by the request and returns the serialized
// (h_i0, h_i1). A fresh decryptor and encryptor are used per call.
func OwnerRespond(params mkckks.Parameters, cfg mkrlwe.FloodingConfig, sk *mkrlwe.SecretKey,
	ctBytes, clientPK []byte, cache *PublicKeyCache) (h0, h1 []byte, tm OwnerTiming, err error) {

	t0 := time.Now()
	ct, err := serialization.DeserializeCiphertext(ctBytes, params)
	if err != nil {
		return nil, nil, tm, fmt.Errorf("encshare: evaluated ciphertext: %v", err)
	}
	pkC, err := cache.Get(clientPK, params.Parameters)
	if err != nil {
		return nil, nil, tm, err
	}
	tm.Deserialize = time.Since(t0)

	t1 := time.Now()
	dec, err := mkckks.NewDecryptorWithFlooding(params, cfg)
	if err != nil {
		return nil, nil, tm, fmt.Errorf("encshare: invalid flooding configuration: %v", err)
	}
	if _, ok := ct.Value[sk.ID]; !ok {
		return nil, nil, tm, fmt.Errorf("encshare: ciphertext has no component for %q", sk.ID)
	}
	if pkC.ID == sk.ID || pkC.ID == "0" {
		return nil, nil, tm, fmt.Errorf("encshare: client key ID %q is not a client component", pkC.ID)
	}
	d := dec.GenShare(ct, sk)
	tm.Share = time.Since(t1)

	t2 := time.Now()
	sh, err := dec.EncryptShareForClient(ct, d, pkC)
	if err != nil {
		return nil, nil, tm, err
	}
	tm.ZeroEnc = time.Since(t2)

	t3 := time.Now()
	if h0, err = serialization.SerializePoly(sh.H0); err != nil {
		return nil, nil, tm, err
	}
	if h1, err = serialization.SerializePoly(sh.H1); err != nil {
		return nil, nil, tm, err
	}
	tm.Serialize = time.Since(t3)
	return h0, h1, tm, nil
}

// Response is one owner's serialized (h_i0, h_i1) as received by the CSP.
type Response struct {
	H0, H1 []byte
}

// DeserializeShare decodes (h_i0, h_i1), requiring exactly level+1 RNS rows of
// degree N, in the coefficient/NTT domain given by isNTT and non-Montgomery.
func DeserializeShare(r Response, ringQ *ring.Ring, level int, isNTT bool) (*mkrlwe.EncryptedShare, error) {
	h0, err := deserializePolyAtLevel(r.H0, ringQ, level, isNTT)
	if err != nil {
		return nil, fmt.Errorf("h0: %v", err)
	}
	h1, err := deserializePolyAtLevel(r.H1, ringQ, level, isNTT)
	if err != nil {
		return nil, fmt.Errorf("h1: %v", err)
	}
	return &mkrlwe.EncryptedShare{H0: h0, H1: h1}, nil
}

func deserializePolyAtLevel(data []byte, ringQ *ring.Ring, level int, isNTT bool) (*ring.Poly, error) {
	var pb serialization.PolyBytes
	if err := gob.NewDecoder(bytes.NewReader(data)).Decode(&pb); err != nil {
		return nil, err
	}
	raw := pb.Value
	if len(raw) < 4 || int(raw[0]) != bits.Len(uint(ringQ.N))-1 || int(raw[1]) != level+1 {
		return nil, fmt.Errorf("polynomial header does not match N=%d, level %d", ringQ.N, level)
	}
	if want := 4 + (level+1)*ringQ.N*8; len(raw) != want {
		return nil, fmt.Errorf("polynomial has %d bytes, expected %d", len(raw), want)
	}
	if (raw[2] == 1) != isNTT || raw[3] == 1 {
		return nil, fmt.Errorf("polynomial domain flags (NTT=%d, MForm=%d) do not match the ciphertext", raw[2], raw[3])
	}
	p := new(ring.Poly) // nil Coeffs: DecodePolyNew allocates exactly level+1 rows
	if _, err := p.DecodePolyNew(raw); err != nil {
		return nil, err
	}
	for i := 0; i <= level; i++ {
		qi := ringQ.Modulus[i]
		for _, c := range p.Coeffs[i] {
			if c >= qi {
				return nil, fmt.Errorf("coefficient not reduced modulo q_%d", i)
			}
		}
	}
	return p, nil
}

// Aggregate is the CSP side: it deserializes every owner response and returns
// a new ciphertext (c0 + sum h_i0, cC + sum h_i1) with components "0" and
// clientID only. ct is not modified.
func Aggregate(params mkckks.Parameters, ct *mkckks.Ciphertext, responses map[string]Response, clientID string) (*mkckks.Ciphertext, error) {
	level := ct.Level()
	isNTT := ct.Value["0"].IsNTT
	shares := make(map[string]*mkrlwe.EncryptedShare, len(responses))
	for id, r := range responses {
		sh, err := DeserializeShare(r, params.RingQ(), level, isNTT)
		if err != nil {
			return nil, fmt.Errorf("encshare: response of %s: %v", id, err)
		}
		shares[id] = sh
	}
	return mkckks.NewDecryptor(params).AggregateEncryptedShares(ct, shares, clientID)
}
