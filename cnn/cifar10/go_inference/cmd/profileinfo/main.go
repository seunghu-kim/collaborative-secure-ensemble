// Command profileinfo prints the actual CKKS / multi-key parameters of CIFAR-10 profiles as JSON: the Q and P
// primes, log2 Q/P/QP (and QP as a decimal integer, e.g. for the lattice estimator), and the gadget decomposition
// of snu-mghe (gamma, alpha Q-primes per digit, beta digits, digit sizes). With --keysizes it also generates one
// party's keys (public key, relinearization key, rotation keys of RunnerRotations), serializes them with
// pkg/serialization and reports the sizes (nothing is written to disk).
//
//	go run ./cmd/profileinfo [--keysizes] N16-D80 N16-R24A
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"math/big"
	"os"
	"runtime"

	nn3 "cnn/cifar10/go_inference/experiment"
	ser "secure-ensemble/pkg/serialization"

	"github.com/seunghu-kim/snu-mghe/mkckks"
	"github.com/seunghu-kim/snu-mghe/mkrlwe"
)

func main() {
	keysizes := flag.Bool("keysizes", false, "also generate and serialize one party's evaluation keys and report their sizes")
	flag.Parse()
	if flag.NArg() == 0 {
		fmt.Fprintln(os.Stderr, "usage: profileinfo [--keysizes] PROFILE...")
		os.Exit(2)
	}
	out := map[string]interface{}{}
	for _, name := range flag.Args() {
		params, err := nn3.ProfileParameters(name)
		if err != nil {
			fmt.Fprintln(os.Stderr, "error:", err)
			os.Exit(1)
		}
		q, p := params.RingQ().Modulus, params.RingP().Modulus
		bits := func(m []uint64) ([]float64, float64, *big.Int) {
			var b []float64
			sum, prod := 0.0, big.NewInt(1)
			for _, v := range m {
				b = append(b, math.Log2(float64(v)))
				sum += math.Log2(float64(v))
				prod.Mul(prod, new(big.Int).SetUint64(v))
			}
			return b, sum, prod
		}
		qb, lq, Q := bits(q)
		pb, lp, P := bits(p)
		alpha, beta := params.Alpha(), params.Beta(params.MaxLevel())
		var digits []float64
		for i := 0; i < beta; i++ {
			s := 0.0
			for j := i * alpha; j < (i+1)*alpha && j < len(q); j++ {
				s += qb[j]
			}
			digits = append(digits, s)
		}
		rec := map[string]interface{}{"logN": params.LogN(), "logSlots": params.LogSlots(), "log2Delta": math.Log2(params.Scale()),
			"Q": q, "P": p, "Q_bits": qb, "P_bits": pb, "log2Q": lq, "log2P": lp, "log2QP": lq + lp,
			"QP_decimal": new(big.Int).Mul(Q, P).String(), "maxLevel": params.MaxLevel(), "gamma": params.Gamma(),
			"alpha_Q_primes_per_digit": alpha, "beta_digits": beta, "digit_bits": digits, "sigma": params.Sigma(),
			"rotations": nn3.RunnerRotations()}
		if *keysizes {
			kg := mkckks.NewKeyGenerator(params)
			sk, pk := kg.GenKeyPair("p0")
			pkB, _ := ser.SerializePublicKey(pk)
			rlkB, _ := ser.SerializeRelinearizationKey(kg.GenRelinearizationKey(sk))
			seen := map[int]bool{}
			rotTotal := 0
			var rotEach []int
			for _, r := range nn3.RunnerRotations() {
				if seen[r] {
					continue
				}
				seen[r] = true
				b, _ := ser.SerializeRotationKey(kg.GenRotationKey(r, sk))
				rotEach = append(rotEach, len(b))
				rotTotal += len(b)
			}
			enc := mkckks.NewEncryptor(params)
			ct := map[int]int{}
			for _, lvl := range []int{params.MaxLevel(), 2} {
				idset := mkrlwe.NewIDSet()
				idset.Add("p0")
				c := mkckks.NewCiphertext(params, idset, lvl, params.Scale())
				enc.EncryptPtxt(enc.EncodeMsgNew(mkckks.NewMessage(params)), pk, c)
				b, _ := ser.SerializeCiphertext(c)
				ct[lvl] = len(b)
			}
			polyQP := (params.QCount() + params.PCount()) * params.N() * 8
			rec["keys"] = map[string]interface{}{
				"structure": "switching key = beta PolyQP (the CRS part is not stored); rotation key = 1 switching key; " +
					"relinearization key = 3 switching keys; public key = 2 PolyQP",
				"polyQP_bytes": polyQP, "public_key_bytes": len(pkB), "relinearization_key_bytes": len(rlkB),
				"rotation_offsets": len(seen), "rotation_key_bytes_each": rotEach, "rotation_keys_bytes": rotTotal,
				"public_relin_rotation_keys_bytes_per_party": len(pkB) + len(rlkB) + rotTotal,
				"structural_estimate_bytes":                  polyQP * (2 + 3*beta + len(seen)*beta),
				"fresh_ciphertext_bytes_by_level":            ct}
			runtime.GC()
		}
		out[name] = rec
	}
	b, _ := json.MarshalIndent(out, "", " ")
	fmt.Println(string(b))
}
