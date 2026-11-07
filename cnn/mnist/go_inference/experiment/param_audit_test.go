package mnist_ensemble

// R1-3 parameter audit (diagnostic only) on the REAL MNIST gRPC path.
//
//	PARAM_AUDIT=1 go test -run TestParamAuditMNIST -v -timeout 0
//
// Two independent end-to-end executions (fresh keys and randomness, same
// models and the first two test inputs, production legacy flooding). For each
// evaluated ciphertext we report exact centered coefficient-domain values:
//
//	run_diff : full-key phase(run A) - full-key phase(run B)   (random part only)
//	phi_i    : d_i - c_i*s_i                (per owner)
//	eps_i    : phase_C(h_i0 - d_i, h_i1)    (per owner)
//	sum_phi, sum_eps (aggregated), and the decoded score error vs the
//	HE-friendly plaintext reference (plainScores, used slots 0..9).
//
// A coefficient-domain TOTAL error needs a slot-wise plaintext replay of the
// masked fc1/fc2 circuit over all 8192 slots, which is not implemented here.
// Secret keys are read by reflection (ground-truth harness only).

import (
	"fmt"
	"math"
	"math/big"
	"os"
	"testing"

	"cnn/mnist/go_inference/client"
	"secure-ensemble/pkg/encshare"
	serA "secure-ensemble/pkg/serialization"

	"github.com/seunghu-kim/snu-mghe/mkckks"
	"github.com/seunghu-kim/snu-mghe/mkrlwe"
	"github.com/ldsec/lattigo/v2/ring"
)

func maCentered(ringQ *ring.Ring, level int, p *ring.Poly) []*big.Int {
	Q := big.NewInt(1)
	for i := 0; i <= level; i++ {
		Q.Mul(Q, new(big.Int).SetUint64(ringQ.Modulus[i]))
	}
	half := new(big.Int).Rsh(Q, 1)
	crt := make([]*big.Int, level+1)
	for i := 0; i <= level; i++ {
		qi := new(big.Int).SetUint64(ringQ.Modulus[i])
		Qi := new(big.Int).Quo(Q, qi)
		inv := new(big.Int).ModInverse(new(big.Int).Mod(Qi, qi), qi)
		crt[i] = inv.Mul(inv, Qi)
	}
	out := make([]*big.Int, ringQ.N)
	term := new(big.Int)
	for j := range out {
		acc := new(big.Int)
		for i := 0; i <= level; i++ {
			term.SetUint64(p.Coeffs[i][j] % ringQ.Modulus[i])
			term.Mul(term, crt[i])
			acc.Add(acc, term)
		}
		acc.Mod(acc, Q)
		if acc.Cmp(half) > 0 {
			acc.Sub(acc, Q)
		}
		out[j] = acc
	}
	return out
}

type maStat struct{ max, l2, rms, maxSub, l2Sub float64 }

func maStats(v []*big.Int, gap int) maStat {
	var mx, ss, mxs, sss float64
	for j, x := range v {
		f, _ := new(big.Float).SetInt(x).Float64()
		f = math.Abs(f)
		mx = math.Max(mx, f)
		ss += f * f
		if j%gap == 0 {
			mxs = math.Max(mxs, f)
			sss += f * f
		}
	}
	return maStat{mlg(mx), mlg(math.Sqrt(ss)), mlg(math.Sqrt(ss / float64(len(v)))), mlg(mxs), mlg(math.Sqrt(sss))}
}

func maSub(a, b []*big.Int) []*big.Int {
	o := make([]*big.Int, len(a))
	for i := range a {
		o[i] = new(big.Int).Sub(a[i], b[i])
	}
	return o
}

func maAdd(a, b []*big.Int) []*big.Int {
	o := make([]*big.Int, len(a))
	for i := range a {
		o[i] = new(big.Int).Add(a[i], b[i])
	}
	return o
}

func maShareErrors(t *testing.T, p mkckks.Parameters, ct *mkckks.Ciphertext, sk, skC *mkrlwe.SecretKey,
	pkC *mkrlwe.PublicKey, cfg mkrlwe.FloodingConfig) (phi, eps []*big.Int, sh *mkrlwe.EncryptedShare) {
	ringQ := p.RingQ()
	l := ct.Level()
	dec, err := mkckks.NewDecryptorWithFlooding(p, cfg)
	if err != nil {
		t.Fatal(err)
	}
	d := dec.GenShare(ct, sk)
	cs := ringQ.NewPolyLvl(l)
	ringQ.NTTLvl(l, ct.Value[sk.ID], cs)
	ringQ.MulCoeffsMontgomeryLvl(l, cs, sk.Value.Q, cs)
	ringQ.InvNTTLvl(l, cs, cs)
	phi = maSub(maCentered(ringQ, l, d), maCentered(ringQ, l, cs))
	dCopy := ringQ.NewPolyLvl(l)
	ring.CopyValuesLvl(l, d, dCopy)
	if sh, err = dec.EncryptShareForClient(ct, d, pkC); err != nil {
		t.Fatal(err)
	}
	ids := mkrlwe.NewIDSet()
	ids.Add(skC.ID)
	z := mkckks.NewCiphertext(p, ids, l, ct.Scale)
	ringQ.SubLvl(l, sh.H0, dCopy, z.Value["0"])
	ring.CopyValuesLvl(l, sh.H1, z.Value[skC.ID])
	s := mkrlwe.NewSecretKeySet()
	s.AddSecretKey(skC)
	eps = maCentered(ringQ, l, mkckks.NewDecryptor(p).DecryptToPtxt(z, s))
	return
}

func TestParamAuditMNIST(t *testing.T) {
	if os.Getenv("PARAM_AUDIT") != "1" {
		t.Skip("set PARAM_AUDIT=1")
	}
	const nIn = 2
	cfg := mkrlwe.LegacyFloodingConfig()
	config := ExperimentConfig{NumDataOwners: 2, NumTestSamples: nIn, Distribution: "balanced"}
	var models []mnistModel
	for i := 0; i < config.NumDataOwners; i++ {
		w1, b1, w2, b2, err := loadModelParams(config, i)
		if err != nil {
			t.Fatal(err)
		}
		models = append(models, mnistModel{w1, w2, b1, b2})
	}
	loader, _ := client.NewClient("loader", setupParameters(), "127.0.0.1:1")
	var inputs [][]float64
	var plain [][]float64
	for i := 0; i < nIn; i++ {
		x, _, err := loader.LoadTestData(i)
		if err != nil {
			t.Fatal(err)
		}
		inputs = append(inputs, x)
		plain = append(plain, plainScores(models, x))
	}
	t.Logf("CSV,app,profile,n,output,run,quantity,unit,level,logscale,max_log2,l2_log2,rms_log2,sub_max_log2,sub_l2_log2,note")
	for _, profile := range []string{"MNIST-runner", "MNIST-N15-D60"} {
		mkParams := mnistCandidateParams(t, profile)
		ringQ := mkParams.RingQ()
		gap := mkParams.N() / 2 / mkParams.Slots()
		var phases [2][][]*big.Int
		var cts [2][]*mkckks.Ciphertext
		for run := 0; run < 2; run++ {
			r := runMNISTEncrypted(t, config, mkParams, cfg, inputs)
			if len(r.evalCts) != nIn {
				t.Fatalf("captured %d evaluated ciphertexts", len(r.evalCts))
			}
			sks := make([]*mkrlwe.SecretKey, len(r.owners))
			for i, o := range r.owners {
				sks[i] = mnistClientSK(o)
			}
			skC := mnistClientSK(r.cl)
			pkC, err := serA.DeserializePublicKey(r.pkBytes, mkParams.Parameters)
			if err != nil {
				t.Fatal(err)
			}
			all := mkrlwe.NewSecretKeySet()
			all.AddSecretKey(skC)
			for _, sk := range sks {
				all.AddSecretKey(sk)
			}
			dc := mkckks.NewDecryptor(mkParams)
			for in, ct := range r.evalCts {
				l := ct.Level()
				emit := func(q, unit string, s maStat, note string) {
					t.Logf("CSV,MNIST,%s,2,input%d,%d,%s,%s,%d,%.6f,%.3f,%.3f,%.3f,%.3f,%.3f,%s", profile, in, run, q, unit, l, math.Log2(ct.Scale),
						s.max, s.l2, s.rms, s.maxSub, s.l2Sub, note)
				}
				ph := maCentered(ringQ, l, dc.DecryptToPtxt(ct, all))
				phases[run] = append(phases[run], ph)
				cts[run] = append(cts[run], ct)
				v := dc.Decrypt(ct, all).Value
				mx, ss := 0.0, 0.0
				for c := 0; c < 10; c++ {
					e := math.Abs(real(v[c]) - plain[in][c])
					mx = math.Max(mx, e)
					ss += e * e
				}
				t.Logf("CSV,MNIST,%s,2,input%d,%d,eval_decoded,slot;scores 0..9,%d,%.6f,%.3f,,%.3f,,,keys=%d;exact_scale=%.17g", profile, in, run, l,
					math.Log2(ct.Scale), mlg(mx), mlg(math.Sqrt(ss/10)), len(ct.Value)-1, ct.Scale)
				sumPhi := make([]*big.Int, len(ph))
				sumEps := make([]*big.Int, len(ph))
				for j := range sumPhi {
					sumPhi[j], sumEps[j] = new(big.Int), new(big.Int)
				}
				resp := map[string]encshare.Response{}
				for i, sk := range sks {
					phi, eps, sh := maShareErrors(t, mkParams, ct, sk, skC, pkC, cfg)
					if i == 0 {
						emit("phi_owner0", "per-coefficient;one owner", maStats(phi, gap), mcfg(cfg))
						emit("eps_owner0", "per-coefficient;one owner", maStats(eps, gap),
							fmt.Sprintf("analytic rms 3.2*sqrt(1+N)=2^%.3f", math.Log2(3.2*math.Sqrt(1+float64(mkParams.N())))))
					}
					sumPhi, sumEps = maAdd(sumPhi, phi), maAdd(sumEps, eps)
					b0, _ := serA.SerializePoly(sh.H0)
					b1, _ := serA.SerializePoly(sh.H1)
					resp[sk.ID] = encshare.Response{H0: b0, H1: b1}
				}
				emit("sum_phi", "per-coefficient;aggregated over 2 owners", maStats(sumPhi, gap), "")
				emit("sum_eps", "per-coefficient;aggregated over 2 owners", maStats(sumEps, gap), "")
				agg, err := encshare.Aggregate(mkParams, ct, resp, skC.ID)
				if err != nil {
					t.Fatal(err)
				}
				sC := mkrlwe.NewSecretKeySet()
				sC.AddSecretKey(skC)
				phC := maCentered(ringQ, l, dc.DecryptToPtxt(agg, sC))
				chk := maSub(maSub(phC, ph), maAdd(sumPhi, sumEps))
				ok := true
				for _, x := range chk {
					if x.Sign() != 0 {
						ok = false
						break
					}
				}
				if !ok {
					t.Errorf("%s input%d: client phase != full phase + sum phi + sum eps", profile, in)
				}
				vC := dc.Decrypt(agg, sC).Value
				mx, ss = 0.0, 0.0
				for c := 0; c < 10; c++ {
					e := math.Abs(real(vC[c]) - plain[in][c])
					mx = math.Max(mx, e)
					ss += e * e
				}
				t.Logf("CSV,MNIST,%s,2,input%d,%d,client_decoded,slot;scores 0..9,%d,%.6f,%.3f,,%.3f,,,decomposition_exact=%v", profile, in, run, l,
					math.Log2(agg.Scale), mlg(mx), mlg(math.Sqrt(ss/10)), ok)
			}
		}
		for in := 0; in < nIn; in++ {
			a, b := cts[0][in], cts[1][in]
			if a.Level() != b.Level() || a.Scale != b.Scale {
				t.Errorf("%s input%d: runs differ in level/scale", profile, in)
			}
			s := maStats(maSub(phases[0][in], phases[1][in]), gap)
			t.Logf("CSV,MNIST,%s,2,input%d,A-B,run_diff,per-coefficient;independent executions,%d,%.6f,%.3f,%.3f,%.3f,%.3f,%.3f,fresh keys+randomness",
				profile, in, a.Level(), math.Log2(a.Scale), s.max, s.l2, s.rms, s.maxSub, s.l2Sub)
		}
	}
}
