package experiments

// R1-3 parameter audit (diagnostic only) on the REAL LR gRPC path.
//
//	PARAM_AUDIT=1 go test -run TestParamAuditLR -v -timeout 0
//
// Two independent end-to-end executions (fresh keys and randomness, same data
// and models, production legacy flooding). For each evaluated ciphertext
// (soft / logit) we report exact centered coefficient-domain errors:
//
//	eval_total : full-key phase - Encode256(HE-friendly plaintext reference over ALL slots)
//	run_diff   : full-key phase(run A) - full-key phase(run B)
//	phi_i      : d_i - c_i*s_i                      (per owner, legacy flooding)
//	eps_i      : phase_C(h_i0 - d_i, h_i1)          (per owner, fresh Enc_pkC(0))
//	client_total: phase_C(aggregate) - Encode256(reference) = eval_total + sum phi + sum eps
//
// plus decoded-slot errors against the same reference. The plaintext reference
// replays the CSP circuit slot-wise (product, rotate-and-sum, intercept,
// 1/scaling, degree-15 polynomial, ensemble). Secret keys are read by
// reflection (ground-truth harness only). Diagnostic evidence, not bounds.

import (
	"encoding/json"
	"fmt"
	"math"
	"math/big"
	"math/bits"
	"os"
	"path/filepath"
	"testing"

	"secure-ensemble/pkg/encshare"
	"secure-ensemble/pkg/logistic"
	"secure-ensemble/pkg/serialization"

	"github.com/seunghu-kim/snu-mghe/mkckks"
	"github.com/seunghu-kim/snu-mghe/mkrlwe"
	"github.com/ldsec/lattigo/v2/ckks"
	"github.com/ldsec/lattigo/v2/ring"
)

func paCentered(ringQ *ring.Ring, level int, p *ring.Poly) []*big.Int {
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

type paStat struct{ max, l2, rms, maxSub, l2Sub float64 }

func paStats(v []*big.Int, gap int) paStat {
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
	return paStat{lg2(mx), lg2(math.Sqrt(ss)), lg2(math.Sqrt(ss / float64(len(v)))), lg2(mxs), lg2(math.Sqrt(sss))}
}

func paSub(a, b []*big.Int) []*big.Int {
	o := make([]*big.Int, len(a))
	for i := range a {
		o[i] = new(big.Int).Sub(a[i], b[i])
	}
	return o
}

func paAdd(a, b []*big.Int) []*big.Int {
	o := make([]*big.Int, len(a))
	for i := range a {
		o[i] = new(big.Int).Add(a[i], b[i])
	}
	return o
}

func paCKKS(t *testing.T, p mkckks.Parameters) ckks.Parameters {
	cp, err := ckks.NewParametersFromLiteral(ckks.ParametersLiteral{LogN: p.LogN(), LogSlots: p.LogSlots(),
		Q: p.RingQ().Modulus, P: p.RingP().Modulus, Scale: p.Scale(), Sigma: p.Sigma()})
	if err != nil {
		t.Fatal(err)
	}
	return cp
}

// paEncodeRef encodes v (all slots) at (level, scale) with a 256-bit encoder.
func paEncodeRef(cp ckks.Parameters, enc ckks.EncoderBigComplex, v []complex128, level int, scale float64) *ring.Poly {
	pt := ckks.NewPlaintext(cp, level, scale)
	bv := make([]*ring.Complex, len(v))
	for i, x := range v {
		bv[i] = ring.NewComplex(ring.NewFloat(real(x), 256), ring.NewFloat(imag(x), 256))
	}
	enc.Encode(pt, bv, cp.LogSlots())
	return pt.Value
}

// paShareErrors returns phi_i = d_i - c_i*s_i and eps_i = phase_C(h_i0 - d_i, h_i1)
// (centered) for one owner, and the encrypted share.
func paShareErrors(t *testing.T, p mkckks.Parameters, ct *mkckks.Ciphertext, sk, skC *mkrlwe.SecretKey,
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
	ringQ.MulCoeffsMontgomeryLvl(l, cs, sk.Value.Q, cs) // sk is NTT+Montgomery
	ringQ.InvNTTLvl(l, cs, cs)
	phi = paSub(paCentered(ringQ, l, d), paCentered(ringQ, l, cs))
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
	eps = paCentered(ringQ, l, mkckks.NewDecryptor(p).DecryptToPtxt(z, s))
	return
}

func paSlotErr(got, want []complex128, n int) (float64, float64) {
	mx, ss := 0.0, 0.0
	for i := 0; i < n; i++ {
		e := math.Abs(real(got[i]) - real(want[i]))
		mx = math.Max(mx, e)
		ss += e * e
	}
	return lg2(mx), lg2(math.Sqrt(ss / float64(n)))
}

func TestParamAuditLR(t *testing.T) {
	if os.Getenv("PARAM_AUDIT") != "1" {
		t.Skip("set PARAM_AUDIT=1")
	}
	dataset := "heart_disease"
	cfg := mkrlwe.LegacyFloodingConfig() // production setting
	t.Logf("CSV,app,profile,n,output,run,quantity,unit,level,logscale,max_log2,l2_log2,rms_log2,sub_max_log2,sub_l2_log2,note")
	for _, n := range []int{2, 5} {
		config := ExperimentConfig{DataSet: dataset, PartyCount: n, Split: "horizontal", Imbalance: "balanced",
			BatchConfig: datasetConfigs[dataset], CSPAddress: "localhost:50051"}
		bc := config.BatchConfig
		path := filepath.Join("data", dataset, config.Imbalance, config.Split, fmt.Sprintf("%s_%s_n%d_models.json", dataset, config.Split, n))
		raw, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		var models []ModelParams
		if err := json.Unmarshal(raw, &models); err != nil {
			t.Fatal(err)
		}
		x, _, err := loadTestData(config)
		if err != nil {
			t.Fatal(err)
		}
		S := bc.SampleCount
		sc := smokeScaling[dataset]

		// slot-wise plaintext replay of the CSP circuit over all slots
		slots := bc.FeaturePad * bc.SamplePad
		rotL := func(v []complex128, k int) []complex128 {
			o := make([]complex128, len(v))
			for i := range v {
				o[i] = v[(i+k)%len(v)]
			}
			return o
		}
		X := logistic.CreateBatchedMatrix(x, bc)
		lin := make([][]complex128, n)
		for i, m := range models {
			W := logistic.CreateBatchedMatrix(logistic.CreateWeightMatrix(m.Weights, S), bc)
			icpt := make([][]float64, bc.FeatureDim)
			for k := range icpt {
				icpt[k] = make([]float64, S)
				for l := range icpt[k] {
					icpt[k][l] = m.Intercept[0]
				}
			}
			B := logistic.CreateBatchedMatrix(icpt, bc)
			r := make([]complex128, slots)
			for j := range r {
				r[j] = W[j] * X[j]
			}
			for j := bits.Len(uint(bc.FeaturePad)) - 2; j >= 0; j-- {
				rr := rotL(r, (1<<j)*bc.SamplePad)
				for q := range r {
					r[q] += rr[q]
				}
			}
			for j := range r {
				r[j] += B[j]
			}
			lin[i] = r
		}
		ref := map[string][]complex128{"soft": make([]complex128, slots), "logit": make([]complex128, slots)}
		for j := 0; j < slots; j++ {
			sum := complex(0, 0)
			for i := range lin {
				ref["soft"][j] += complex(evalPoly(logisticPolyCoefs, real(lin[i][j])/sc[0])/float64(n), 0)
				sum += lin[i][j]
			}
			ref["logit"][j] = complex(evalPoly(logisticPolyCoefs, real(sum)/sc[1]), 0)
		}

		for _, profile := range []string{"LR-runner", "LR-D60"} {
			mkParams := lrCandidateParams(t, profile, config)
			cp := paCKKS(t, mkParams)
			bigEnc := ckks.NewEncoderBigComplex(cp, 256)
			ringQ := mkParams.RingQ()
			gap := mkParams.N() / 2 / mkParams.Slots()
			type runOut struct {
				phase map[string][]*big.Int
				ct    map[string]*mkckks.Ciphertext
			}
			var runs []runOut
			for run := 0; run < 2; run++ {
				r := runLREncrypted(t, config, mkParams, cfg)
				sks := make([]*mkrlwe.SecretKey, n)
				for i, o := range r.owners {
					sks[i] = clientSecretKey(o)
				}
				skC := clientSecretKey(r.cl)
				pkC, err := encshare.NewPublicKeyCache().Get(r.pkBytes, mkParams.Parameters)
				if err != nil {
					t.Fatal(err)
				}
				all := mkrlwe.NewSecretKeySet()
				all.AddSecretKey(skC)
				for _, sk := range sks {
					all.AddSecretKey(sk)
				}
				dc := mkckks.NewDecryptor(mkParams)
				ro := runOut{phase: map[string][]*big.Int{}, ct: map[string]*mkckks.Ciphertext{}}
				for _, ct := range r.evalCts {
					v := dc.Decrypt(ct, all).Value
					es, _ := paSlotErr(v, ref["soft"], S)
					el, _ := paSlotErr(v, ref["logit"], S)
					kind := "logit"
					if es < el {
						kind = "soft"
					}
					ro.ct[kind] = ct
				}
				if len(ro.ct) != 2 {
					t.Fatalf("could not separate soft/logit (%d captured)", len(r.evalCts))
				}
				emit := func(out, q, unit string, l int, scale float64, s paStat, note string) {
					t.Logf("CSV,LR,%s,%d,%s,%d,%s,%s,%d,%.6f,%.3f,%.3f,%.3f,%.3f,%.3f,%s", profile, n, out, run, q, unit, l, math.Log2(scale),
						s.max, s.l2, s.rms, s.maxSub, s.l2Sub, note)
				}
				for _, out := range []string{"soft", "logit"} {
					ct := ro.ct[out]
					l := ct.Level()
					// consistency of the slot-wise replay with the per-sample reference (used slots)
					full := dc.Decrypt(ct, all).Value
					ph := paCentered(ringQ, l, dc.DecryptToPtxt(ct, all))
					ro.phase[out] = ph
					refPoly := paCentered(ringQ, l, paEncodeRef(cp, bigEnc, ref[out], l, ct.Scale))
					eTot := paSub(ph, refPoly)
					emit(out, "eval_total", "per-coefficient;whole ciphertext;all keys", l, ct.Scale, paStats(eTot, gap),
						fmt.Sprintf("keys=%d;exact_scale=%.17g", len(ct.Value)-1, ct.Scale))
					mxU, rmsU := paSlotErr(full, ref[out], S)
					mxA, rmsA := paSlotErr(full, ref[out], slots)
					t.Logf("CSV,LR,%s,%d,%s,%d,eval_decoded,slot;used=%d|all=%d,%d,%.6f,%.3f,,%.3f,%.3f,,%.3f", profile, n, out, run, S, slots, l,
						math.Log2(ct.Scale), mxU, rmsU, mxA, rmsA)
					// owner shares on the same ciphertext (production legacy flooding)
					sumPhi := make([]*big.Int, len(ph))
					sumEps := make([]*big.Int, len(ph))
					for j := range sumPhi {
						sumPhi[j], sumEps[j] = new(big.Int), new(big.Int)
					}
					resp := map[string]encshare.Response{}
					for i, sk := range sks {
						phi, eps, sh := paShareErrors(t, mkParams, ct, sk, skC, pkC, cfg)
						if i == 0 {
							emit(out, "phi_owner0", "per-coefficient;one owner", l, ct.Scale, paStats(phi, gap), fcfg(cfg))
							emit(out, "eps_owner0", "per-coefficient;one owner", l, ct.Scale, paStats(eps, gap),
								fmt.Sprintf("analytic rms 3.2*sqrt(1+N)=2^%.3f", math.Log2(3.2*math.Sqrt(1+float64(mkParams.N())))))
						}
						sumPhi, sumEps = paAdd(sumPhi, phi), paAdd(sumEps, eps)
						b0, _ := serialization.SerializePoly(sh.H0)
						b1, _ := serialization.SerializePoly(sh.H1)
						resp[sk.ID] = encshare.Response{H0: b0, H1: b1}
					}
					emit(out, "sum_phi", fmt.Sprintf("per-coefficient;aggregated over %d owners", n), l, ct.Scale, paStats(sumPhi, gap), "")
					emit(out, "sum_eps", fmt.Sprintf("per-coefficient;aggregated over %d owners", n), l, ct.Scale, paStats(sumEps, gap),
						fmt.Sprintf("analytic rms sqrt(n)*3.2*sqrt(1+N)=2^%.3f", math.Log2(math.Sqrt(float64(n))*3.2*math.Sqrt(1+float64(mkParams.N())))))
					agg, err := encshare.Aggregate(mkParams, ct, resp, skC.ID)
					if err != nil {
						t.Fatal(err)
					}
					sC := mkrlwe.NewSecretKeySet()
					sC.AddSecretKey(skC)
					phC := paCentered(ringQ, l, dc.DecryptToPtxt(agg, sC))
					cTot := paSub(phC, refPoly)
					emit(out, "client_total", "per-coefficient;client phase after aggregation", l, agg.Scale, paStats(cTot, gap), "")
					// exact decomposition check: client_total == eval_total + sum_phi + sum_eps
					chk := paSub(cTot, paAdd(eTot, paAdd(sumPhi, sumEps)))
					ok := true
					for _, v := range chk {
						if v.Sign() != 0 {
							ok = false
							break
						}
					}
					if !ok {
						t.Errorf("%s %s: client_total != eval_total + sum phi + sum eps", profile, out)
					}
					vC := dc.Decrypt(agg, sC).Value
					mxU, rmsU = paSlotErr(vC, ref[out], S)
					t.Logf("CSV,LR,%s,%d,%s,%d,client_decoded,slot;used=%d,%d,%.6f,%.3f,,%.3f,,,decomposition_exact=%v", profile, n, out, run, S, l,
						math.Log2(agg.Scale), mxU, rmsU, ok)
				}
				runs = append(runs, ro)
			}
			for _, out := range []string{"soft", "logit"} {
				a, b := runs[0].ct[out], runs[1].ct[out]
				if a.Level() != b.Level() || a.Scale != b.Scale {
					t.Errorf("%s %s: runs differ in level/scale", profile, out)
				}
				s := paStats(paSub(runs[0].phase[out], runs[1].phase[out]), gap)
				t.Logf("CSV,LR,%s,%d,%s,A-B,run_diff,per-coefficient;independent executions,%d,%.6f,%.3f,%.3f,%.3f,%.3f,%.3f,fresh keys+randomness", profile, n, out,
					a.Level(), math.Log2(a.Scale), s.max, s.l2, s.rms, s.maxSub, s.l2Sub)
			}
		}
	}
}
