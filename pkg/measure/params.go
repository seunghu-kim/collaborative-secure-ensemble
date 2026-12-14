package measure

import (
	"fmt"
	"math"
	"os"

	"github.com/seunghu-kim/snu-mghe/mkckks"
)

// DescribeParams records the CKKS parameters actually used by a run.
func DescribeParams(profile string, p mkckks.Parameters, rotations []int) ParamsInfo {
	info := ParamsInfo{Profile: profile, LogN: p.LogN(), LogSlots: p.LogSlots(), LogScale: math.Log2(p.Scale()),
		Sigma: p.Sigma(), MaxLevel: p.MaxLevel(), Rotations: rotations}
	for _, q := range p.RingQ().Modulus {
		info.Q = append(info.Q, q)
		info.LogQ += math.Log2(float64(q))
	}
	if p.RingP() != nil {
		for _, q := range p.RingP().Modulus {
			info.P = append(info.P, q)
			info.LogP += math.Log2(float64(q))
		}
	}
	return info
}

// Run is the main function of every measurement runner binary.
func Run(app App) {
	if err := Main(app, os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
}
