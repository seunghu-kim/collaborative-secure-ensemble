package common_test

import (
	"fmt"
	"strings"
	"testing"

	"cnn/cifar10/go_inference/common"
	nn3 "cnn/cifar10/go_inference/experiment"
)

// Exact scales of the NN3 circuit computed by the published code (commit 40d0860) for the runner and N16-D80
// profiles: profile|OutLevel|Meta[k]|T[k] for k = 0..3. The NN3Res extension must leave them unchanged.
var nn3Reference = []string{
	"runner|1|35184361209858.363|35184361209858.36376910957375865895641441233930225087688701995933451667|35184350068744.379|35184350068744.38183348334917118621267443146237775146801911710961705453|35184314548272.645|35184314548272.65133897151255875489365871075913165863349108173848430561|35184245211364.262|35184245211364.27609432192499578393112481233501056941567956315395503387",
	"N16-D80|2|1.2089738113989295e+24|1208973811398929636943102.005848136605297717917729684567413945705173923|1.2089864950134971e+24|1208986495013497240540000.56938024921682230277893019495761715041276219|1.2090774415935048e+24|1209077441593504839424997.731683518125061188195337448703028159274708366|1.2092828524682549e+24|1209282852468254509305437.892581828293983562030023780737686646896550556",
}

func TestExactScalesNN3Unchanged(t *testing.T) {
	for _, ref := range nn3Reference {
		name := strings.SplitN(ref, "|", 2)[0]
		p, err := nn3.ProfileParameters(name)
		if err != nil {
			t.Fatal(err)
		}
		es := common.ComputeExactScales(p, false)
		got := fmt.Sprintf("%s|%d", name, es.OutLevel)
		for k := 0; k < 4; k++ {
			got += fmt.Sprintf("|%.17g|%s", es.Meta[k], es.T[k].Text('g', 70))
		}
		if got != ref {
			t.Errorf("%s: exact scales changed\n got  %s\n want %s", name, got, ref)
		}
	}
}

func TestExactScalesNN3Res(t *testing.T) {
	p, err := nn3.ProfileParameters("N16-R24A")
	if err != nil {
		t.Fatal(err)
	}
	es := common.ComputeExactScales(p, true) // panics if the skip branch cannot be aligned
	if es.OutLevel != 2 {
		t.Errorf("NN3Res output level %d, want 2", es.OutLevel)
	}
	if es.ResInLevel != [2]int{18, 14} {
		t.Errorf("residual input levels %v, want [18 14]", es.ResInLevel)
	}
	if es.SkipT == nil || es.ResT[1] == nil {
		t.Fatal("missing residual scales")
	}
}

func TestCheckModelProfile(t *testing.T) {
	for _, c := range []struct {
		model, profile string
		ok             bool
	}{{"nn3", "runner", true}, {"nn3", "N16-D80", true}, {"nn3", "N16-R24A", false}, {"nn3res", "N16-R24A", true},
		{"nn3res", "N16-D80", false}, {"nn3res", "runner", false}, {"other", "N16-D80", false}} {
		if err := nn3.CheckModelProfile(c.model, c.profile); (err == nil) != c.ok {
			t.Errorf("CheckModelProfile(%s, %s) = %v", c.model, c.profile, err)
		}
	}
}
