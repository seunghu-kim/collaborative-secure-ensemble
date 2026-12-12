package common

// Memory diagnostics. Off unless CSE_MEMPROBE=<jsonl path> is set (cmd/revrun, cmd/nn3diag). Each probe writes
// one JSON line: process VmRSS / VmHWM (peak RSS) from /proc/self/status, Go heap before a forced GC (HeapAlloc,
// HeapInuse, HeapSys, Sys, NumGC, PauseTotal), the live heap after runtime.GC(), and the GC time of that forced GC.
// With CSE_HEAPPROF=<dir>, an inuse-space heap profile is written at every probe (after the GC).
import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"runtime/pprof"
	"strconv"
	"strings"
	"sync"
	"time"
)

var (
	probeMu   sync.Mutex
	probePath string
	probeProf string
	probeT0   = time.Now()
	probeN    int
)

// InitMemProbe enables probes from the environment.
func InitMemProbe() {
	probePath = os.Getenv("CSE_MEMPROBE")
	probeProf = os.Getenv("CSE_HEAPPROF")
	if probeProf != "" {
		os.MkdirAll(probeProf, 0o755)
	}
}

func procKB(key string) int64 {
	f, err := os.Open("/proc/self/status")
	if err != nil {
		return -1
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		l := sc.Text()
		if strings.HasPrefix(l, key+":") {
			v, _ := strconv.ParseInt(strings.Fields(l)[1], 10, 64)
			return v
		}
	}
	return -1
}

// Probe records the memory state at a named stage (no-op unless enabled).
func Probe(stage string) {
	if probePath == "" {
		return
	}
	probeMu.Lock()
	defer probeMu.Unlock()
	var m runtime.MemStats
	runtime.ReadMemStats(&m)
	rec := map[string]interface{}{"t_s": time.Since(probeT0).Seconds(), "stage": stage,
		"rss_mb": float64(procKB("VmRSS")) / 1024, "hwm_mb": float64(procKB("VmHWM")) / 1024,
		"heap_alloc_mb": float64(m.HeapAlloc) / (1 << 20), "heap_inuse_mb": float64(m.HeapInuse) / (1 << 20),
		"heap_sys_mb": float64(m.HeapSys) / (1 << 20), "sys_mb": float64(m.Sys) / (1 << 20),
		"num_gc": m.NumGC, "gc_pause_total_s": float64(m.PauseTotalNs) / 1e9, "gc_cpu_fraction": m.GCCPUFraction,
		"next_gc_mb": float64(m.NextGC) / (1 << 20)}
	t := time.Now()
	runtime.GC()
	rec["forced_gc_s"] = time.Since(t).Seconds()
	runtime.ReadMemStats(&m)
	rec["live_heap_mb"] = float64(m.HeapAlloc) / (1 << 20)
	rec["rss_after_gc_mb"] = float64(procKB("VmRSS")) / 1024
	if probeProf != "" {
		probeN++
		p := filepath.Join(probeProf, fmt.Sprintf("%03d_%s.heap", probeN, strings.ReplaceAll(stage, "/", "_")))
		if f, err := os.Create(p); err == nil {
			pprof.WriteHeapProfile(f)
			f.Close()
			rec["heap_profile"] = p
		}
	}
	b, _ := json.Marshal(rec)
	if f, err := os.OpenFile(probePath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644); err == nil {
		f.Write(append(b, '\n'))
		f.Close()
	}
}
