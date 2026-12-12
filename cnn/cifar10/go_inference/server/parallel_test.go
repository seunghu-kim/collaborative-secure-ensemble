package server

import (
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// forEachBounded must call fn exactly once per index and never run more than workers calls at a time
// (run with -race).
func TestForEachBounded(t *testing.T) {
	for _, workers := range []int{1, 2, 5} {
		var inFlight, maxInFlight int64
		var mu sync.Mutex
		seen := map[int]int{}
		forEachBounded(7, workers, func(i int) {
			n := atomic.AddInt64(&inFlight, 1)
			for {
				m := atomic.LoadInt64(&maxInFlight)
				if n <= m || atomic.CompareAndSwapInt64(&maxInFlight, m, n) {
					break
				}
			}
			time.Sleep(5 * time.Millisecond)
			mu.Lock()
			seen[i]++
			mu.Unlock()
			atomic.AddInt64(&inFlight, -1)
		})
		if maxInFlight > int64(workers) {
			t.Errorf("workers %d: %d calls in flight", workers, maxInFlight)
		}
		for i := 0; i < 7; i++ {
			if seen[i] != 1 {
				t.Errorf("workers %d: index %d called %d times", workers, i, seen[i])
			}
		}
	}
}
