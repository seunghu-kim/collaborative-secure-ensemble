//go:build linux

package common

import (
	"os"
	"syscall"
)

// DropCache flushes f and asks the kernel to drop its page-cache pages (posix_fadvise POSIX_FADV_DONTNEED), so the
// CSP's on-disk model/key store does not inflate the page cache. Used only with CSPServer.DropPageCache.
func DropCache(f *os.File) {
	if f == nil {
		return
	}
	f.Sync()
	syscall.Syscall6(syscall.SYS_FADVISE64, f.Fd(), 0, 0, 4, 0, 0)
}
