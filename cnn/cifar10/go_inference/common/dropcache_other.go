//go:build !linux

package common

import "os"

// DropCache is a no-op outside Linux (see dropcache_linux.go).
func DropCache(f *os.File) {}
