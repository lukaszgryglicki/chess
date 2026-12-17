SHELL = /bin/sh
GO ?= go
JOBS ?= 4
INSTALL_DIR ?= /data/scripts

# The binary for this machine: chess-<os> when this CPU is the one it is built for (amd64,
# macOS arm64), else (e.g. riscv64, arm64 Linux) a native "chess".
BINARY = os=$$(uname -s | tr '[:upper:]' '[:lower:]'); [ "$$os" != darwin ] || os=macos; \
	case "$$os:$$(uname -m)" in \
		freebsd:amd64|linux:x86_64|macos:arm64) binary="chess-$$os" ;; \
		*) binary=chess ;; \
	esac;

# make: the binary for this machine; make all: the binaries of all three systems
release:
	@$(BINARY) \
	if [ "$$binary" = chess ]; then \
		set -x; CGO_ENABLED=0 $(GO) build -p $(JOBS) -o chess chess.go; \
	else \
		$(MAKE) "$$binary"; \
	fi

all: chess-freebsd chess-linux chess-macos

chess-freebsd: chess.go
	CGO_ENABLED=0 GOOS=freebsd GOARCH=amd64 $(GO) build -p $(JOBS) -o $@ chess.go

chess-linux: chess.go
	CGO_ENABLED=0 GOOS=linux GOARCH=amd64 $(GO) build -p $(JOBS) -o $@ chess.go

chess-macos: chess.go
	CGO_ENABLED=0 GOOS=darwin GOARCH=arm64 $(GO) build -p $(JOBS) -o $@ chess.go

# the Android app, chess-android.apk: android/README.md says what it needs
android:
	$(MAKE) -C android apk

# the binaries need no shared library (macOS: only the system library)
static: release

install: release
	@$(BINARY) \
	mkdir -p "$(INSTALL_DIR)" && install -m 755 "$$binary" "$(INSTALL_DIR)/chess"

# the X11 tests run on a private Xvfb and are skipped without one
test:
	CHESS_HASH_MB=16 $(GO) test -p $(JOBS) -count=1 chess.go chess_test.go
	CHESS_HASH_MB=16 CHESS_SELFTEST=1 $(GO) run chess.go

clean:
	rm -f chess

.PHONY: release all android static install test clean
