BINARY := qwen4ctl
PKG := ./cmd/qwen4ctl

.PHONY: all build test vet clean

all: vet test build

build:
	go build -o $(BINARY) $(PKG)

test:
	go test -v -race ./...

vet:
	go vet ./...

clean:
	rm -f $(BINARY)
