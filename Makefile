BINARY := qwen4ctl
PKG := ./cmd/qwen4ctl

.PHONY: all ui build test vet clean

all: vet test build

ui:
	cd web && npm install && npm run build

build: ui
	go build -o $(BINARY) $(PKG)

test:
	go test -v -race ./...

vet:
	go vet ./...

clean:
	rm -f $(BINARY)
