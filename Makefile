BINARY := qwen4ctl
PKG := ./cmd/qwen4ctl

.PHONY: all build ui test vet eval clean

all: vet test build

# Go-only build: embeds the committed internal/guard/dist/ dashboard (no Node.js required).
build:
	go build -o $(BINARY) $(PKG)

# Opt-in dashboard rebuild: regenerates internal/guard/dist/ from web/src (requires Node.js + npm).
ui:
	cd web && npm install && npm run build

test:
	go test -v -race ./...

vet:
	go vet ./...

eval: build
	./$(BINARY) eval --suite fast

clean:
	rm -f $(BINARY)
