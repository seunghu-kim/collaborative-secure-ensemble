# secure-ensemble
secure ensemble on locally trained model

## Setup
1. Clone the repository with submodules:
```bash
git clone --recursive https://github.com/oksuman/collaborative-secure-ensemble.git
```

2. Download dependencies:
```bash
go mod tidy
```

## Requirements
- Go 1.21 or higher
- Dependencies:
  - github.com/ldsec/lattigo/v2 v2.3.0
  - github.com/SNUCP/snu-mghe (included as submodule)

## Project Structure
```
.
├── LICENSE
├── README.md
├── go.mod
├── test.go
└── snu-mghe/        # submodule for multi-key homomorphic encryption
```

## Note
This project uses git submodules. If you clone without the `--recursive` flag, you'll need to run:
```bash
git submodule init
git submodule update
```

## Development Environment Setup
If you need to set up a new development environment:

1. Install Go 1.21 or higher
```bash
# For Ubuntu/Debian
wget https://go.dev/dl/go1.21.5.linux-amd64.tar.gz
sudo rm -rf /usr/local/go
sudo tar -C /usr/local -xzf go1.21.5.linux-amd64.tar.gz

# Add to ~/.bashrc or ~/.profile
export PATH=$PATH:/usr/local/go/bin
```

2. Verify installation
```bash
go version
```

---
This repository implements secure ensemble methods on locally trained models using homomorphic encryption techniques.
