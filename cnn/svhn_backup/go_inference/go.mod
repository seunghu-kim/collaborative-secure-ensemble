module cnn/svhn/go_inference

go 1.22.0

require (
	github.com/oksuman/snu-mghe v0.0.0
	google.golang.org/grpc v1.69.4
	secure-ensemble/pkg v0.0.0
)

require (
	github.com/ldsec/lattigo/v2 v2.3.0 // indirect
	golang.org/x/crypto v0.28.0 // indirect
	golang.org/x/net v0.30.0 // indirect
	golang.org/x/sys v0.26.0 // indirect
	golang.org/x/text v0.19.0 // indirect
	google.golang.org/genproto/googleapis/rpc v0.0.0-20241015192408-796eee8c2d53 // indirect
	google.golang.org/protobuf v1.35.1 // indirect
)

replace (
	github.com/oksuman/snu-mghe => ../../../snu-mghe
	secure-ensemble/pkg => ../../../pkg
)
