// Inference for Llama-2 Transformer model in pure Go
// Ported from llama2.c by Andrej Karpathy

package main

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
)

// Config holds the hyperparameters of the architecture
type Config struct {
	Dim       int32 // transformer dimension
	HiddenDim int32 // for ffn layers
	NLayers   int32 // number of layers
	NHeads    int32 // number of query heads
	NKVHeads  int32 // number of key/value heads (can be < query heads because of multiquery)
	VocabSize int32 // vocabulary size, usually 256 (byte-level)
	SeqLen    int32 // max sequence length
}

// TransformerWeights holds all the weights of the model
type TransformerWeights struct {
	TokenEmbeddingTable []float32 // (vocab_size, dim)
	RmsAttWeight        []float32 // (layer, dim) rmsnorm weights
	RmsFfnWeight        []float32 // (layer, dim)
	Wq                  []float32 // (layer, dim, n_heads * head_size)
	Wk                  []float32 // (layer, dim, n_kv_heads * head_size)
	Wv                  []float32 // (layer, dim, n_kv_heads * head_size)
	Wo                  []float32 // (layer, n_heads * head_size, dim)
	W1                  []float32 // (layer, hidden_dim, dim)
	W2                  []float32 // (layer, dim, hidden_dim)
	W3                  []float32 // (layer, hidden_dim, dim)
	RmsFinalWeight      []float32 // (dim,)
	Wcls                []float32 // classifier weights for the logits, on the last layer
}

// RunState holds buffers for the "wave" of activations in the forward pass
type RunState struct {
	X          []float32 // activation at current time stamp (dim,)
	Xb         []float32 // same, but inside a residual branch (dim,)
	Xb2        []float32 // an additional buffer just for convenience (dim,)
	Hb         []float32 // buffer for hidden dimension in the ffn (hidden_dim,)
	Hb2        []float32 // buffer for hidden dimension in the ffn (hidden_dim,)
	Q          []float32 // query (dim,)
	K          []float32 // key (kv_dim,)
	V          []float32 // value (kv_dim,)
	Att        []float32 // buffer for scores/attention values (n_heads, seq_len)
	Logits     []float32 // output logits
	KeyCache   []float32 // (layer, seq_len, kv_dim)
	ValueCache []float32 // (layer, seq_len, kv_dim)
}

// Transformer holds the complete model
type Transformer struct {
	Config   Config
	Weights  TransformerWeights
	State    RunState
	Data     []float32 // memory mapped data
	FileSize int64
}

// NewRunState allocates all the buffers for the run state
func NewRunState(config *Config) *RunState {
	kvDim := (int(config.Dim) * int(config.NKVHeads)) / int(config.NHeads)
	return &RunState{
		X:          make([]float32, config.Dim),
		Xb:         make([]float32, config.Dim),
		Xb2:        make([]float32, config.Dim),
		Hb:         make([]float32, config.HiddenDim),
		Hb2:        make([]float32, config.HiddenDim),
		Q:          make([]float32, config.Dim),
		K:          make([]float32, kvDim),
		V:          make([]float32, kvDim),
		Att:        make([]float32, int(config.NHeads)*int(config.SeqLen)),
		Logits:     make([]float32, config.VocabSize),
		KeyCache:   make([]float32, int(config.NLayers)*int(config.SeqLen)*kvDim),
		ValueCache: make([]float32, int(config.NLayers)*int(config.SeqLen)*kvDim),
	}
}

// readFloat32Slice reads n float32 values from a slice starting at offset
func readFloat32Slice(data []float32, offset, n int) []float32 {
	return data[offset : offset+n]
}

// loadCheckpoint loads the transformer checkpoint from a file
func loadCheckpoint(checkpointPath string) (*Config, []float32, bool, error) {
	file, err := os.Open(checkpointPath)
	if err != nil {
		return nil, nil, false, fmt.Errorf("couldn't open file %s: %v", checkpointPath, err)
	}
	defer file.Close()

	// Read config
	config := &Config{}
	if err := binary.Read(file, binary.LittleEndian, config); err != nil {
		return nil, nil, false, fmt.Errorf("failed to read config: %v", err)
	}

	// Negative vocab size is hacky way of signaling unshared weights
	sharedWeights := config.VocabSize > 0
	if config.VocabSize < 0 {
		config.VocabSize = -config.VocabSize
	}

	// Get file size
	fileInfo, err := file.Stat()
	if err != nil {
		return nil, nil, false, fmt.Errorf("failed to get file info: %v", err)
	}
	fileSize := fileInfo.Size()

	// Calculate number of float32 values after config
	configSize := int64(7 * 4) // 7 int32 values
	numFloats := (fileSize - configSize) / 4

	// Read all weights as float32
	data := make([]float32, numFloats)
	if err := binary.Read(file, binary.LittleEndian, data); err != nil && err != io.EOF {
		return nil, nil, false, fmt.Errorf("failed to read weights: %v", err)
	}

	return config, data, sharedWeights, nil
}

// mapWeights maps the weight data to the TransformerWeights structure
func mapWeights(weights *TransformerWeights, config *Config, data []float32, sharedWeights bool) {
	headSize := int(config.Dim) / int(config.NHeads)
	nLayers := int(config.NLayers)
	dim := int(config.Dim)
	hiddenDim := int(config.HiddenDim)
	vocabSize := int(config.VocabSize)
	seqLen := int(config.SeqLen)
	nHeads := int(config.NHeads)
	nKVHeads := int(config.NKVHeads)

	ptr := 0

	weights.TokenEmbeddingTable = readFloat32Slice(data, ptr, vocabSize*dim)
	ptr += vocabSize * dim

	weights.RmsAttWeight = readFloat32Slice(data, ptr, nLayers*dim)
	ptr += nLayers * dim

	weights.Wq = readFloat32Slice(data, ptr, nLayers*dim*(nHeads*headSize))
	ptr += nLayers * dim * (nHeads * headSize)

	weights.Wk = readFloat32Slice(data, ptr, nLayers*dim*(nKVHeads*headSize))
	ptr += nLayers * dim * (nKVHeads * headSize)

	weights.Wv = readFloat32Slice(data, ptr, nLayers*dim*(nKVHeads*headSize))
	ptr += nLayers * dim * (nKVHeads * headSize)

	weights.Wo = readFloat32Slice(data, ptr, nLayers*(nHeads*headSize)*dim)
	ptr += nLayers * (nHeads * headSize) * dim

	weights.RmsFfnWeight = readFloat32Slice(data, ptr, nLayers*dim)
	ptr += nLayers * dim

	weights.W1 = readFloat32Slice(data, ptr, nLayers*dim*hiddenDim)
	ptr += nLayers * dim * hiddenDim

	weights.W2 = readFloat32Slice(data, ptr, nLayers*hiddenDim*dim)
	ptr += nLayers * hiddenDim * dim

	weights.W3 = readFloat32Slice(data, ptr, nLayers*dim*hiddenDim)
	ptr += nLayers * dim * hiddenDim

	weights.RmsFinalWeight = readFloat32Slice(data, ptr, dim)
	ptr += dim

	// Skip freq_cis_real and freq_cis_imag (for RoPE)
	ptr += seqLen * headSize / 2
	ptr += seqLen * headSize / 2

	if sharedWeights {
		weights.Wcls = weights.TokenEmbeddingTable
	} else {
		weights.Wcls = readFloat32Slice(data, ptr, vocabSize*dim)
	}
}

// NewTransformer creates a new transformer from a checkpoint file
func NewTransformer(checkpointPath string) (*Transformer, error) {
	config, data, sharedWeights, err := loadCheckpoint(checkpointPath)
	if err != nil {
		return nil, err
	}

	t := &Transformer{
		Config: *config,
		Data:   data,
	}

	mapWeights(&t.Weights, config, data, sharedWeights)
	state := NewRunState(config)
	t.State = *state

	return t, nil
}

// rmsnorm performs RMS normalization
func rmsnorm(o, x, weight []float32, size int) {
	// Calculate sum of squares
	ss := float32(0.0)
	for j := 0; j < size; j++ {
		ss += x[j] * x[j]
	}
	ss /= float32(size)
	ss += 1e-5
	ss = 1.0 / float32(math.Sqrt(float64(ss)))
	// Normalize and scale
	for j := 0; j < size; j++ {
		o[j] = weight[j] * (ss * x[j])
	}
}

// softmax applies softmax to a slice
func softmax(x []float32, size int) {
	// Find max value (for numerical stability)
	maxVal := x[0]
	for i := 1; i < size; i++ {
		if x[i] > maxVal {
			maxVal = x[i]
		}
	}
	// Exp and sum
	sum := float32(0.0)
	for i := 0; i < size; i++ {
		x[i] = float32(math.Exp(float64(x[i] - maxVal)))
		sum += x[i]
	}
	// Normalize
	for i := 0; i < size; i++ {
		x[i] /= sum
	}
}

// matmul performs matrix multiplication: W (d,n) @ x (n,) -> xout (d,)
func matmul(xout, x, w []float32, n, d int) {
	for i := 0; i < d; i++ {
		val := float32(0.0)
		for j := 0; j < n; j++ {
			val += w[i*n+j] * x[j]
		}
		xout[i] = val
	}
}

// Forward performs the forward pass of the transformer
func (t *Transformer) Forward(token, pos int) []float32 {
	config := &t.Config
	weights := &t.Weights
	state := &t.State

	dim := int(config.Dim)
	kvDim := (int(config.Dim) * int(config.NKVHeads)) / int(config.NHeads)
	kvMul := int(config.NHeads) / int(config.NKVHeads)
	hiddenDim := int(config.HiddenDim)
	headSize := dim / int(config.NHeads)
	nHeads := int(config.NHeads)
	nLayers := int(config.NLayers)
	seqLen := int(config.SeqLen)

	// Copy the token embedding into x
	copy(state.X, weights.TokenEmbeddingTable[token*dim:(token+1)*dim])

	// Forward all the layers
	for l := 0; l < nLayers; l++ {
		// Attention rmsnorm
		rmsnorm(state.Xb, state.X, weights.RmsAttWeight[l*dim:], dim)

		// Key and value point to the kv cache
		loff := l * seqLen * kvDim
		kCacheSlice := state.KeyCache[loff+pos*kvDim:]
		vCacheSlice := state.ValueCache[loff+pos*kvDim:]

		// QKV matmuls for this position
		matmul(state.Q, state.Xb, weights.Wq[l*dim*dim:], dim, dim)
		matmul(kCacheSlice, state.Xb, weights.Wk[l*dim*kvDim:], dim, kvDim)
		matmul(vCacheSlice, state.Xb, weights.Wv[l*dim*kvDim:], dim, kvDim)

		// RoPE relative positional encoding
		for i := 0; i < dim; i += 2 {
			headDim := i % headSize
			freq := float32(1.0 / math.Pow(10000.0, float64(headDim)/float64(headSize)))
			val := float32(pos) * freq
			fcr := float32(math.Cos(float64(val)))
			fci := float32(math.Sin(float64(val)))
			rotn := 1
			if i < kvDim {
				rotn = 2
			}
			for v := 0; v < rotn; v++ {
				var vec []float32
				if v == 0 {
					vec = state.Q
				} else {
					vec = kCacheSlice
				}
				v0 := vec[i]
				v1 := vec[i+1]
				vec[i] = v0*fcr - v1*fci
				vec[i+1] = v0*fci + v1*fcr
			}
		}

		// Multihead attention
		for h := 0; h < nHeads; h++ {
			// Get the query vector for this head
			q := state.Q[h*headSize:]
			// Attention scores for this head
			att := state.Att[h*seqLen:]

			// Iterate over all timesteps, including the current one
			for ts := 0; ts <= pos; ts++ {
				// Get the key vector for this head and at this timestep
				k := state.KeyCache[loff+ts*kvDim+(h/kvMul)*headSize:]
				// Calculate the attention score as the dot product of q and k
				score := float32(0.0)
				for i := 0; i < headSize; i++ {
					score += q[i] * k[i]
				}
				score /= float32(math.Sqrt(float64(headSize)))
				att[ts] = score
			}

			// Softmax the scores to get attention weights
			softmax(att, pos+1)

			// Weighted sum of the values, store back into xb
			xb := state.Xb[h*headSize:]
			for i := 0; i < headSize; i++ {
				xb[i] = 0
			}
			for ts := 0; ts <= pos; ts++ {
				// Get the value vector for this head and at this timestep
				v := state.ValueCache[loff+ts*kvDim+(h/kvMul)*headSize:]
				// Get the attention weight for this timestep
				a := att[ts]
				// Accumulate the weighted value into xb
				for i := 0; i < headSize; i++ {
					xb[i] += a * v[i]
				}
			}
		}

		// Final matmul to get the output of the attention
		matmul(state.Xb2, state.Xb, weights.Wo[l*dim*dim:], dim, dim)

		// Residual connection back into x
		for i := 0; i < dim; i++ {
			state.X[i] += state.Xb2[i]
		}

		// FFN rmsnorm
		rmsnorm(state.Xb, state.X, weights.RmsFfnWeight[l*dim:], dim)

		// FFN: self.w2(F.silu(self.w1(x)) * self.w3(x))
		matmul(state.Hb, state.Xb, weights.W1[l*dim*hiddenDim:], dim, hiddenDim)
		matmul(state.Hb2, state.Xb, weights.W3[l*dim*hiddenDim:], dim, hiddenDim)

		// SwiGLU non-linearity
		for i := 0; i < hiddenDim; i++ {
			val := state.Hb[i]
			// silu(x)=x*σ(x), where σ(x) is the logistic sigmoid
			val *= 1.0 / (1.0 + float32(math.Exp(float64(-val))))
			// Elementwise multiply with w3(x)
			val *= state.Hb2[i]
			state.Hb[i] = val
		}

		// Final matmul to get the output of the ffn
		matmul(state.Xb, state.Hb, weights.W2[l*dim*hiddenDim:], hiddenDim, dim)

		// Residual connection
		for i := 0; i < dim; i++ {
			state.X[i] += state.Xb[i]
		}
	}

	// Final rmsnorm
	rmsnorm(state.X, state.X, weights.RmsFinalWeight, dim)

	// Classifier into logits
	matmul(state.Logits, state.X, weights.Wcls, dim, int(config.VocabSize))

	return state.Logits
}
