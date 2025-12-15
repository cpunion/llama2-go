package main

import (
	"sort"
)

// ProbIndex is used when sorting probabilities during top-p sampling
type ProbIndex struct {
	Prob  float32
	Index int
}

// Sampler handles token sampling
type Sampler struct {
	VocabSize   int
	ProbIndex   []ProbIndex
	Temperature float32
	TopP        float32
	RngState    uint64
}

// NewSampler creates a new sampler
func NewSampler(vocabSize int, temperature, topp float32, rngSeed uint64) *Sampler {
	return &Sampler{
		VocabSize:   vocabSize,
		Temperature: temperature,
		TopP:        topp,
		RngState:    rngSeed,
		ProbIndex:   make([]ProbIndex, vocabSize),
	}
}

// randomU32 generates a random uint32 using xorshift
func (s *Sampler) randomU32() uint32 {
	// xorshift rng: https://en.wikipedia.org/wiki/Xorshift#xorshift.2A
	s.RngState ^= s.RngState >> 12
	s.RngState ^= s.RngState << 25
	s.RngState ^= s.RngState >> 27
	return uint32((s.RngState * 0x2545F4914F6CDD1D) >> 32)
}

// randomF32 generates a random float32 in [0,1)
func (s *Sampler) randomF32() float32 {
	return float32(s.randomU32()>>8) / 16777216.0
}

// sampleArgmax returns the index with the highest probability
func sampleArgmax(probabilities []float32, n int) int {
	maxI := 0
	maxP := probabilities[0]
	for i := 1; i < n; i++ {
		if probabilities[i] > maxP {
			maxI = i
			maxP = probabilities[i]
		}
	}
	return maxI
}

// sampleMult samples from a probability distribution
func sampleMult(probabilities []float32, n int, coin float32) int {
	cdf := float32(0.0)
	for i := 0; i < n; i++ {
		cdf += probabilities[i]
		if coin < cdf {
			return i
		}
	}
	return n - 1 // in case of rounding errors
}

// sampleTopP performs top-p (nucleus) sampling
func (s *Sampler) sampleTopP(probabilities []float32, n int, topp float32, coin float32) int {
	// Top-p sampling samples from the smallest set of tokens that exceed probability topp
	n0 := 0
	cutoff := (1.0 - topp) / float32(n-1)
	for i := 0; i < n; i++ {
		if probabilities[i] >= cutoff {
			s.ProbIndex[n0].Index = i
			s.ProbIndex[n0].Prob = probabilities[i]
			n0++
		}
	}

	// Sort by probability descending
	sort.Slice(s.ProbIndex[:n0], func(i, j int) bool {
		return s.ProbIndex[i].Prob > s.ProbIndex[j].Prob
	})

	// Truncate where cumulative probability exceeds topp
	cumulativeProb := float32(0.0)
	lastIdx := n0 - 1
	for i := 0; i < n0; i++ {
		cumulativeProb += s.ProbIndex[i].Prob
		if cumulativeProb > topp {
			lastIdx = i
			break
		}
	}

	// Sample from the truncated list
	r := coin * cumulativeProb
	cdf := float32(0.0)
	for i := 0; i <= lastIdx; i++ {
		cdf += s.ProbIndex[i].Prob
		if r < cdf {
			return s.ProbIndex[i].Index
		}
	}
	return s.ProbIndex[lastIdx].Index
}

// Sample samples a token from the logits
func (s *Sampler) Sample(logits []float32) int {
	if s.Temperature == 0.0 {
		// Greedy argmax sampling
		return sampleArgmax(logits, s.VocabSize)
	}

	// Apply temperature to logits
	for i := 0; i < s.VocabSize; i++ {
		logits[i] /= s.Temperature
	}

	// Apply softmax to get probabilities
	softmax(logits, s.VocabSize)

	// Generate random coin
	coin := s.randomF32()

	if s.TopP <= 0 || s.TopP >= 1 {
		// Simply sample from the probability distribution
		return sampleMult(logits, s.VocabSize, coin)
	}

	// Top-p (nucleus) sampling
	return s.sampleTopP(logits, s.VocabSize, s.TopP, coin)
}
