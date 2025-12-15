package main

import (
	"encoding/binary"
	"fmt"
	"os"
	"sort"
	"strings"
	"unicode"
)

// TokenIndex represents a token with its string and id
type TokenIndex struct {
	Str string
	ID  int
}

// Tokenizer handles BPE tokenization
type Tokenizer struct {
	Vocab          []string
	VocabScores    []float32
	SortedVocab    []TokenIndex
	VocabSize      int
	MaxTokenLength uint32
	BytePieces     [512]byte // stores all single-byte strings
}

// NewTokenizer creates a new tokenizer from a file
func NewTokenizer(tokenizerPath string, vocabSize int) (*Tokenizer, error) {
	t := &Tokenizer{
		VocabSize:   vocabSize,
		Vocab:       make([]string, vocabSize),
		VocabScores: make([]float32, vocabSize),
	}

	// Initialize byte pieces
	for i := 0; i < 256; i++ {
		t.BytePieces[i*2] = byte(i)
		t.BytePieces[i*2+1] = 0
	}

	file, err := os.Open(tokenizerPath)
	if err != nil {
		return nil, fmt.Errorf("couldn't load %s: %v", tokenizerPath, err)
	}
	defer file.Close()

	// Read max token length
	if err := binary.Read(file, binary.LittleEndian, &t.MaxTokenLength); err != nil {
		return nil, fmt.Errorf("failed to read max token length: %v", err)
	}

	// Read vocabulary
	for i := 0; i < vocabSize; i++ {
		// Read score
		if err := binary.Read(file, binary.LittleEndian, &t.VocabScores[i]); err != nil {
			return nil, fmt.Errorf("failed to read vocab score: %v", err)
		}

		// Read string length
		var length int32
		if err := binary.Read(file, binary.LittleEndian, &length); err != nil {
			return nil, fmt.Errorf("failed to read vocab length: %v", err)
		}

		// Read string
		buf := make([]byte, length)
		if _, err := file.Read(buf); err != nil {
			return nil, fmt.Errorf("failed to read vocab string: %v", err)
		}
		t.Vocab[i] = string(buf)
	}

	return t, nil
}

// initSortedVocab initializes the sorted vocabulary for binary search
func (t *Tokenizer) initSortedVocab() {
	if t.SortedVocab != nil {
		return
	}

	t.SortedVocab = make([]TokenIndex, t.VocabSize)
	for i := 0; i < t.VocabSize; i++ {
		t.SortedVocab[i] = TokenIndex{Str: t.Vocab[i], ID: i}
	}

	sort.Slice(t.SortedVocab, func(i, j int) bool {
		return t.SortedVocab[i].Str < t.SortedVocab[j].Str
	})
}

// strLookup finds a string in the sorted vocabulary
func (t *Tokenizer) strLookup(str string) int {
	idx := sort.Search(len(t.SortedVocab), func(i int) bool {
		return t.SortedVocab[i].Str >= str
	})
	if idx < len(t.SortedVocab) && t.SortedVocab[idx].Str == str {
		return t.SortedVocab[idx].ID
	}
	return -1
}

// Decode decodes a token to a string
func (t *Tokenizer) Decode(prevToken, token int) string {
	piece := t.Vocab[token]
	// Following BOS (1) token, sentencepiece decoder strips any leading whitespace
	if prevToken == 1 && len(piece) > 0 && piece[0] == ' ' {
		piece = piece[1:]
	}
	// Check for raw byte tokens like '<0x01>'
	if len(piece) == 6 && piece[0] == '<' && piece[1] == '0' && piece[2] == 'x' && piece[5] == '>' {
		var byteVal byte
		fmt.Sscanf(piece, "<0x%02X>", &byteVal)
		piece = string([]byte{byteVal})
	}
	return piece
}

// SafePrint prints a string, filtering out non-printable characters
func SafePrint(piece string) {
	if piece == "" {
		return
	}
	if len(piece) == 1 {
		byteVal := piece[0]
		if !unicode.IsPrint(rune(byteVal)) && !unicode.IsSpace(rune(byteVal)) {
			return
		}
	}
	fmt.Print(piece)
}

// Encode encodes a string into tokens
func (t *Tokenizer) Encode(text string, bos, eos bool) []int {
	t.initSortedVocab()

	tokens := make([]int, 0, len(text)+3)

	// Add optional BOS token
	if bos {
		tokens = append(tokens, 1)
	}

	// Add dummy prefix if text is not empty
	if text != "" {
		dummyPrefix := t.strLookup(" ")
		if dummyPrefix != -1 {
			tokens = append(tokens, dummyPrefix)
		}
	}

	// Process the raw (UTF-8) byte sequence of the input string
	strBuffer := strings.Builder{}

	for i := 0; i < len(text); i++ {
		c := text[i]

		// Reset buffer if the current byte is ASCII or a leading byte
		if (c & 0xC0) != 0x80 {
			strBuffer.Reset()
		}

		strBuffer.WriteByte(c)

		// While the next character is a continuation byte, continue appending
		if i+1 < len(text) && (text[i+1]&0xC0) == 0x80 && strBuffer.Len() < 4 {
			continue
		}

		// Look up the codepoint in vocab
		id := t.strLookup(strBuffer.String())

		if id != -1 {
			tokens = append(tokens, id)
		} else {
			// Byte fallback encoding
			for j := 0; j < strBuffer.Len(); j++ {
				tokens = append(tokens, int(strBuffer.String()[j])+3)
			}
		}
		strBuffer.Reset()
	}

	// Merge the best consecutive pair each iteration
	for {
		bestScore := float32(-1e10)
		bestID := -1
		bestIdx := -1

		for i := 0; i < len(tokens)-1; i++ {
			merged := t.Vocab[tokens[i]] + t.Vocab[tokens[i+1]]
			id := t.strLookup(merged)
			if id != -1 && t.VocabScores[id] > bestScore {
				bestScore = t.VocabScores[id]
				bestID = id
				bestIdx = i
			}
		}

		if bestIdx == -1 {
			break
		}

		// Merge the consecutive pair
		tokens[bestIdx] = bestID
		tokens = append(tokens[:bestIdx+1], tokens[bestIdx+2:]...)
	}

	// Add optional EOS token
	if eos {
		tokens = append(tokens, 2)
	}

	return tokens
}
