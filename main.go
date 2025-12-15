package main

import (
	"flag"
	"fmt"
	"os"
	"time"
)

func usage() {
	fmt.Fprintln(os.Stderr, "Usage:   llama2-go <checkpoint> [options]")
	fmt.Fprintln(os.Stderr, "Example: llama2-go model.bin -n 256 -i \"Once upon a time\"")
	fmt.Fprintln(os.Stderr, "Options:")
	fmt.Fprintln(os.Stderr, "  -t <float>  temperature in [0,inf], default 1.0")
	fmt.Fprintln(os.Stderr, "  -p <float>  p value in top-p (nucleus) sampling in [0,1] default 0.9")
	fmt.Fprintln(os.Stderr, "  -s <int>    random seed, default time(NULL)")
	fmt.Fprintln(os.Stderr, "  -n <int>    number of steps to run for, default 256. 0 = max_seq_len")
	fmt.Fprintln(os.Stderr, "  -i <string> input prompt")
	fmt.Fprintln(os.Stderr, "  -z <string> optional path to custom tokenizer")
	fmt.Fprintln(os.Stderr, "  -m <string> mode: generate|chat, default: generate")
	fmt.Fprintln(os.Stderr, "  -y <string> (optional) system prompt in chat mode")
	os.Exit(1)
}

func main() {
	// Check for at least one argument (checkpoint path)
	if len(os.Args) < 2 {
		usage()
	}

	// Get checkpoint path (first argument after program name)
	checkpointPath := os.Args[1]

	// Create a new flag set that parses from os.Args[2:]
	fs := flag.NewFlagSet("llama2-go", flag.ExitOnError)
	temperature := fs.Float64("t", 1.0, "temperature in [0,inf]")
	topp := fs.Float64("p", 0.9, "p value in top-p sampling")
	rngSeed := fs.Uint64("s", 0, "random seed")
	steps := fs.Int("n", 256, "number of steps to run for")
	prompt := fs.String("i", "", "input prompt")
	tokenizerPath := fs.String("z", "tokenizer.bin", "path to custom tokenizer")
	mode := fs.String("m", "generate", "mode: generate|chat")
	systemPrompt := fs.String("y", "", "system prompt in chat mode")

	// Custom usage
	fs.Usage = usage

	// Parse flags starting from the second argument
	fs.Parse(os.Args[2:])

	// Parameter validation/overrides
	if *rngSeed == 0 {
		*rngSeed = uint64(time.Now().UnixNano())
	}
	if *temperature < 0 {
		*temperature = 0
	}
	if *topp < 0 || *topp > 1 {
		*topp = 0.9
	}
	if *steps < 0 {
		*steps = 0
	}

	// Build the Transformer via the model .bin file
	transformer, err := NewTransformer(checkpointPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error loading transformer: %v\n", err)
		os.Exit(1)
	}

	// Override steps to max length if needed
	if *steps == 0 || *steps > int(transformer.Config.SeqLen) {
		*steps = int(transformer.Config.SeqLen)
	}

	// Build the Tokenizer via the tokenizer .bin file
	tokenizer, err := NewTokenizer(*tokenizerPath, int(transformer.Config.VocabSize))
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error loading tokenizer: %v\n", err)
		os.Exit(1)
	}

	// Build the Sampler
	sampler := NewSampler(int(transformer.Config.VocabSize), float32(*temperature), float32(*topp), *rngSeed)

	// Run!
	switch *mode {
	case "generate":
		Generate(transformer, tokenizer, sampler, *prompt, *steps)
	case "chat":
		Chat(transformer, tokenizer, sampler, *prompt, *systemPrompt, *steps)
	default:
		fmt.Fprintf(os.Stderr, "unknown mode: %s\n", *mode)
		usage()
	}
}
