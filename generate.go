package main

import (
	"bufio"
	"fmt"
	"os"
	"strings"
	"time"
)

// timeInMs returns the current time in milliseconds
func timeInMs() int64 {
	return time.Now().UnixNano() / 1e6
}

// Generate runs the generation loop
func Generate(transformer *Transformer, tokenizer *Tokenizer, sampler *Sampler, prompt string, steps int) {
	// Encode the prompt into tokens
	promptTokens := tokenizer.Encode(prompt, true, false)
	if len(promptTokens) < 1 {
		fmt.Fprintln(os.Stderr, "something is wrong, expected at least 1 prompt token")
		os.Exit(1)
	}

	// Start the main loop
	var start int64
	token := promptTokens[0]
	pos := 0

	for pos < steps {
		// Forward the transformer to get logits for the next token
		logits := transformer.Forward(token, pos)

		var next int
		if pos < len(promptTokens)-1 {
			// If still processing the input prompt, force the next prompt token
			next = promptTokens[pos+1]
		} else {
			// Otherwise sample the next token from the logits
			next = sampler.Sample(logits)
		}
		pos++

		// Data-dependent terminating condition: the BOS (=1) token delimits sequences
		if next == 1 {
			break
		}

		// Print the token as string
		piece := tokenizer.Decode(token, next)
		SafePrint(piece)
		token = next

		// Init the timer here because the first iteration can be slower
		if start == 0 {
			start = timeInMs()
		}
	}
	fmt.Println()

	// Report achieved tok/s
	if pos > 1 {
		end := timeInMs()
		fmt.Fprintf(os.Stderr, "achieved tok/s: %f\n", float64(pos-1)/float64(end-start)*1000)
	}
}

// readStdin reads a line from stdin
func readStdin(guide string) string {
	fmt.Print(guide)
	reader := bufio.NewReader(os.Stdin)
	line, _ := reader.ReadString('\n')
	return strings.TrimSuffix(line, "\n")
}

// Chat runs the chat loop
func Chat(transformer *Transformer, tokenizer *Tokenizer, sampler *Sampler,
	cliUserPrompt, cliSystemPrompt string, steps int) {

	var systemPrompt, userPrompt, renderedPrompt string
	var promptTokens []int
	userIdx := 0

	// Start the main loop
	userTurn := true
	var token, next int
	pos := 0

	for pos < steps {
		// When it is the user's turn to contribute tokens to the dialog
		if userTurn {
			// Get the (optional) system prompt at position 0
			if pos == 0 {
				if cliSystemPrompt == "" {
					systemPrompt = readStdin("Enter system prompt (optional): ")
				} else {
					systemPrompt = cliSystemPrompt
				}
			}

			// Get the user prompt
			if pos == 0 && cliUserPrompt != "" {
				userPrompt = cliUserPrompt
			} else {
				userPrompt = readStdin("User: ")
			}

			// Render user/system prompts into the Llama 2 Chat schema
			if pos == 0 && systemPrompt != "" {
				renderedPrompt = fmt.Sprintf("[INST] <<SYS>>\n%s\n<</SYS>>\n\n%s [/INST]", systemPrompt, userPrompt)
			} else {
				renderedPrompt = fmt.Sprintf("[INST] %s [/INST]", userPrompt)
			}

			// Encode the rendered prompt into tokens
			promptTokens = tokenizer.Encode(renderedPrompt, true, false)
			userIdx = 0
			userTurn = false
			fmt.Print("Assistant: ")
		}

		// Determine the token to pass into the transformer next
		if userIdx < len(promptTokens) {
			token = promptTokens[userIdx]
			userIdx++
		} else {
			token = next
		}

		// EOS (=2) token ends the Assistant turn
		if token == 2 {
			userTurn = true
		}

		// Forward the transformer to get logits for the next token
		logits := transformer.Forward(token, pos)
		next = sampler.Sample(logits)
		pos++

		if userIdx >= len(promptTokens) && next != 2 {
			// The Assistant is responding, so print its output
			piece := tokenizer.Decode(token, next)
			SafePrint(piece)
		}
		if next == 2 {
			fmt.Println()
		}
	}
	fmt.Println()
}
