#!/bin/bash

# Download script for llama2-go model files
# Downloads to a temporary file first, then renames for atomicity

set -e

# Default download directory is current directory
DOWNLOAD_DIR="${1:-.}"

# Model URLs
TOKENIZER_URL="https://github.com/karpathy/llama2.c/raw/master/tokenizer.bin"
STORIES_15M_URL="https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin"
STORIES_42M_URL="https://huggingface.co/karpathy/tinyllamas/resolve/main/stories42M.bin"
STORIES_110M_URL="https://huggingface.co/karpathy/tinyllamas/resolve/main/stories110M.bin"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Print usage
usage() {
    echo "Usage: $0 [download_dir] [model]"
    echo ""
    echo "Arguments:"
    echo "  download_dir  Directory to save files (default: current directory)"
    echo "  model         Model to download: tokenizer, 15m, 42m, 110m, all (default: all)"
    echo ""
    echo "Examples:"
    echo "  $0                    # Download all files to current directory"
    echo "  $0 ./models           # Download all files to ./models"
    echo "  $0 ./models 15m       # Download only stories15M.bin"
    echo "  $0 ./models tokenizer # Download only tokenizer.bin"
    exit 1
}

# Atomic download function
# Downloads to a temp file first, then renames to target
download_atomic() {
    local url="$1"
    local target="$2"
    local filename=$(basename "$target")
    local dir=$(dirname "$target")
    local temp_file="${dir}/.${filename}.tmp.$$"

    # Check if file already exists
    if [ -f "$target" ]; then
        echo -e "${YELLOW}[SKIP]${NC} $filename already exists"
        return 0
    fi

    echo -e "${GREEN}[DOWNLOAD]${NC} $filename"
    echo "  URL: $url"
    echo "  Target: $target"

    # Create directory if it doesn't exist
    mkdir -p "$dir"

    # Download to temp file
    if command -v curl &> /dev/null; then
        curl -L --progress-bar -o "$temp_file" "$url"
    elif command -v wget &> /dev/null; then
        wget --show-progress -q -O "$temp_file" "$url"
    else
        echo -e "${RED}[ERROR]${NC} Neither curl nor wget found. Please install one of them."
        exit 1
    fi

    # Atomic rename
    mv "$temp_file" "$target"
    echo -e "${GREEN}[DONE]${NC} $filename downloaded successfully"
}

# Cleanup temp files on interrupt
cleanup() {
    echo ""
    echo -e "${YELLOW}[CLEANUP]${NC} Removing temporary files..."
    rm -f "${DOWNLOAD_DIR}/.*.tmp.$$" 2>/dev/null || true
    exit 1
}

trap cleanup INT TERM

# Parse arguments
if [ "$1" = "-h" ] || [ "$1" = "--help" ]; then
    usage
fi

DOWNLOAD_DIR="${1:-.}"
MODEL="${2:-all}"

echo "================================"
echo "  llama2-go Model Downloader"
echo "================================"
echo ""
echo "Download directory: $DOWNLOAD_DIR"
echo ""

case "$MODEL" in
    tokenizer)
        download_atomic "$TOKENIZER_URL" "$DOWNLOAD_DIR/tokenizer.bin"
        ;;
    15m)
        download_atomic "$STORIES_15M_URL" "$DOWNLOAD_DIR/stories15M.bin"
        ;;
    42m)
        download_atomic "$STORIES_42M_URL" "$DOWNLOAD_DIR/stories42M.bin"
        ;;
    110m)
        download_atomic "$STORIES_110M_URL" "$DOWNLOAD_DIR/stories110M.bin"
        ;;
    all)
        download_atomic "$TOKENIZER_URL" "$DOWNLOAD_DIR/tokenizer.bin"
        download_atomic "$STORIES_15M_URL" "$DOWNLOAD_DIR/stories15M.bin"
        echo ""
        echo -e "${YELLOW}[INFO]${NC} Larger models available:"
        echo "  - stories42M.bin (168MB): $0 $DOWNLOAD_DIR 42m"
        echo "  - stories110M.bin (440MB): $0 $DOWNLOAD_DIR 110m"
        ;;
    *)
        echo -e "${RED}[ERROR]${NC} Unknown model: $MODEL"
        usage
        ;;
esac

echo ""
echo "================================"
echo -e "${GREEN}Download complete!${NC}"
echo ""
echo "Run inference with:"
echo "  ./llama2-go $DOWNLOAD_DIR/stories15M.bin -z $DOWNLOAD_DIR/tokenizer.bin -i \"Once upon a time\""
echo "================================"
