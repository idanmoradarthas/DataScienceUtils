#!/usr/bin/env bash
#
# Verify local Ollama LLM manifest digest against expected sha256 pin.
#
# Usage: verify_llm_manifest.sh <model:tag> [expected_sha256]
#

set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "Usage: $0 <model:tag> [expected_sha256]" >&2
  exit 1
fi

MODEL_SPEC="$1"
HAVE_PIN=0
EXPECTED_SHA256=""
if [ "$#" -ge 2 ]; then
  HAVE_PIN=1
  EXPECTED_SHA256="$2"
  if [ -z "$EXPECTED_SHA256" ]; then
    echo "Error: expected sha256 pin for $MODEL_SPEC is empty; refusing to skip verification." >&2
    exit 1
  fi
fi

# The tag follows the last colon of the last path segment: a host may carry a port (localhost:5000/team/model:tag).
LAST_SEGMENT="${MODEL_SPEC##*/}"
case "$LAST_SEGMENT" in
  *:*)
    LLM_NAME="${MODEL_SPEC%:*}"
    LLM_TAG="${LAST_SEGMENT##*:}"
    ;;
  *)
    LLM_NAME="$MODEL_SPEC"
    LLM_TAG="latest"
    ;;
esac

OLLAMA_MODELS_DIR="${OLLAMA_MODELS:-$HOME/.ollama/models}"
# `ollama pull` stores the manifest under the registry host. Like Ollama, tell the parts of a name apart by their number:
# host/namespace/model (hf.co/unsloth/<repo>:<quant>, registry/team/model:tag, whatever the host looks like), then
# namespace/model on registry.ollama.ai (batiai/gemma4-26b:q3), then a library model (granite4.1:3b).
case "$LLM_NAME" in
  */*/*) MANIFEST_NAME="$LLM_NAME" ;;
  */*) MANIFEST_NAME="registry.ollama.ai/$LLM_NAME" ;;
  *) MANIFEST_NAME="registry.ollama.ai/library/$LLM_NAME" ;;
esac
MANIFEST_PATH="$OLLAMA_MODELS_DIR/manifests/$MANIFEST_NAME/$LLM_TAG"

# Ollama may keep the name in lower case, so a quant tag such as UD-IQ3_XXS is looked up without regard to case too.
# The names are compared as text, not as a find pattern, so a character such as [ in OLLAMA_MODELS is taken literally.
if [ ! -f "$MANIFEST_PATH" ] && [ -d "$OLLAMA_MODELS_DIR/manifests" ]; then
  WANTED=$(printf '%s' "$MANIFEST_NAME/$LLM_TAG" | tr '[:upper:]' '[:lower:]')
  while IFS= read -r CANDIDATE; do
    RELATIVE="${CANDIDATE#"$OLLAMA_MODELS_DIR/manifests/"}"
    if [ "$(printf '%s' "$RELATIVE" | tr '[:upper:]' '[:lower:]')" = "$WANTED" ]; then
      MANIFEST_PATH="$CANDIDATE"
      break
    fi
  done < <(find "$OLLAMA_MODELS_DIR/manifests" -type f | sort)
fi

if [ ! -f "$MANIFEST_PATH" ]; then
  echo "Error: Local Ollama manifest not found at $MANIFEST_PATH" >&2
  exit 1
fi

ACTUAL_SHA256=$(sha256sum "$MANIFEST_PATH" | awk '{print $1}')
echo "Local manifest sha256: $ACTUAL_SHA256"

if command -v jq >/dev/null 2>&1; then
  jq -r '.layers[]? | "layer \(.digest) \(.size) \(.mediaType)"' "$MANIFEST_PATH" 2>/dev/null || true
  CONFIG_DIGEST=$(jq -r '.config.digest // empty' "$MANIFEST_PATH" 2>/dev/null || true)
  if [ -n "$CONFIG_DIGEST" ]; then
    echo "config $CONFIG_DIGEST"
  fi
fi

if [ "$HAVE_PIN" -eq 0 ]; then
  echo "No pin given: manifest NOT verified."
  exit 0
fi

if [ "$ACTUAL_SHA256" != "$EXPECTED_SHA256" ]; then
  echo "Error: LLM manifest digest mismatch for $MODEL_SPEC!" >&2
  echo "  Expected: $EXPECTED_SHA256" >&2
  echo "  Actual:   $ACTUAL_SHA256" >&2
  if command -v jq >/dev/null 2>&1; then
    jq -c . "$MANIFEST_PATH" 2>/dev/null || cat "$MANIFEST_PATH"
  else
    cat "$MANIFEST_PATH"
  fi
  exit 1
fi

exit 0
