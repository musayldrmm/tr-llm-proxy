#!/usr/bin/env bash
# Download the NLLB-200 distilled 600M translation model (CTranslate2 build) into ./models.
# ~2.5 GB download. The model is NOT redistributed by this repo; it is fetched from its
# original Hugging Face host. NLLB-200 is licensed CC-BY-NC 4.0 (non-commercial).
set -euo pipefail
cd "$(dirname "$0")/.."
DEST="models/nllb-600M-ct2"
REPO="https://huggingface.co/entai2965/nllb-200-distilled-600M-ctranslate2/resolve/main"
mkdir -p "$DEST"
for f in model.bin config.json sentencepiece.bpe.model tokenizer.json \
         tokenizer_config.json special_tokens_map.json shared_vocabulary.json; do
    if [ -s "$DEST/$f" ]; then echo "have $f"; else
        echo "downloading $f ..."
        curl -fL --retry 3 -o "$DEST/$f" "$REPO/$f"
    fi
done
echo "done -> $DEST"
