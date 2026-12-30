# Local model inventory

Discovery was restricted to common home model/cache/Documents/Downloads locations, ~/opt, shallow project paths and configured Thrones model symlinks; no whole-disk scan. No accessible 4B model found. ~/.cache/huggingface/hub and ~/.ollama/models supplied no accessible model candidates. Existing llama.cpp source at ~/Projects/llama.cpp includes GGUF Python utilities and convert_hf_to_gguf.py; no conversion performed. Runtime b13759-fb64e154a is installed in ~/opt/local-9b/runtime/llama-b13759. No new dependencies/models downloaded.

## Huihui Qwen3.5 2B Abliterated

Path: `/home/aakaa/Projects/Thrones/models/Huihui-Qwen3.5-2B-abliterated.i1-Q4_0.gguf` (symlink to ~/opt model). GGUF v3, architecture `qwen35`. File: 1204847328 bytes; stored tensor elements: 1881825088 (not a separately verified architectural parameter count). 320 tensors; types: F32, Q4_0, Q4_1, Q6_K. Context metadata: 262144. Embedded gpt2 tokenizer, 248320 token entries. All descriptors aligned, nonoverlapping and within file bounds; metadata readable. Full payload checksum/content integrity was not scanned. Tensor names/dimensions/types/offsets are in model-metadata/*.json.

## Qwen3.5 9B Abliterated

Path: `/home/aakaa/Projects/Thrones/models/Qwen3.5-9B-abliterated.i1-IQ2_XXS.gguf` (symlink to ~/opt model). GGUF v3, architecture `qwen35`. File: 2856281728 bytes; stored tensor elements: 8953803264 (not a separately verified architectural parameter count). 427 tensors; types: F32, IQ2_XXS, Q2_K, Q4_K, Q5_K. Context metadata: 262144. Embedded gpt2 tokenizer, 248320 token entries. All descriptors aligned, nonoverlapping and within file bounds; metadata readable. Full payload checksum/content integrity was not scanned. Tensor names/dimensions/types/offsets are in model-metadata/*.json.

## Unavailable model aliases
Thrones/models/Huihui-Qwen3.5-2B-abliterated.Q4_K_M.gguf, Qwen2.5-0.5B-Instruct-abliterated-v3.Q4_K_M.gguf and lfm3-1.7b-heretic-q4km.gguf point to unavailable /media/d/downloads paths. These are not readable models currently. No drives were mounted. llama.cpp/models contains tokenizer-only GGUF fixtures, not language-model weights. No accessible Hugging Face safetensors model discovered in searched locations.

## Selection
User explicitly authorized replacing the missing 4B candidate with the existing 2B model and stopping its running server. Selected Huihui Qwen3.5 2B Abliterated i1-Q4_0, with mixed F32/Q4_0/Q4_1/Q6_K storage. It is not uniformly Q4_0. 9B remains a compatibility target only. Both are hybrid qwen35 with full attention and recurrent state; a generic dense-only transformer implementation is insufficient.
