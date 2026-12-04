# Stepwise Informativeness Search for Improving LLM Reasoning

## Added: AIME 2024 / MATH-500 evaluation

The original entry point targets MMLU-Pro.  The following additions are
input/evaluation adapters only; the stepwise search, attention selection and
novelty filtering are unchanged.

```bash
python Src/informative_search.py \
  --base_model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
  --dataset aime24 \
  --beam_size 3 --sample_size 1 \
  --premise_info_thres 0.7 --conc_threshold 0.4 \
  --max_generate_tokens 2048 \
  --output_file results/aime.json
```

* `--dataset aime24|math500|mmlu_pro`
* `--max_samples N` samples a deterministic subset (`--sample_seed`, default 42)
* `--max_generate_tokens` replaces the original hard-coded 1024-token cap
* `--max_hours` stops gracefully before a Kaggle session expires
* `--load_4bit` / `--load_8bit` load on one GPU (needed when the fp16 8B model
  does not fit on a single T4)
* `Src/utils/math_eval.py` extracts free-response answers and compares them
  with `math-verify` (with a SymPy/normalisation fallback)

For R1-Distill, use `--sample_size 1` (the paper's N=3, k=1 setting) and do not
pass `--is_selfselect`, because self-grounding is reported to fail for this
model.  The chat-template/start-of-response logic is model-agnostic, so
DeepSeek's `<｜Assistant｜>` template works as well as Llama-3's assistant
header.
