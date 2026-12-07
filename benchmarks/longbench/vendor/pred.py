# Excerpted (prompt-construction logic only) from the LongBench dataset repository's `pred.py`,
# commit 5e628be450b7e67fb7ae6e201bd6d8f7056f7672 (see SOURCE.txt). MIT licence; not modified except
# for this trim: the original file also loads and runs several non-Qwen models (llama2, longchat,
# xgen, internlm, chatglm, vicuna) across GPU processes. That code is removed because this release
# only scores Qwen3. Only the per-sample prompt construction is kept, for attribution and for
# comparison with the same logic in `benchmarks/longbench/build_prompts.py`. Tasks outside the
# no-chat list use the "else" branch (build_chat with each model's own chat template); the no-chat
# tasks, including TriviaQA, use the prompt as-is.
#
# The five lines below are copied verbatim from the original `get_pred`, reindented out of that
# function's per-sample loop body; `tokenizer`, `prompt`, `dataset`, `max_length`, `model_name` are its
# loop-scope names, unchanged.
"""
tokenized_prompt = tokenizer(prompt, truncation=False, return_tensors="pt").input_ids[0]
if len(tokenized_prompt) > max_length:
    half = int(max_length/2)
    prompt = tokenizer.decode(tokenized_prompt[:half], skip_special_tokens=True)+tokenizer.decode(tokenized_prompt[-half:], skip_special_tokens=True)
if dataset not in ["trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"]: # chat models are better off without build prompts on these tasks
    prompt = build_chat(tokenizer, prompt, model_name)
"""
