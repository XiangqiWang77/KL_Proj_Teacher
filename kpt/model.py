"""One shared causal model, two prompt views and a common realized prefix."""

import argparse

import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch import Tensor
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    Mxfp4Config,
)

TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")


def model_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", required=True, help="HF ID or local model directory")
    parser.add_argument("--revision", help="Pin both tokenizer and model to this revision")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--seed", type=int, default=0)


def load_model(args):
    config = AutoConfig.from_pretrained(args.model, revision=args.revision)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    kwargs = {}
    quant = getattr(config, "quantization_config", None) or {}
    if quant.get("quant_method") == "mxfp4":
        kwargs["quantization_config"] = Mxfp4Config(dequantize=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        revision=args.revision,
        config=config,
        dtype=getattr(torch, args.dtype),
        device_map={"": args.device},
        **kwargs,
    )
    return model.eval(), tokenizer


def adapt(model, rank: int = 8, scale: int = 16, modules=TARGET_MODULES):
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=rank,
        lora_alpha=scale,
        target_modules=list(modules),
        lora_dropout=0.0,
        bias="none",
    )
    return get_peft_model(model, config).eval()


def prompt_ids(tokenizer, messages: list[dict], device) -> Tensor:
    ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    )
    if ids.ndim != 2 or len(ids) != 1 or ids.size(1) == 0:
        raise ValueError("Expected one nonempty chat prompt")
    return ids[0].to(device)


def _check_context(model, length: int) -> None:
    maximum = getattr(model.config, "max_position_embeddings", None)
    if maximum is not None and length > maximum:
        raise ValueError(
            f"Need {length} positions, model supports {maximum}. Reduce the token budget."
        )


@torch.no_grad()
def generate(model, prompt: Tensor, budget: int, *, greedy: bool = False) -> Tensor:
    """A single response, with the original sampled token IDs, including any stop token."""
    if budget <= 0:
        raise ValueError("Generation budget must be positive")
    _check_context(model, len(prompt) + budget)
    model.eval()
    settings = {} if greedy else {"temperature": 0.6, "top_p": 0.95, "top_k": 20}
    config = GenerationConfig(
        do_sample=not greedy,
        max_new_tokens=budget,
        use_cache=True,
        eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=model.generation_config.pad_token_id,
        bos_token_id=model.generation_config.bos_token_id,
        **settings,
    )
    output = model.generate(
        input_ids=prompt[None],
        attention_mask=torch.ones_like(prompt)[None],
        generation_config=config,
    )
    return output[0, len(prompt) :].clone()


def score(model, prompt: Tensor, response: Tensor) -> Tensor:
    """Row t predicts response[t] from prompt + response[:t]. No padding or extra EOS."""
    if prompt.ndim != 1 or response.ndim != 1 or not len(prompt) or not len(response):
        raise ValueError("Expected nonempty 1D prompt and response IDs")
    ids = torch.cat((prompt, response[:-1]))
    _check_context(model, len(ids))
    return model(input_ids=ids[None], use_cache=False, logits_to_keep=len(response)).logits[0]
