import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import (
    GptOssConfig,
    GptOssForCausalLM,
    PreTrainedTokenizerFast,
    Qwen3Config,
    Qwen3ForCausalLM,
)


@pytest.fixture(autouse=True)
def deterministic():
    torch.set_num_threads(1)
    torch.manual_seed(91)


@pytest.fixture
def tokenizer():
    words = ["<pad>", "<unk>", "user", "assistant", "system", "one", "two", "Private"]
    vocab = {word: i for i, word in enumerate(words + [str(i) for i in range(24)])}
    backend = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = WhitespaceSplit()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        pad_token="<pad>",
        chat_template=(
            "{% for m in messages %}{{ m['role'] + ' ' + m['content'] + ' ' }}{% endfor %}"
            "{% if add_generation_prompt %}assistant{% endif %}"
        ),
    )


@pytest.fixture(params=["qwen3", "gpt_oss"])
def model(request):
    settings = {
        "vocab_size": 32,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "head_dim": 8,
        "num_key_value_heads": 1,
        "max_position_embeddings": 256,
        "pad_token_id": 0,
        "eos_token_id": None,
        "bos_token_id": 1,
    }
    if request.param == "qwen3":
        return Qwen3ForCausalLM(Qwen3Config(**settings)).eval()
    return GptOssForCausalLM(
        GptOssConfig(**settings, num_local_experts=4, num_experts_per_tok=2, rope_scaling=None)
    ).eval()
