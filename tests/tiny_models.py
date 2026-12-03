"""Tiny local tokenizer and Gemma 4 model for tests (no downloads)."""
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import Gemma4ForCausalLM, Gemma4TextConfig, PreTrainedTokenizerFast


def tokenizer():
    raw = Tokenizer(models.WordLevel({'[PAD]': 0, '[EOS]': 1, '[UNK]': 2,
        'user': 3, 'assistant': 4, 'system': 5, ':': 6, 'a': 7, 'b': 8, 'ok': 9, 'bad': 10}, unk_token='[UNK]'))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    result = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token='[PAD]', eos_token='[EOS]', unk_token='[UNK]')
    result.chat_template = "{% for m in messages %}{{ m['role'] + ': ' + m['content'] + ' [EOS] ' }}{% endfor %}{% if add_generation_prompt %}{{ 'assistant: ' }}{% endif %}"
    return result


def tiny_base():
    config = Gemma4TextConfig(vocab_size=32, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        max_position_embeddings=128, vocab_size_per_layer_input=32, hidden_size_per_layer_input=8,
        layer_types=['sliding_attention', 'full_attention'], sliding_window=32,
        pad_token_id=0, eos_token_id=1, bos_token_id=2)
    return Gemma4ForCausalLM(config)
