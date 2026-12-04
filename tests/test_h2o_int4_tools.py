"""Execution traces, H2O cache, INT4 kernels and tool sandbox tests."""
import copy
import json
import subprocess

import pytest
import torch

from gos_h2o import h2o_generate, H2OConfig, h2o_session
from gos_int4 import PackedInt4
from gos_tools import parse_tool_call, gated_tool_turns
from unified_data import normalize_row, assistant_tokens, actuator_targets, token_windows, UnifiedCollator
from tiny_models import tiny_base, tokenizer


def test_tool_trace_targets_and_measured_feedback_reinjection():
    tok = tokenizer()
    messages = normalize_row({'query':'Fix a bug', 'tool_interactions':[
        {'code': 'print(1)', 'sandbox_raw_return': '1', 'success': True}], 'answer':'ok'})
    ids, labels, friction = assistant_tokens(messages, tok)
    targets = actuator_targets(messages, tok, ids, labels)
    assert [value for value in targets if value >= 0] == [1.0, 0.0]
    assert 0.0 in friction
    windows = list(token_windows(ids, labels, friction, 32, 4, {'tool_targets':targets}))
    batch = UnifiedCollator(tok.pad_token_id)(windows)
    assert batch['tool_targets'].ge(0).any()
    call = '<tool_call>' + json.dumps({'name':'python','code':'print(1)'}) + '</tool_call>'
    turns = iter([call, 'fixed'])
    observed = []
    def generate(history):
        observed.append(copy.deepcopy(history))
        return next(turns)
    text, history, records = gated_tool_turns([{'role':'user','content':'task'}], generate, lambda *_:0.99,
        executor=lambda code:{'feedback':'measured output 1', 'success':True})
    assert text == 'fixed' and len(records) == 1
    assert observed[-1][-1]['content'] == '[Tool result]\nmeasured output 1'
    with pytest.raises(ValueError):
        parse_tool_call('<tool_call>{"name":"shell","code":"touch /tmp/x"}</tool_call>')
    called = []
    gated_tool_turns([{'role':'user','content':'task'}], lambda _:call, lambda *_:0.01,
        executor=lambda _:called.append(True))
    assert not called


@pytest.mark.parametrize('width', [7, 32, 65])
def test_int4_error_bounds_and_eviction(width):
    tensor = torch.randn(1, 2, 6, width)
    packed = PackedInt4.pack(tensor)
    restored = packed.unpack()
    # Every value's absolute quantization error is <= half a group scale.
    scales = packed.scales.repeat_interleave(32, -1)[..., :width]
    assert ((restored-tensor).abs() <= scales / 2 + 1e-6).all()
    selected = torch.tensor([[0,3,5],[1,2,5]])
    torch.testing.assert_close(packed.gather_tokens(selected).unpack(), restored.gather(2, selected[None,:,:,None].expand(1,2,3,width)))
    assert PackedInt4.pack(torch.randn(1,2,8,128,dtype=torch.bfloat16)).storage_bytes() < 1*2*8*128*2


@pytest.mark.parametrize('shared', [False, True])
def test_hybrid_sliding_absolute_positions_and_shared_kv(shared):
    from transformers import Gemma4ForCausalLM
    cfg = tiny_base().config
    cfg.sliding_window = 4
    if shared:
        cfg.num_hidden_layers = 4
        cfg.layer_types = ['sliding_attention','full_attention'] * 2
        cfg.num_kv_shared_layers = 2
        # Per-layer properties are built by config initialization.
        values = cfg.to_dict()
        values.pop('per_layer_config', None)
        values.pop('layer_overrides', None)
        values.pop('_heterogeneity_spec', None)
        cfg = type(cfg)(**values)
    model = Gemma4ForCausalLM(cfg).eval()
    ids = torch.tensor([[2,7,8,9,7,8,9,7,8,9]])
    with torch.no_grad():
        expected = model(ids, use_cache=False, logits_to_keep=1).logits
        with h2o_session(model, H2OConfig(16,16)) as session:
            for index in range(ids.shape[1]):
                session['position'] = index
                actual = model(ids[:,index:index+1], position_ids=torch.tensor([[index]]),
                    attention_mask={'full_attention':None,'sliding_attention':None}, use_cache=False, logits_to_keep=1).logits
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    _, stats = h2o_generate(model, ids, 3, heavy_tokens=0, recent_tokens=3, policy='sliding', kv_quantization='int4')
    assert stats['retained_tokens_per_head'] == 3 and stats['cache_policy'] == 'sliding'


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_triton_quantization():
    torch.manual_seed(0)  # Regression: BF16 values exactly on half-step boundaries.
    x = torch.randn(1, 3, 5, 65, device='cuda', dtype=torch.bfloat16)
    actual = PackedInt4.pack(x, kernel='triton')
    expected = PackedInt4.pack(x)
    torch.testing.assert_close(actual.unpack(), expected.unpack(), rtol=0, atol=0)


def test_docker_tool_bounds_output_and_keeps_container_restrictions(monkeypatch):
    import io
    import gos_tools
    commands = []
    monkeypatch.setattr(gos_tools.shutil, 'which', lambda _: '/usr/bin/docker')
    monkeypatch.setattr(gos_tools.subprocess, 'run', lambda command, **kwargs: subprocess.CompletedProcess(command, 0))
    class Process:
        def __init__(self, command, **kwargs):
            commands.append(command)
            self.stdin = io.BytesIO()
            self.stdout = io.BytesIO(b'a' * 100000)
            self.stderr = io.BytesIO(b'error detail')
            self.returncode = 42
        def wait(self, timeout):
            return self.returncode
    monkeypatch.setattr(gos_tools.subprocess, 'Popen', Process)
    result = gos_tools.execute_python('print(1)', output_limit=128)
    assert result['success'] and len(result['stdout']) == 128
    assert result['stderr'] == 'error detail'
    assert '--network=none' in commands[0] and '--read-only' in commands[0]
    assert '--pull=never' in commands[0] and '--user=65534:65534' in commands[0]
