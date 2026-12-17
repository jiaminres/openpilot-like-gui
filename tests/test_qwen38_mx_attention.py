"""One-stream GPU tests with no game/model input or network requests."""
import pytest
import torch

from tools.diagnostics.qwen38_unit_mx import PLAIN, MX, unit_ptx


def test_mx_rewrite_is_opt_in_for_attention():
    text = ".target sm_120a\n.entry _attention_mx()\n{\n" + PLAIN + " {%d}, {%a}, {%b}, {%c};\n}"
    with pytest.raises(ValueError):
        unit_ptx(text)
    result = unit_ptx(text, entry="_attention_mx")
    assert MX in result and PLAIN not in result


sm120 = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()!=(12,0),
                           reason="Requires RTX 5090 SM120 kernels")


def make_data(t, start):
    from tools.diagnostics.qwen38_mx_attention import KV, _kv_put
    cap = (start + t + 31)//32*32
    torch.manual_seed(130)
    def tensor(n,h):
        return torch.randn((1,n,h,256),device="cuda",dtype=torch.bfloat16)
    k,v,q = tensor(cap,4), tensor(cap,4), tensor(t,24)
    kv=KV(cap,"cuda")
    length = torch.tensor([start],device="cuda",dtype=torch.int32)
    if start:
        _kv_put[((start+15)//16,4)](k,v,kv.k,kv.v,kv.ks,kv.vs,torch.zeros_like(length),
                                     1024,256,1024,256,cap,start,256,16,num_warps=4)
    return kv,q,k,v,length


@sm120
@pytest.mark.parametrize("start,t",[(0,1),(0,33),(23,1),(101,7),(0,1024),(31744,1015),(32759,734),(32759,1)])
def test_mx_attention(start,t):
    from flash_attn import flash_attn_with_kvcache
    kv,q,k,v,length = make_data(t,start)
    key, value = k[:,start:start+t], v[:,start:start+t]
    ref = flash_attn_with_kvcache(q,k,v,cache_seqlens=length+t,causal=True)
    out = kv(q,key,value,length,.0625)
    assert torch.isfinite(out).all() and length.item() == start
    assert (out.float()-ref.float()).norm() / ref.float().norm() < .09
    assert kv.audit[t]["op"] == MX
    if t>1:
        key[:,t//2:] *= 3
        value[:,t//2:] *= 7
        other = kv(q,key,value,length,.0625)
        torch.testing.assert_close(out[:,:t//2],other[:,:t//2],atol=0,rtol=0)


@sm120
def test_long_uniform_and_nonuniform_vscale():
    start = 32767
    kv,q,k,v,length = make_data(1,start)
    kv.k.zero_()
    kv.ks.fill_(1.)
    kv.v.fill_(448.)
    kv.vs.fill_(1/448)
    x=kv(q.zero_(), k[:,-1:].zero_(), v[:,-1:].fill_(1.),length,.0625)
    torch.testing.assert_close(x.float(),torch.ones_like(x).float(),atol=.001,rtol=0)
    kv.vs[:,::2] *= 4
    y=kv(q,k[:,-1:],v[:,-1:],length,.0625)
    torch.testing.assert_close(y.float(),torch.full_like(y,2.5).float(),atol=.01,rtol=0)
