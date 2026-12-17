import torch
from torch import nn
import pytest

from guipilot.training.cpu_adamw import CpuAdamWConfig,CpuAdamWStateStore
from guipilot.training.parameter_store import CpuMasterParameterStore


@pytest.mark.parametrize('path',['serial','parallel','bucket'])
def test_newly_activated_parameter_uses_first_update_bias_not_old_global_counter(path):
    model=nn.Module()
    model.old=nn.Parameter(torch.tensor([.5,-.7]))
    model.new=nn.Parameter(torch.tensor([.3,-.9]))
    reference=nn.ParameterDict({'old':nn.Parameter(model.old.detach().clone()),'new':nn.Parameter(model.new.detach().clone())})
    store=CpuMasterParameterStore.from_model(model,dtype=torch.float32)
    config=CpuAdamWConfig(learning_rate=.01,weight_decay=.03,update_chunk_numel=1)
    optimizer=CpuAdamWStateStore(store,('old','new'),config)
    expected=torch.optim.AdamW(reference.parameters(),lr=.01,weight_decay=.03)
    def update(values):
        if path=='serial':
            return optimizer.apply_gradients(values)
        if path=='parallel':
            return optimizer.apply_gradients_parallel(values,max_workers=2,update_chunk_numel=1)
        return optimizer.apply_bucketed_gradients_parallel(values,gradient_bucket_storages={},max_workers=2,update_chunk_numel=1)
    try:
        for index in range(5):
            gradients={'old':torch.tensor([.4,-.2])*(index+1)}
            if index==4:
                gradients['new']=torch.tensor([.7,-.3])
            expected.zero_grad(set_to_none=True)
            for name,value in gradients.items():
                reference[name].grad=value.clone()
            expected.step()
            update(gradients)
        assert optimizer.step==5 and optimizer.parameter_steps=={'old':5,'new':1}
        for name in ('old','new'):
            torch.testing.assert_close(store.tensor(name),reference[name],rtol=1e-6,atol=1e-7)
    finally:
        optimizer.close()


def test_legacy_global_restore_and_exact_named_restore_are_distinct_and_validated():
    model=nn.Linear(2,2)
    store=CpuMasterParameterStore.from_model(model,dtype=torch.float32)
    optimizer=CpuAdamWStateStore(store,('weight','bias'))
    optimizer.restore_step(12)
    assert optimizer.parameter_steps=={'weight':12,'bias':12}
    optimizer.restore_step(12,parameter_steps={'weight':10,'bias':0})
    assert optimizer.parameter_steps=={'weight':10,'bias':0}
    for mapping in ({'weight':10},{'weight':13,'bias':0},{'weight':True,'bias':0}):
        with pytest.raises(ValueError,match='per-parameter Adam steps'):
            optimizer.restore_step(12,parameter_steps=mapping)
