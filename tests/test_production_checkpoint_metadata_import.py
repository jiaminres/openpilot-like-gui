"""Fresh GUI-like metadata processes must never import tensor/model stacks."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import textwrap
import unittest


_ROOT = Path(__file__).resolve().parents[1]
_CHILD_PREFIX = """
import sys,json,pathlib,struct,tempfile
sys.path.insert(0, REPO_ROOT)
import guipilot.training.production_checkpoint as pc
def check_lightweight():
    forbidden=[n for n in sys.modules if n.split('.')[0] in ('torch','fla','cupy')
               or n=='guipilot.models' or n.startswith('guipilot.models.')
               or n=='guipilot.training.parameter_store']
    assert not forbidden, forbidden
check_lightweight()
"""
_FIXTURE_CODE = """
def write_artifact(root, step, *, corrupt=None):
    directory=root/f'step-{step:09d}'
    directory.mkdir(parents=True)
    sizes={'BF16':2,'F16':2,'F32':4,'F64':8,'I64':8,'I32':4,'I16':2,'I8':1,'U8':1,'BOOL':1}
    header={}
    offset=0
    for dtype,size in sizes.items():
        header[f'parameter_{dtype}']={'dtype':dtype,'shape':[2],'data_offsets':[offset,offset+2*size]}
        offset+=2*size
    if corrupt=='dtype':
        header['parameter_F32']['dtype']='NOT_A_DTYPE'
    elif corrupt=='offset':
        header['parameter_F32']['data_offsets'][1]+=100
    raw=json.dumps(header,separators=(',',':')).encode()
    raw+=b' '*((-len(raw))%8)
    shard=directory/'model-00001-of-00001.safetensors'
    shard.write_bytes(struct.pack('<Q',len(raw))+raw+b'\\0'*offset)
    weight_map={name:shard.name for name in header}
    if corrupt=='missing_name':
        del weight_map['parameter_F32']
    index=directory/'model.safetensors.index.json'
    index.write_text(json.dumps({'weight_map':weight_map,'metadata':{'format':'pt','total_size':offset}}))
    if corrupt:
        return directory,(index,shard)
    state={'current_epoch_step':step,'training_run_id':'metadata-test-run','dataset_fingerprint':'metadata-test-data',
           'lora_recipe':{'head_rank':32},'epoch_steps_at_save':10,'micro_batch_size':1,'max_context_tokens':128,
           'supervision_policy':'all','history_turn_sample_ratio':1.0,'gradient_accumulation_steps':1}
    pc.save_production_checkpoint_manifest(directory,artifact_type=pc.FULL_STEP_CHECKPOINT,
        completed_epochs=0,target_epochs=1,global_step=step,weight_files=(index,shard),
        full_weight_coverage=True,training_state=state,tokenizer={})
    return directory,(index,shard)
"""


class ProductionMetadataFreshImportTests(unittest.TestCase):
    def run_child(self, body, *, fixture=False):
        code = f"REPO_ROOT={str(_ROOT)!r}\n" + textwrap.dedent(_CHILD_PREFIX)
        if fixture:
            code += textwrap.dedent(_FIXTURE_CODE)
        code += textwrap.dedent(body)
        result = subprocess.run([sys.executable, "-I", "-c", code], cwd=_ROOT,
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        return json.loads(result.stdout)

    def test_import_and_public_metadata_symbols_are_lightweight(self):
        result = self.run_child("""
            from guipilot.training.production_checkpoint import (
                ProductionCheckpointMetadata,load_production_checkpoint_manifest,
                find_latest_verified_production_checkpoint,same_checkpoint_trajectory,
                validate_training_output_run)
            check_lightweight()
            assert 'numpy' not in sys.modules
            print(json.dumps({'torch_imported':'torch' in sys.modules,'models_imported':'guipilot.models' in sys.modules}))
        """)
        self.assertEqual(result, {"torch_imported": False, "models_imported": False})

    def test_metadata_load_verify_lookup_identity_and_prune_without_torch(self):
        result = self.run_child("""
            with tempfile.TemporaryDirectory() as temporary:
                root=pathlib.Path(temporary)
                first,_=write_artifact(root,1)
                second,_=write_artifact(root,2)
                one=pc.load_production_checkpoint_manifest(first)
                two=pc.load_production_checkpoint_manifest(second)
                assert one.verified and two.verified
                assert pc.verify_production_checkpoint_manifest(first)
                latest=pc.find_latest_verified_production_checkpoint(root)
                assert latest.artifact_dir==second
                assert pc.same_checkpoint_trajectory(one,two)
                assert pc.checkpoint_run_identity(one)==pc.checkpoint_run_identity(two)
                pc.validate_training_output_run(root,resume=two)
                assert not pc.prune_previous_verified_step_checkpoints(root,keep=two,protected_artifact_dirs=(first,))
                assert first.is_dir()
                removed=pc.prune_previous_verified_step_checkpoints(root,keep=two)
                assert removed==(first.resolve(),) and not first.exists() and second.is_dir()
                check_lightweight()
                print(json.dumps({'verified':True,'latest':latest.global_step,'pruned_only_older':True,
                                  'torch_imported':'torch' in sys.modules,'models_imported':'guipilot.models' in sys.modules}))
        """, fixture=True)
        self.assertEqual(result, {"verified": True, "latest": 2, "pruned_only_older": True,
                                  "torch_imported": False, "models_imported": False})

    def test_bf16_float64_integer_header_validation_uses_no_tensor_access(self):
        result = self.run_child("""
            real_open=pc.safe_open
            observed=set()
            class HeaderOnly:
                def __init__(self,path,**kwargs):
                    assert kwargs=={'framework':'np'},kwargs
                    self.handle=real_open(path,**kwargs)
                def __enter__(self):
                    self.context=self.handle.__enter__()
                    return self
                def __exit__(self,*args):
                    return self.handle.__exit__(*args)
                def keys(self):
                    return self.context.keys()
                def get_slice(self,name):
                    value=self.context.get_slice(name)
                    observed.add(value.get_dtype())
                    return value
                def get_tensor(self,*args,**kwargs):
                    raise AssertionError('Metadata must not read any tensor payload')
            pc.safe_open=HeaderOnly
            with tempfile.TemporaryDirectory() as temporary:
                root=pathlib.Path(temporary)
                directory,_=write_artifact(root,1)
                assert pc.load_production_checkpoint_manifest(directory).verified
            check_lightweight()
            assert observed=={'BF16','F16','F32','F64','I64','I32','I16','I8','U8','BOOL'},observed
            print(json.dumps({'dtypes':sorted(observed),'tensor_accesses':0,'torch_imported':'torch' in sys.modules}))
        """, fixture=True)
        self.assertEqual(result["tensor_accesses"], 0)
        self.assertFalse(result["torch_imported"])
        self.assertEqual(len(result["dtypes"]), 10)

    def test_corrupt_header_dtype_offsets_and_name_coverage_still_rejected(self):
        result = self.run_child("""
            results={}
            with tempfile.TemporaryDirectory() as temporary:
                root=pathlib.Path(temporary)
                for step,problem in enumerate(('dtype','offset','missing_name'),1):
                    directory,files=write_artifact(root,step,corrupt=problem)
                    results[problem]=pc._verify_weight_file_set(directory,files)
            assert not any(results.values()),results
            check_lightweight()
            print(json.dumps(results))
        """, fixture=True)
        self.assertEqual(result, {"dtype": False, "offset": False, "missing_name": False})


if __name__ == "__main__":
    unittest.main()
