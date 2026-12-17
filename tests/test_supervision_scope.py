from copy import deepcopy
import hashlib
import json

import pytest

from guipilot.supervision_scope import (
    MOUSE_COORDINATES_ONLY,EXCLUDE_START_TOKENS,INCLUDE_START_TOKENS,
    resolve_supervision_scope,saved_supervision_scope,train_start_tokens_for_scope,
)
from guipilot.training.token_loss_policy import (
    TokenLossPolicy,LOSS_MASK_POLICY,COORDINATE_MASK_POLICY,loss_mask_policy_for_scope,
)


def test_three_scopes_preserve_boolean_legacy_interpretation():
    assert resolve_supervision_scope()==INCLUDE_START_TOKENS
    assert resolve_supervision_scope(train_start_tokens=False)==EXCLUDE_START_TOKENS
    assert saved_supervision_scope({})==INCLUDE_START_TOKENS
    assert saved_supervision_scope({'train_start_tokens':False})==EXCLUDE_START_TOKENS
    assert not train_start_tokens_for_scope(MOUSE_COORDINATES_ONLY)
    assert saved_supervision_scope({'supervision_scope':MOUSE_COORDINATES_ONLY,'train_start_tokens':False})==MOUSE_COORDINATES_ONLY
    with pytest.raises(ValueError,match='disagrees'):
        saved_supervision_scope({'supervision_scope':MOUSE_COORDINATES_ONLY,'train_start_tokens':True})
    with pytest.raises(ValueError):
        resolve_supervision_scope('all')


@pytest.mark.parametrize('starts',[False,True])
def test_normal_profiles_keep_original_version1_bytes_and_checksum(starts):
    profile=TokenLossPolicy.from_counts({9:2,10:1},ordered_data_fingerprint='a'*64,train_start_tokens=starts)
    expected=dict(format='guipilot.token_loss_policy',version=1,kind='inverse_frequency',
        mask_policy=LOSS_MASK_POLICY,train_start_tokens=starts,ordered_data_fingerprint='a'*64,
        reference={'numerator':3,'denominator':2},counts=[[9,2],[10,1]])
    expected_hash=hashlib.sha256(json.dumps(expected,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    assert profile.to_dict()=={**expected,'checksum':expected_hash}
    assert profile.supervision_scope==(INCLUDE_START_TOKENS if starts else EXCLUDE_START_TOKENS)
    assert TokenLossPolicy.from_dict(profile.to_dict())==profile


def test_coordinate_profile_version2_binds_scope_mask_and_counts_without_new_smoothing():
    profile=TokenLossPolicy.from_counts({9:2,10:1},ordered_data_fingerprint='a'*64,
        train_start_tokens=False,supervision_scope=MOUSE_COORDINATES_ONLY)
    saved=profile.to_dict()
    assert saved['version']==2 and saved['supervision_scope']==MOUSE_COORDINATES_ONLY
    assert saved['mask_policy']==COORDINATE_MASK_POLICY
    assert profile.weight_for_token(9)==.75 and profile.weight_for_token(10)==1.5
    assert TokenLossPolicy.from_dict(saved)==profile
    for key,value in (('supervision_scope',EXCLUDE_START_TOKENS),('mask_policy',LOSS_MASK_POLICY),('train_start_tokens',True)):
        broken=deepcopy(saved)
        broken[key]=value
        with pytest.raises(ValueError):
            TokenLossPolicy.from_dict(broken)
    assert loss_mask_policy_for_scope(MOUSE_COORDINATES_ONLY)==COORDINATE_MASK_POLICY
