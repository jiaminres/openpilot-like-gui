"""Offline checks: no desktop window or OS input required."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from PIL import Image

from guipilot.capture.preprocess import rgb_to_yuv420_6ch
from guipilot.capture.screen import PillowScreenSource
from guipilot.data.session_training import load_history_rgb
from guipilot.mission.chat_history import ChatHistory
from guipilot.mission.runner import Telemetry, decode_pairs
from guipilot.mission.timeline import Cut
from guipilot.subtask_text import THINK_OPEN_ID, THINK_CLOSE_ID
from guipilot.window_actions import WINDOW_END_ID, _DT, _TEXT, _HOLD, _EDGES
from tests.test_mission_runtime import config


class Text:
    def __init__(self, line=""):
        self.line = line

    def encode(self, text, **kw):
        return {" A5 a5":[357,20,264,20], " A5 a5 A5":[357,20,264,20,357,20],
                " A5 a5 a5":[357,20,264,20,264,20]}.get(text,[998])

    def decode(self, ids, **kw):
        return "".join({THINK_OPEN_ID:"<think>",THINK_CLOSE_ID:"</think>",
                        100:"确认",101:self.line,198:"\n"}.get(i,_TEXT.get(i,"?"))for i in ids)


def decode(ids, *, line="", cold=False, width=500, cut=Cut(), text_only=False):
    received = []
    stats = Telemetry(Mock())
    stats.begin(1,0)
    def provider(request):
        n=len(request.prefix_token_ids)
        assert n < len(ids), "decoder read beyond the window"
        logits=torch.zeros(max(ids)+1)
        logits[ids[n]]=1
        return logits
    result=decode_pairs(provider,Text(line),cut,config(),check=lambda:None,telemetry=stats,
                        dispatch=lambda x:received.append((x,stats.calls)),allow_dialogue=True,
                        text_only=text_only,window_ms=width,cold_start=cold)
    return result,received,stats


@pytest.mark.parametrize("note",[False,True])
def test_missing_space_reparsed_only_after_eos(note):
    ids=([THINK_OPEN_ID,100,THINK_CLOSE_ID,198] if note else [])+[101,WINDOW_END_ID]
    (groups,_),sent,stats=decode(ids,line="A5 a5")
    assert [g.state.keys_down for g in groups]==[("A",),()]
    assert [v for g,v in sent]==[len(ids)]*2
    assert stats.stream_ids==ids


@pytest.mark.parametrize("text",["示例：A5 a5","A5 a5\n仅供参考","A5 a5 a5","A5 a5？","请不要执行\nA5 a5"])
def test_do_not_execute_ambiguous_or_invalid_short_codes(text):
    (groups,reply),sent,_=decode([101,WINDOW_END_ID],line=text)
    assert not groups and not sent and reply.kind=="reply"


def test_no_repair_for_grants():
    (groups,reply),sent,_=decode([101,WINDOW_END_ID],line="A5 a5",text_only=True)
    assert not groups and not sent and reply.kind=="reply"


def hold(ms):
    return [_HOLD,_DT[ms][1]]


def test_horizon_before_release_respects_state_and_pending_queue():
    a=_EDGES["key_down","A"]
    for cut in (Cut(),Cut(prefix_ids=tuple(hold(200)),pending_ms=200)):
        (groups,_),sent,stats=decode([a,_DT[500][1],264,20,WINDOW_END_ID],cut=cut)
        assert len(sent)==1 and stats.calls==2
        assert groups[-1].state.keys_down==("A",)
        assert groups[-1].duration_ms==500
    # Only a true cold start owns the additional 320ms. The edge at
    # 800ms is accepted in full. No EOS or following edge is required.
    (groups,_),sent,stats=decode([*hold(500),*hold(300),*hold(2000)],cold=True)
    assert [g.offset_ms for g in groups]==[0,500,800]
    assert groups[-1].duration_ms==2000 and stats.calls==6


@pytest.mark.parametrize("width",[500,750,1000])
def test_stop_before_new_action_at_exact_boundary(width):
    (groups,_),sent,stats=decode([*hold(width),357,20,WINDOW_END_ID], width=width)
    assert len(groups)==len(sent)==1 and stats.calls==2


def test_history_independently_uses_training_resize_for_an_odd_capture(tmp_path):
    frame=np.random.default_rng(19).integers(0,256,(729,1296,3),dtype=np.uint8)
    path=tmp_path/"frame.png"
    Image.fromarray(frame).save(path)
    raw=PillowScreenSource(grabber=lambda _: Image.open(path)).frame()
    assert raw.shape==frame.shape and np.array_equal(raw,frame)
    model=SimpleNamespace(training_mode="joint",config=SimpleNamespace(vision=SimpleNamespace(
        image_width=672,image_height=384)))
    history=ChatHistory(config(),model)
    history.observe(raw,0,Cut())
    expected=rgb_to_yuv420_6ch(load_history_rgb(path))
    assert expected.shape==(6,384,672)
    assert np.array_equal(history.previous[1],expected)
