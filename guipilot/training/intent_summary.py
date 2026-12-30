"""Greedy, text-only decoding on the same frozen base and live LoRA weights."""
from __future__ import annotations

from contextlib import ExitStack, nullcontext
import logging
from time import perf_counter

import torch

from guipilot.models.gui_tokens import QWEN_IM_END_TOKEN_ID
from guipilot.data.intent_memory import SUMMARY_THINK_LIMIT, SummaryTooLong
from guipilot.subtask_text import THINK_OPEN_ID, THINK_CLOSE_ID


LOG = logging.getLogger("guipilot.training")


def _thinking_slots(prompt):
    # Qwen 的 <think> 和 </think> 是原生词元，但并不一定列在 all_special_ids 中。
    # 前缀已经提供 <think> 和换行；另为结束标记、分隔空行各留一个位置。
    return SUMMARY_THINK_LIMIT + 2 if THINK_OPEN_ID in prompt[-2:] else 0


@torch.no_grad()
def _decode(tokenizer, device, limit, next_logits, *, thinking_slots=0):
    generated = []
    # 一次摘要内词表不变。len(tokenizer) 包含新增词元，不能用基础
    # vocab_size 替代，也不必在每个解码步重新查询完整词表。
    vocab_size = len(tokenizer)
    eos = {QWEN_IM_END_TOKEN_ID}
    if isinstance(getattr(tokenizer, "eos_token_id", None), int):
        eos.add(tokenizer.eos_token_id)
    special = {i for i in tokenizer.all_special_ids if 0 <= i < vocab_size} - eos
    special.update(i for i in (THINK_OPEN_ID, THINK_CLOSE_ID) if i < vocab_size)
    blocked = torch.tensor(sorted(special), device=device, dtype=torch.long)
    started = perf_counter()

    def select(mask):
        logits = next_logits(generated)[:vocab_size].to(dtype=torch.float32, copy=True)
        if not torch.isfinite(logits).all().item():
            raise RuntimeError("历史摘要 logits 出现非有限数")
        logits.index_fill_(0, mask, -torch.inf)
        return int(logits.argmax().item())

    if thinking_slots:
        # 两阶段共用同一份临时 KV。只允许在第一阶段结束思考；推导不解码为
        # 字符串，不打印、不存盘，也不挤占正文 3,000 词元的重写阈值。
        thinking_mask = torch.tensor(sorted(special - {THINK_CLOSE_ID}), device=device, dtype=torch.long)
        for _ in range(thinking_slots - 2):
            token = select(thinking_mask)
            if token in eos or token == THINK_CLOSE_ID:
                break
            generated.append(token)
        else:
            next_logits(generated)  # The final allowed token has not yet entered the cache.
            LOG.warning("历史摘要思考达到预算，结束思考并生成正文")
        LOG.info("历史摘要思考 | %d 词元 | %.2f 秒", len(generated), perf_counter()-started)
        generated.append(THINK_CLOSE_ID)
        next_logits(generated)  # 将结束标记送入 KV，随后预填 Qwen 原生的空行。
        separator, = tokenizer.encode("\n\n", add_special_tokens=False)
        generated.append(separator)
    body_start = len(generated)
    for _ in range(limit):
        token = select(blocked)
        if token in eos:
            break
        generated.append(token)
        count = len(generated) - body_start
        if count % 128 == 0:
            LOG.info("历史摘要正文解码 | %d 词元 | %.2f 秒", count, perf_counter()-started)
    else:
        # EOS in the last available slot means 2,999 body tokens, which
        # is valid. 3,000 body tokens are not a completed summary.
        raise SummaryTooLong
    LOG.debug("历史摘要解码结束 | 正文 %d 词元 | %.2f 秒", len(generated)-body_start, perf_counter()-started)
    return tokenizer.decode(generated[body_start:], skip_special_tokens=False,
                            clean_up_tokenization_spaces=False).strip()


@torch.no_grad()
def generate_summary(runtime, tokenizer, prompt, limit, *, resident=False):
    """One isolated KV cache per summary. Never advance the training cache or optimizer."""
    workspace = getattr(runtime.model, "phase_workspace", None)
    with (workspace.summary() if workspace is not None else nullcontext()):
        return _generate_bound_summary(runtime, tokenizer, prompt, limit, resident=resident)


def _generate_bound_summary(runtime, tokenizer, prompt, limit, *, resident=False):
    qwen = runtime.model.qwen
    text = qwen.model.language_model
    manager = runtime.backbone_resident_manager
    layers = tuple(range(len(text.layers)))
    device = runtime.resolved_device
    states = [(mod, mod.training) for mod in qwen.modules()]
    limit_position = getattr(text.config, "max_position_embeddings", None)
    thinking_slots = _thinking_slots(prompt)
    capacity = limit + thinking_slots
    if limit_position and len(prompt)+capacity > limit_position:
        raise ValueError("历史意图摘要提示超过文本主干的最大长度")
    try:
        qwen.eval()
        if resident and torch.device(device).type == "cuda" and limit >= 8:
            from guipilot.training.summary_decode import SummaryReplay, summary_decode_scope

            # Prefill with the trainer. Capture only one fixed-shape token,
            # using the same W4 tensors and the current LoRA, never a second model.
            ids = torch.tensor([prompt], device=device, dtype=torch.long)
            output = text(input_ids=ids, use_cache=True)
            first = qwen.lm_head(output.last_hidden_state[:, -1:, :])[0, 0]
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            try:
                with torch.cuda.stream(stream), summary_decode_scope(text, runtime.streaming_cache.frozen_compute, device):
                    replay = SummaryReplay(qwen, output.past_key_values, len(prompt), capacity, device)
                    LOG.info("摘要解码 | W4A8 · MXFP8 投影 + CUDA Graph | 复用当前 LoRA")
                    return _decode(tokenizer, device, limit, lambda tokens: replay(tokens[-1]) if tokens else first,
                                   thinking_slots=thinking_slots)
            finally:
                stream.synchronize()
        cache = None

        def next_logits(generated):
            nonlocal cache
            ids = torch.tensor([generated[-1:] if generated else prompt], device=device, dtype=torch.long)
            with (nullcontext() if resident else manager.parameter_execution(layers, retain_for_backward=False)):
                output = text(input_ids=ids, past_key_values=cache, use_cache=True)
            cache = output.past_key_values
            if cache is None:
                raise RuntimeError("历史摘要需要增量 KV 缓存")
            return qwen.lm_head(output.last_hidden_state[:, -1:, :])[0, 0]

        return _decode(tokenizer, device, limit, next_logits, thinking_slots=thinking_slots)
    finally:
        for mod, training in states:
            mod.training = training
        if not resident:
            manager.reset_execution_state()


def _load_text_once(stack, runtime, prompt_length, limit):
    manager = runtime.backbone_resident_manager
    device = torch.device(runtime.resolved_device)
    store = getattr(manager, "backbone_store", None)
    if (device.type != "cuda" or store is None or manager.post_materialize is not None
            or not any(name.endswith(".weight_packed") for name in store.names)):
        return False
    required = store.bucket_layout.total_bytes
    required += getattr(getattr(runtime.model, "phase_workspace", None), "summary_bytes", 0)
    # Leave room for request-local linear states/KV, MX packing and prefill.
    # Inspect free memory after flushing only inactive allocator blocks.
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info(device)
    headroom = (3 << 30) + (prompt_length + limit) * (256 << 10)
    if free < required + headroom:
        LOG.info("摘要显存余量不足，沿用分层加载 | 可用 %.2f GiB", free/2**30)
        return False
    try:
        stack.enter_context(manager.temporary_full_backbone())
    except torch.cuda.OutOfMemoryError:
        LOG.warning("摘要整塔加载显存不足，已还原分层加载")
    else:
        LOG.info("摘要文本主干已整塔加载 | %.2f GiB | 复用 LoRA 与词表", required/2**30)
        return True
    # Let the exception traceback release partial device tensors first.
    torch.cuda.empty_cache()
    return False


@torch.no_grad()
def prepare_intent_memory(runtime, cycler):
    plan = getattr(cycler, "samples", None)
    memory = getattr(plan, "memory", None)
    if memory is None:
        return {}
    epoch, index = divmod(cycler.sample_cursor, len(plan))
    sample = plan[index]
    start = perf_counter()
    resident = None
    loaded_bytes = 0
    device = torch.device(runtime.resolved_device) if runtime is not None else torch.device("cpu")

    def summarize(ids, limit):
        nonlocal resident, loaded_bytes
        if resident is None:
            before = torch.cuda.memory_allocated(device) if device.type == "cuda" else 0
            resident = _load_text_once(stack, runtime, len(ids), limit + _thinking_slots(ids))
            if resident:
                loaded_bytes = torch.cuda.memory_allocated(runtime.resolved_device) - before
        LOG.info("正在压缩历史意图 | 样本 %d | 文本输入 %d 词元", index, len(ids))
        started = perf_counter()
        retry = False
        try:
            result = generate_summary(runtime, memory.tokenizer, ids, limit, resident=resident)
        except torch.cuda.OutOfMemoryError:
            if not resident:
                raise
            retry = True
        if retry:
            # A co-running process can consume memory after the initial check.
            # Unwind the failed decoder and its KV before trying the *same*
            # prompt once through the normal layer schedule. Keep previous
            # completed summaries; never retry training itself.
            stack.close()
            resident = False
            torch.cuda.empty_cache()
            LOG.warning("摘要解码显存不足，已卸载文本主干，按 R=%d 重试当前摘要",
                        runtime.schedule.max_resident_layers)
            result = generate_summary(runtime, memory.tokenizer, ids, limit)
        LOG.info("已生成历史意图摘要 | 样本 %d | %d 字 | %.2f 秒", index, len(result), perf_counter()-started)
        return result

    try:
        with ExitStack() as stack:
            count = memory.resolve(sample.intent_request, epoch, summarize, logger=LOG)
    finally:
        if resident:
            torch.cuda.empty_cache()
            LOG.info("摘要文本主干已释放 | 恢复训练 R=%d", runtime.schedule.max_resident_layers)
    elapsed = perf_counter()-start
    request = sample.intent_request
    tokens = len(memory.messages[request.key]) if request else 0
    if count:
        LOG.info("历史意图摘要 | 样本 %d | 新生成 %d 条 | 记忆 %d 词元 | 用时 %.2f 秒",
                 index, count, tokens, elapsed)
        # resolve 可能补算多级摘要。只打印本次真正写入前缀的最终文本，
        # 并将换行收在同一条日志中，不改变模型输入或 JSONL 指标。
        summary = memory.records[request.key]
        LOG.info("历史摘要正文 | 样本 %d | %s", index, " ".join(summary.splitlines()))
    if sample.partial_subtask and (index == 0 or plan[index-1].continuous_segment_id != sample.continuous_segment_id):
        from guipilot.data.session_training import history_context_entries
        entries = history_context_entries(sample.history_state)
        LOG.info("超长子任务 | 样本 %d | 完整组 %d 词元 | 更早纯图 %d 张", index,
                 sum(len(e.ids) for e in entries if not e.frame_only),
                 sum(e.frame_only for e in entries))
    return dict(intent_summary_generated=count, intent_summary_seconds=elapsed,
                intent_summary_resident=bool(resident), intent_summary_load_bytes=loaded_bytes,
                intent_summary_tokens=tokens,
                partial_subtask_history=sample.partial_subtask)
