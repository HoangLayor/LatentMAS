"""Isolated KV interventions. The checked-out upstream repository is read-only."""
import functools
import gc
import time
from collections import defaultdict
from contextlib import contextmanager

import torch


def cache_length(cache):
    if cache is None:
        return 0
    if hasattr(cache, 'get_seq_length'):
        return int(cache.get_seq_length())
    return int(cache[0][0].shape[-2]) if len(cache) else 0


def cache_bytes(cache):
    if cache is None:
        return 0
    if hasattr(cache, 'layers'):
        tensors = [t for layer in cache.layers for t in (layer.keys, layer.values)]
    else:
        tensors = [t for pair in cache for t in pair[:2]]
    return sum(t.numel() * t.element_size() for t in tensors if isinstance(t, torch.Tensor))


def synchronize():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def peak_memory():
    if not torch.cuda.is_available():
        return {'peak_cuda_allocated_bytes': 0, 'peak_cuda_reserved_bytes': 0}
    return {'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(),
            'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved()}


class Engine:
    """A/B/D use original latent and generate functions, with explicit handoffs.

    B rebuilds from the exact input-embedding history. D clears both KV and
    history before every agent. No information is reconstructed from decoded text.
    """

    def __init__(self, wrapper, args, agents, prompt_builder, parse_answer, normalize):
        self.w, self.args, self.agents = wrapper, args, agents
        self.prompt_builder, self.parse_answer, self.normalize = prompt_builder, parse_answer, normalize
        self.model = wrapper.model
        self.original_forward = self.model.forward
        self.original_generate = self.model.generate
        self.history, self.tape = [], []
        self.capture = False
        self.role, self.stage = '', ''
        self.phase_sec = defaultdict(float)
        self.forward_stats = defaultdict(lambda: {'calls': 0, 'input_positions': 0})
        self.max_kv_bytes, self.max_kv_length = 0, 0
        self.generated_ids = []

        @functools.wraps(self.original_forward)
        def forward(*pos, **kw):
            ids, embeds = kw.get('input_ids'), kw.get('inputs_embeds')
            width = ids.shape[-1] if ids is not None else embeds.shape[-2]
            if self.capture:
                if ids is not None:
                    saved = self.model.get_input_embeddings()(ids).detach().clone()
                    event = {'role': self.role, 'kind': 'tokens', 'ids': ids.detach().clone()}
                else:
                    saved = embeds.detach().clone()
                    event = {'role': self.role, 'kind': 'latent', 'embeds': saved}
                self.history.append(saved)
                self.tape.append(event)
            stage = self.stage
            if stage == 'latent_agent':
                stage = 'agent_prefill' if ids is not None else 'latent_steps'
            stats = self.forward_stats[stage]
            stats['calls'] += 1
            stats['input_positions'] += int(width)
            out = self.original_forward(*pos, **kw)
            cache = getattr(out, 'past_key_values', None)
            self.max_kv_bytes = max(self.max_kv_bytes, cache_bytes(cache))
            self.max_kv_length = max(self.max_kv_length, cache_length(cache))
            return out

        @functools.wraps(self.original_generate)
        def generate(*pos, **kw):
            out = self.original_generate(*pos, **kw)
            self.generated_ids = out.sequences[0, kw['input_ids'].shape[-1]:].detach().cpu().tolist()
            return out

        self.model.forward, self.model.generate = forward, generate

    def close(self):
        self.model.forward, self.model.generate = self.original_forward, self.original_generate
        self.history, self.tape = [], []

    @contextmanager
    def timed(self, name):
        previous = self.stage
        self.stage = name
        synchronize()
        start = time.perf_counter()
        try:
            yield
        finally:
            synchronize()
            self.phase_sec[name] += time.perf_counter() - start
            self.stage = previous

    @torch.no_grad()
    def run_sample(self, item, mode, save_tape=False):
        if mode not in ('original', 'rebuild_handoff', 'no_communication'):
            raise ValueError(mode)
        self.history, self.tape, self.generated_ids = [], [], []
        self.phase_sec.clear()
        self.forward_stats.clear()
        self.max_kv_bytes, self.max_kv_length = 0, 0
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        synchronize()
        start = time.perf_counter()
        past, traces, handoffs = None, [], []
        final_text = ''
        for agent_index, agent in enumerate(self.agents):
            self.role = agent.role
            if agent_index:
                before = cache_length(past)
                if mode == 'no_communication':
                    past = None
                    self.history, self.tape = [], []
                elif mode == 'rebuild_handoff':
                    # Release the sole live KV owner before allocating the replacement.
                    past = None
                    self.capture = False
                    prefix = torch.cat(self.history, dim=1)
                    with self.timed('handoff_rebuild'):
                        rebuilt = self.model(inputs_embeds=prefix,
                                             attention_mask=torch.ones(prefix.shape[:2], dtype=torch.long, device=prefix.device),
                                             past_key_values=None, use_cache=True,
                                             output_hidden_states=False, return_dict=True,
                                             logits_to_keep=1)
                        past = rebuilt.past_key_values
                    del rebuilt, prefix
                handoffs.append({'to_role': agent.role, 'before_length': before,
                                 'received_length': cache_length(past)})
            messages = self.prompt_builder(role=agent.role, question=item['question'],
                                           context='', method='latent_mas', args=self.args)
            prompts, _, _, _ = self.w.prepare_chat_batch([messages], add_generation_prompt=True)
            prompt = prompts[0] + ('<think>' if self.args.think else '')
            encoded = self.w.tokenizer([prompt], return_tensors='pt', padding=True, add_special_tokens=False)
            ids, mask = encoded['input_ids'].to(self.w.device), encoded['attention_mask'].to(self.w.device)
            if ids.shape[0] != 1 or not bool(mask.all()):
                raise ValueError('Ablation is validated for batch size 1 with no padding only.')
            input_ids = ids[0].cpu().tolist()
            trace = {'name': agent.name, 'role': agent.role, 'input': prompt,
                     'input_ids': input_ids, 'input_tokens': self.w.tokenizer.convert_ids_to_tokens(input_ids)}
            if agent.role != 'judger':
                self.capture = True
                with self.timed('latent_agent'):
                    past = self.w.generate_latent_batch(ids, attention_mask=mask,
                                                       latent_steps=self.args.latent_steps,
                                                       past_key_values=past)
                self.capture = False
                trace.update(latent_steps=self.args.latent_steps, output='')
            else:
                self.capture = False
                if save_tape:
                    self.tape.append({'role': 'judger', 'kind': 'tokens', 'ids': ids.detach().clone()})
                with self.timed('judger_generation'):
                    texts, returned_cache = self.w.generate_text_batch(
                        ids, mask, max_new_tokens=self.args.max_new_tokens,
                        temperature=self.args.temperature, top_p=self.args.top_p,
                        past_key_values=past if self.args.latent_steps > 0 else None)
                    final_text = texts[0].strip()
                del returned_cache
                trace['output'] = final_text
            traces.append(trace)
        synchronize()
        elapsed = time.perf_counter() - start
        prediction = self.normalize(self.parse_answer(final_text))
        eos = self.model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
        ids_out = self.generated_ids
        end = next((i + 1 for i, token in enumerate(ids_out) if token in eos), len(ids_out))
        ids_out = ids_out[:end]
        row = {'question': item['question'], 'gold': item['gold'], 'solution': item.get('solution', ''),
               'prediction': prediction, 'raw_prediction': final_text, 'agents': traces,
               'correct': bool(prediction and item['gold'] and prediction == item['gold']),
               'mode': mode, 'inference_wall_sec': elapsed, 'phase_sec': dict(self.phase_sec),
               'forward_stats': dict(self.forward_stats), 'output_tokens_including_eos': len(ids_out),
               'hit_token_cap': len(ids_out) >= self.args.max_new_tokens,
               'peak_kv_bytes': self.max_kv_bytes, 'peak_kv_length': self.max_kv_length,
               'handoffs': handoffs, **peak_memory()}
        tape = None
        if save_tape:
            tape = {'events': [{k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in e.items()}
                               for e in self.tape], 'output_token_ids': ids_out}
        past = None
        self.history, self.tape = [], []
        return row, tape


@torch.no_grad()
def replay(wrapper, tape, mode, max_decode_steps=128, capture_logits=False):
    """A/B/C replay exactly the same embeddings and teacher-forced output tokens.

    All modes use last-position logits only and do not request hidden-state
    collections. This normalized benchmark is distinct from free generation.
    Transfer, embedding materialization and host-to-device copies occur before
    timing; concatenations, rebuilds and every forward occur inside timing.
    """
    if mode not in ('original', 'rebuild_handoff', 'full_recompute'):
        raise ValueError(mode)
    model = wrapper.model
    events = []
    for event in tape['events']:
        if event['kind'] == 'tokens':
            ids = event['ids'].to(wrapper.device)
            embedded = model.get_input_embeddings()(ids).detach()
        else:
            embedded = event['embeds'].to(device=wrapper.device, dtype=model.dtype)
        events.append((event['role'], event['kind'], embedded))
    tokens = tape['output_token_ids'][:max_decode_steps]
    if not tokens:
        raise ValueError('Reference tape contains no output tokens.')
    # The judger prefill predicts token 0. Decode forwards teacher-force tokens
    # 0..N-2 to predict the remaining N-1 positions, without stopping at EOS early.
    for token in tokens[:-1]:
        ids = torch.tensor([[token]], dtype=torch.long, device=wrapper.device)
        events.append(('judger', 'decode', model.get_input_embeddings()(ids).detach()))
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    synchronize()
    started = time.perf_counter()
    past, history, previous_role = None, [], None
    phases = defaultdict(float)
    counts = defaultdict(lambda: {'calls': 0, 'input_positions': 0})
    max_bytes, max_length = 0, 0
    snapshots = {}
    check_indices = {i for i, (role, kind, _) in enumerate(events)
                     if kind == 'tokens' or i == len(events)-1 or (i+1 < len(events) and events[i+1][0] != role)}

    def call(embedded, old_cache, use_cache, stage):
        nonlocal max_bytes, max_length
        synchronize()
        start = time.perf_counter()
        out = model(inputs_embeds=embedded,
                    attention_mask=torch.ones((1, cache_length(old_cache)+embedded.shape[1]), dtype=torch.long, device=wrapper.device),
                    past_key_values=old_cache, use_cache=use_cache,
                    output_hidden_states=False, return_dict=True, logits_to_keep=1)
        synchronize()
        phases[stage] += time.perf_counter() - start
        counts[stage]['calls'] += 1
        counts[stage]['input_positions'] += int(embedded.shape[1])
        cache = getattr(out, 'past_key_values', None)
        if not use_cache and cache is not None:
            raise RuntimeError('Full recomputation unexpectedly returned a KV cache.')
        max_bytes, max_length = max(max_bytes, cache_bytes(cache)), max(max_length, cache_length(cache))
        return out

    for index, (role, kind, embedded) in enumerate(events):
        if mode == 'rebuild_handoff' and previous_role is not None and previous_role != role:
            past = None
            prefix = torch.cat(history, dim=1)
            rebuilt = call(prefix, None, True, 'handoff_rebuild')
            past = rebuilt.past_key_values
            del rebuilt, prefix
        history.append(embedded)
        stage = 'judger_prefill' if role == 'judger' and kind == 'tokens' else ('judger_decode' if kind == 'decode' else ('agent_prefill' if kind == 'tokens' else 'latent_steps'))
        if mode == 'full_recompute':
            prefix = torch.cat(history, dim=1)
            out = call(prefix, None, False, stage)
            del prefix
        else:
            out = call(embedded, past, True, stage)
            past = out.past_key_values
        if capture_logits and index in check_indices:
            snapshots[str(index)] = out.logits[0, -1].detach().float().clone()
        del out
        previous_role = role
    synchronize()
    result = {'mode': mode, 'inference_wall_sec': time.perf_counter()-started,
              'phase_sec': dict(phases), 'forward_stats': dict(counts),
              'decode_tokens': len(tokens), 'latent_steps': sum(kind == 'latent' for _, kind, _ in events),
              'history_positions': sum(e.shape[1] for _, _, e in events),
              'peak_kv_bytes': max_bytes, 'peak_kv_length': max_length,
              'includes_generation_sampling': False, **peak_memory()}
    past = None
    snapshots = {k: v.cpu() for k, v in snapshots.items()}
    return result, snapshots
