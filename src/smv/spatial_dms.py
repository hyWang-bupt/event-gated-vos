"""Spatial cache experiments on the pinned, first-prompt, forward DMS path."""

from copy import copy
from dataclasses import asdict
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from PIL import Image

from .allocation import Allocator
from .data import load_mask
from .pipeline import (grouped_records, input_records, merge_predictions, output_directory,
                       tensor_bytes, write_json)
from .exchange_gate import ExchangeGate

UPSTREAM = "88475d9fc2b6267f8542710375dec92b40590353"
NATIVE = "native_dms"

SPATIAL = ('maskmem_features', 'maskmem_pos_enc')
METADATA = ('obj_ptr', 'eff_iou_score')
FRAME_INDEX_BYTES = 8  # Logical int64 index; Python/container overhead is excluded.
FULL_HISTORY_MODE = 'full_history'
RECENT_PROTECTED_SLOTS = 3
READ_AWARE_ALLOCATION = 'protected_read_aware'


def added_max_gap(frames, removed, *, squared=False):
    """Increase in the largest interval after deleting a reliable interior frame."""
    if removed not in frames:
        return 0
    index = frames.index(removed)
    if index == 0 or index == len(frames) - 1:
        return 0
    previous = max(right - left for left, right in zip(frames, frames[1:]))
    expanded = max(previous, frames[index + 1] - frames[index - 1])
    return expanded ** 2 - previous ** 2 if squared else expanded - previous


def online_gap_scale(pairs):
    time = [abs(t) for t, _ in pairs if t]
    appearance = [abs(b) for _, b in pairs if b]
    scale = median(appearance) / median(time) if min(len(time), len(appearance)) >= 2 else None
    return {'scale': scale, 'pairs': len(pairs), 'nonzero_time': len(time),
            'nonzero_appearance': len(appearance)}


def drop_spatial(record):
    for field in SPATIAL:
        del record[field]


def spatial_indices(history, resident, frame, threshold, limit):
    """Select the DMS window, or all resident frames when the read limit is absent."""
    if limit is None:
        picked = sorted(resident)
        if picked and picked[-1] >= frame:
            raise RuntimeError('Spatial candidate is not in the past')
        return picked

    picked = []
    for index in sorted(resident, reverse=True):
        if index >= frame:
            raise RuntimeError('Spatial candidate is not in the past')
        if index == frame - 1 or history[index]['eff_iou_score'] > threshold:
            picked.append(index)
            if len(picked) == limit:
                break
    return list(reversed(picked))



class SpatialTracker:
    def __init__(self, config, *, reference=False, audit=False, full_history=False):
        import torch
        from sam3.model.utils.sam2_utils import _load_img_as_tensor
        from sam3.model_builder import build_sam3_video_model

        if config.backend != 'sam3_dms' or (config.device, config.precision) != ('cuda', 'bfloat16'):
            raise ValueError('Spatial experiments require the SAM3-DMS CUDA bfloat16 config')
        if not Path(config.checkpoint).is_file():
            raise FileNotFoundError(config.checkpoint)
        model = build_sam3_video_model(checkpoint_path=config.checkpoint, load_from_HF=False,
                                       apply_temporal_disambiguation=True, use_decoupled_selection=True,
                                       device='cuda', compile=False).eval().requires_grad_(False)
        self.model = model
        self.tracker = tracker = model.tracker
        self.torch, self.load_image = torch, _load_img_as_tensor
        tracker.backbone = model.detector.backbone
        if (tracker.num_maskmem != 7 or not tracker.use_memory_selection or not tracker.use_decoupled_selection
                or tracker.trim_past_non_cond_mem_for_eval or tracker.memory_temporal_stride_for_eval != 1
                or tracker.always_start_from_first_ann_frame):
            raise ValueError('Unexpected pinned SAM3-DMS tracker settings')
        self.limit = tracker.num_maskmem - 1
        self.reference = reference
        self.audit = audit
        self.full_history = full_history
        self.trace = {}
        original_filter = tracker.frame_filter

        def trace_filter(outputs, reverse, frame, num_frames, stride):
            indices = original_filter(outputs, reverse, frame, num_frames, stride)
            history = outputs['non_cond_frame_outputs']
            count = min(min(num_frames, tracker.max_obj_ptrs_in_encoder) - 1, max(0, len(indices) - 1))
            self.trace['pointers'] = [i for i in indices[len(indices) - count:] if i in history]
            self.trace['spatial'] = [i for i in indices[-self.limit:] if i in history]
            return indices

        tracker.frame_filter = trace_filter
        if full_history:
            tracker._smv_resident_all_selector = self.select_spatial
        elif not reference:
            tracker._smv_spatial_selector = self.select_spatial

    @property
    def threshold(self):
        return self.tracker.mf_threshold

    def select_spatial(self, outputs, frame, reverse, _):
        if reverse:
            raise ValueError('The spatial cache supports forward propagation only')
        limit = None if self.full_history else self.limit
        indices = spatial_indices(outputs['non_cond_frame_outputs'], outputs['_smv_resident'],
                                  frame, self.threshold, limit)
        self.trace['spatial'] = indices
        self.trace['spatial_hook'] = True
        return indices

    def video(self, records, mode, budget=None, config=None, *, protected_slots=None, fixed_equal=False):
        return SpatialVideo(self, records, mode, budget, config, protected_slots=protected_slots,
                            fixed_equal=fixed_equal)

    def encode(self, path, size):
        image, height, width = self.load_image(str(path), self.tracker.image_size)
        if (height, width) != size:
            raise ValueError(f'{path}: prompt and frame geometry differ')
        image = image.float().cuda().sub_(0.5).div_(0.5).unsqueeze(0)
        return image, self.tracker.forward_image(image)


class SpatialVideo:
    exchange_gate = None
    allocation_policy = READ_AWARE_ALLOCATION
    temporal_gap = False
    online_gap = False

    def __init__(self, engine, records, mode, budget, config, *, protected_slots=None, fixed_equal=False):
        self.engine, self.mode, self.budget = engine, mode, budget
        self.frames = records[0].frames
        self.prompts = {r.object_id: load_mask(r.initial_mask, r.object_id) for r in records}
        self.size = next(iter(self.prompts.values())).shape
        self.states, self.banks = {}, {}
        self.protected = {key: set() for key in self.prompts}
        self.protected_slots = RECENT_PROTECTED_SLOTS if mode == FULL_HISTORY_MODE else 1
        if protected_slots is not None:
            self.protected_slots = protected_slots
        self.spatial_record_bytes = 0
        self.metadata_bytes = 0
        self.cached_mask_bytes = 0
        self.allocator = None
        if budget and budget['slots_per_target'] > self.protected_slots:
            flexible = budget['slots_per_target'] - self.protected_slots
            method = 'dynamic' if mode == FULL_HISTORY_MODE else mode
            if fixed_equal:
                method = 'equal'
            capacity = flexible if method == 'equal' else flexible * len(records) - (len(records) - 1)
            self.allocator = Allocator(method,
                                       list(self.prompts), flexible, capacity,
                                       config.warmup_frames, config.margin)

    def enable_temporal_gap(self):
        self.temporal_gap = self.online_gap = True
        self.start_visibility_clock()
        self.reliable_resident = {key: set() for key in self.prompts}

    def start_visibility_clock(self):
        self.visible_clock = dict.fromkeys(self.prompts, 0)
        self.previous_area = {}
        self.reliable = set()

    def observe_visibility(self, key, logits, confidence, *, frame=None):
        area = np.count_nonzero(logits > 0)
        previous = self.previous_area.get(key, 0)
        if area and confidence > self.engine.threshold:
            self.previous_area[key] = area
        else:
            self.previous_area.pop(key, None)
        if key in self.previous_area and previous and previous <= 2 * area <= 4 * previous:
            self.reliable.add(key)
            self.visible_clock[key] += 1
        else:
            self.reliable.discard(key)

    def prepare_frame(self, frame, encoded, *, observe_logits=None):
        tracker, torch = self.engine.tracker, self.engine.torch
        predictions, reads = {}, {}
        for key, prompt in self.prompts.items():
            if frame == 0:
                if not prompt.any():
                    raise ValueError(f'{self.frames[0]}: target {key} is missing from the prompt')
                state = tracker.init_state(video_height=self.size[0], video_width=self.size[1],
                                           num_frames=len(self.frames), cached_features={0: encoded})
                self.states[key] = state
                state['output_dict']['_smv_resident'] = set()
                tracker.add_new_mask(state, 0, key, torch.from_numpy(prompt))
                tracker.propagate_in_video_preflight(state)
                if self.allocator:
                    first = state['output_dict']['cond_frame_outputs'][0]
                    self.banks[key] = SimpleNamespace(initial=self.entry(0, first), bank=[])
            state = self.states[key]
            state['cached_features'] = {frame: encoded}
            self.engine.trace = {}
            stream = tracker.propagate_in_video(state, frame, 0, False, tqdm_disable=True)
            try:
                index, ids, _, masks, _ = next(stream)
            finally:
                stream.close()
            del state['cached_features'][frame]
            if index != frame or list(ids) != [key]:
                raise RuntimeError('Unexpected frame/object in SAM3-DMS propagation')
            predictions[key] = SimpleNamespace(logits=masks[0, 0].float().cpu().numpy())
            if frame == 0:
                continue
            trace = self.engine.trace
            if 'spatial' not in trace or (self.engine.audit and 'attention' not in trace):
                raise RuntimeError('SAM3-DMS memory reader did not produce a trace')
            if not self.engine.reference and not trace.pop('spatial_hook', False):
                raise RuntimeError('The installed SAM3-DMS package lacks the spatial selection hook')
            history = state['output_dict']['non_cond_frame_outputs']
            trace['bytes'] = sum(tensor_bytes([history[i][f] for f in SPATIAL]) for i in trace['spatial'])
            trace['bytes'] += sum(tensor_bytes(history[i]['obj_ptr']) for i in trace['pointers'])
            reads[key] = trace
        tracking_predictions = predictions
        for key, trace in reads.items():
            state = self.states[key]
            history = self.history(key)
            resident = state['output_dict']['_smv_resident']
            resident.add(frame)
            current = history[frame]
            if self.temporal_gap:
                self.observe_visibility(key, tracking_predictions[key].logits, current['eff_iou_score'],
                                        frame=frame)
                if key in self.reliable:
                    self.reliable_resident[key].add(frame)
            spatial_size = tensor_bytes([current[f] for f in SPATIAL])
            if self.spatial_record_bytes not in (0, spatial_size):
                raise ValueError('Spatial record size changed within a video')
            self.spatial_record_bytes = spatial_size
            self.metadata_bytes += FRAME_INDEX_BYTES + tensor_bytes([current[f] for f in METADATA])
            if self.mode == 'native':
                self.cached_mask_bytes += tensor_bytes(current['pred_masks'])
            else:
                history[frame] = {f: current[f] for f in (*METADATA, *SPATIAL)}
                for outputs in state['output_dict_per_obj'].values():
                    outputs['non_cond_frame_outputs'].pop(frame, None)
        if frame == 0:
            labels = np.zeros(self.size, dtype=np.uint8)
            for key, prompt in self.prompts.items():
                labels[prompt] = key
        else:
            if observe_logits is not None:
                observe_logits(predictions)
            labels = merge_predictions(predictions)
        return labels, reads

    def entry(self, frame, record):
        from torch.nn.functional import normalize
        descriptor = normalize(record['obj_ptr'].float().flatten(), dim=0).cpu().numpy()
        return SimpleNamespace(frame=frame, descriptor=descriptor)

    def history(self, key):
        return self.states[key]['output_dict']['non_cond_frame_outputs']

    def resident(self, key):
        return self.states[key]['output_dict']['_smv_resident']

    def pool_event(self, operation, key, frame, **details):
        if self.mode == FULL_HISTORY_MODE:
            self.pool_events.append({'operation': operation, 'target': key, 'record_frame': frame, **details})

    def release(self, key, frame, reason=None, **details):
        drop_spatial(self.history(key)[frame])
        self.resident(key).remove(frame)
        if self.temporal_gap:
            self.reliable_resident[key].discard(frame)
        if reason is not None:
            self.pool_event('release', key, frame, reason=reason, **details)

    def projected_spatial(self, frame, key, *, added=None, removed=None):
        resident = self.protected[key].union(item.frame for item in self.banks[key].bank)
        if added is not None:
            resident.add(added)
        if removed is not None:
            resident.remove(removed)
        limit = None if self.mode == FULL_HISTORY_MODE else self.engine.limit
        return spatial_indices(self.history(key), resident, frame + 1, self.engine.threshold, limit)

    def protected_descriptors(self):
        references = {}
        for key, frames in self.protected.items():
            history = self.history(key)
            descriptors = [self.entry(index, history[index]).descriptor for index in sorted(frames)
                           if history[index]['eff_iou_score'] > self.engine.threshold]
            references[key] = [descriptor for descriptor in descriptors if np.isfinite(descriptor).all()]
        return references

    def gap_timeline(self, key, candidate=None):
        available = self.protected[key].union(record.frame for record in self.banks[key].bank)
        if candidate is not None:
            available.add(candidate)
        return [0, *sorted(available & self.reliable_resident[key])]

    def can_transfer(self, frame, donor, evicted):
        if self.history(donor)[frame]['eff_iou_score'] > self.engine.threshold:
            return True
        donor_reads = self.projected_spatial(frame, donor)
        return len(donor_reads) < 2 or evicted != donor_reads[-2]

    def squared_gap_cost(self, timeline, removed, frame):
        return added_max_gap(timeline, removed, squared=True)

    def estimate_gap_scale(self, frame, pending, protected, target_only):
        allocator = self.allocator
        resident = {key: self.gap_timeline(key) for key in self.banks}
        pairs = []
        for key, entry in pending.items():
            _, _, options = allocator.options(self.banks, key, frame, target_only=key == target_only)
            owner_timeline = self.gap_timeline(key, entry.frame)
            discard = self.squared_gap_cost(owner_timeline, entry.frame, frame)
            gain = allocator.gain(self.banks[key], entry, protected.get(key, ()))
            for donor, index, evicted in options:
                if donor != key and not self.can_transfer(frame, donor, evicted):
                    continue
                timeline = owner_timeline if donor == key else resident[donor]
                time = discard - self.squared_gap_cost(timeline, evicted, frame)
                appearance = allocator.loss(self.banks[donor], index, protected.get(donor, ()))
                pairs.append((time, appearance + allocator.margin - gain))
        return online_gap_scale(pairs)

    def select_action(self, frame, key, entry, protected, target_only, *, zero_margin=False):
        allocator = self.allocator
        costs = {}
        scale = self.gap_calibration['scale'] if self.online_gap else None
        if self.temporal_gap and (not self.online_gap or scale is not None):
            timelines = {target: self.gap_timeline(target, entry.frame if target == key else None)
                         for target in self.banks}

            def eviction_cost(target, removed):
                return scale * self.squared_gap_cost(timelines[target], removed, frame)
            costs = {'eviction_cost': eviction_cost, 'discard_cost': eviction_cost(key, entry.frame)}
        if (target_only or
                allocator.method != 'dynamic' or frame <= allocator.warmup):
            return allocator.decide(self.banks, key, entry, frame, target_only=target_only,
                                    protected=protected, **costs), None

        local = allocator.decide(self.banks, key, entry, frame, target_only=True, protected=protected, **costs)
        writes_locally, local_donor, local_offset, _, _ = local
        local_eviction = self.banks[key].bank[local_offset].frame if local_donor == key else None
        local_reads = self.projected_spatial(frame, key, added=entry.frame if writes_locally else None,
                                             removed=local_eviction)
        received_reads = self.projected_spatial(frame, key, added=entry.frame)
        if entry.frame not in received_reads or received_reads == local_reads:
            return local, None

        if zero_margin:
            allocator = copy(allocator)
            allocator.margin = 0.
        return allocator.decide(self.banks, key, entry, frame, protected=protected,
                                can_transfer=lambda donor, evicted: self.can_transfer(frame, donor, evicted),
                                **costs), local_reads

    def rotate_protection(self, frame):
        """Reserve the newest frame and the latest eligible older protected frames."""
        pending = {}
        for key, old in self.protected.items():
            history = self.history(key)
            keep = set(spatial_indices(history, old | {frame}, frame + 1, self.engine.threshold,
                                       self.protected_slots))
            self.protected[key] = keep
            for index in sorted(old - keep):
                if self.allocator and history[index]['eff_iou_score'] > self.engine.threshold:
                    entry = self.entry(index, history[index])
                    if np.isfinite(entry.descriptor).all():
                        pending[key] = entry
                        continue
                self.release(key, index, 'recent_protection_expired')
        return pending

    def finish_frame(self, frame):
        self.pool_events = []
        if frame == 0 or self.mode == 'native':
            return []
        if self.mode == FULL_HISTORY_MODE:
            for key in self.protected:
                self.pool_event('write_recent', key, frame)
                if self.exchange_gate is not None:
                    self.exchange_gate.observe(key, frame, key in self.reliable,
                                               self.history(key)[frame]['eff_iou_score'])
        actions, pending = [], self.rotate_protection(frame)
        allocator = self.allocator
        protected = self.protected_descriptors() if pending and self.allocation_policy == READ_AWARE_ALLOCATION else {}
        if self.online_gap:
            self.gap_calibration = self.estimate_gap_scale(
                frame, pending, protected, None)
        while pending:
            key = min(pending, key=lambda owner: (-allocator.gain(self.banks[owner], pending[owner],
                                                                protected.get(owner, ())), owner))
            entry = pending.pop(key)
            decision, local_reads = self.select_action(frame, key, entry, protected, False)
            gate = None
            if self.exchange_gate is not None:
                decision, local_reads, gate = self.exchange_gate.choose(
                    self, frame, key, entry, protected, decision, local_reads)
            write, donor, offset, gain, loss = decision
            exchange = write and donor not in (None, key)
            before = {target: self.projected_spatial(frame, target) for target in (key, donor)} if exchange else None
            evicted = None
            if write:
                if donor is not None:
                    evicted = self.banks[donor].bank.pop(offset).frame
                    reason = 'cross_target_exchange' if exchange else 'same_target_replacement'
                    self.release(donor, evicted, reason, receiver=key, admitted_frame=entry.frame)
                self.banks[key].bank.append(entry)
                self.pool_event('admit_to_bank', key, entry.frame, donor=donor, evicted_frame=evicted)
            else:
                self.release(key, entry.frame, 'allocation_rejected')
            action = {'target': key, 'write': write, 'donor': donor, 'evicted_frame': evicted,
                      'admitted_frame': entry.frame, 'gain': gain, 'loss': loss}
            if exchange:
                action['projected_next_spatial'] = {
                    str(target): {'before': before[target], 'after': self.projected_spatial(frame, target)}
                    for target in before}
                if local_reads is not None:
                    action['projected_next_spatial'][str(key)]['target_only'] = local_reads
            if gate:
                action['exchange_gate'] = gate
            actions.append(action)
        if allocator:
            for key, bank in self.banks.items():
                if self.resident(key) != self.protected[key].union(entry.frame for entry in bank.bank):
                    raise RuntimeError('Spatial cache and allocation bank disagree')
        return actions

    def resources(self):
        occupancy = {key: len(self.resident(key)) for key in self.states}
        spatial = sum(occupancy.values()) * self.spatial_record_bytes
        automatic = spatial + self.metadata_bytes
        seen = set()
        unique = sum(tensor_bytes([record[f] for f in (*SPATIAL, *METADATA) if f in record], seen)
                     + FRAME_INDEX_BYTES for key in self.states for record in self.history(key).values())
        if self.budget:
            if sum(occupancy.values()) > self.budget['spatial_slots']:
                raise RuntimeError('Spatial cache exceeded the predeclared slot budget')
            if 'cap_bytes' in self.budget and (self.metadata_bytes > self.budget['metadata_cap_bytes']
                                                or automatic > self.budget['cap_bytes']):
                raise RuntimeError('Spatial cache exceeded the predeclared byte budget')
        descriptor_bytes = sum(entry.descriptor.nbytes for bank in self.banks.values() for entry in bank.bank)
        prompt_bytes = sum(tensor_bytes([record[f] for f in (*SPATIAL, 'obj_ptr') if f in record])
                           for state in self.states.values()
                           for record in state['output_dict']['cond_frame_outputs'].values())
        return {'occupancy': occupancy, 'spatial_logical_bytes': spatial,
                'metadata_logical_bytes': self.metadata_bytes, 'automatic_logical_bytes': automatic,
                'automatic_unique_bytes': unique, 'policy_descriptor_bytes': descriptor_bytes,
                'native_cached_mask_logical_bytes': self.cached_mask_bytes,
                'prompt_logical_bytes': prompt_bytes}



def evaluate_spatial(manifest, config, mode, role, output, *, budget=None,
                     online_gap=False, fixed_equal=False, exchange_gate=None):
    full_history = controlled = mode == FULL_HISTORY_MODE
    if not controlled and mode != "native":
        raise ValueError("Expected full-history allocation or native tracking")
    if controlled and (budget != "6K" or not online_gap):
        raise ValueError("The shared allocator uses six records per target and online calibration")
    videos = list(grouped_records(manifest, role))
    reference_path = None
    audit = False
    output = output_directory(output)
    engine = SpatialTracker(config, reference=mode == 'native', audit=audit, full_history=full_history)
    torch = engine.torch
    torch.cuda.reset_peak_memory_stats()
    write_json(output / 'input_records.json', input_records(videos))
    method = NATIVE if mode == 'native' else mode
    write_json(output / 'run.json', {
        'config': asdict(config), 'method': method,
        'slots_per_target': int(budget[0]) if budget and budget.endswith('K') else None,
        'role': role, 'upstream': UPSTREAM, 'manifest': str(Path(manifest).resolve()),
        'spatial_mode': mode, 'budget_profile': budget, 'reference': str(reference_path) if reference_path else None,
        'timing_includes_read_audit': audit,
        **({'spatial_read_policy': 'all_resident_frames', 'spatial_temporal_encoding': 'dms_rank_clamped',
            } if full_history else {}),
        **({'allocation_policy': READ_AWARE_ALLOCATION} if controlled else {}),
        **({'quota_policy': 'fixed_equal'} if fixed_equal else {}),
        **({'exchange_gate': exchange_gate} if exchange_gate else {}),
        **({'gap_policy': 'squared_per_frame_median', 'minimum_nonzero_pairs_per_term': 2}
           if online_gap else {}),
        **({"protected_slots_per_target": 3} if controlled else {}),
    })
    results, frames = [], 0
    with torch.inference_mode(), (output / 'frames.jsonl').open('w', encoding='utf-8') as journal:
        for (dataset, video), records in videos:
            print(f'{mode} {budget or ""} {dataset}/{video}', flush=True)
            limits = (dict(name="6K", slots_per_target=6, spatial_slots=6*len(records))
                      if controlled else None)
            session = engine.video(records, mode, limits, config, fixed_equal=fixed_equal)
            if exchange_gate:
                session.exchange_gate = ExchangeGate(exchange_gate, session.prompts)
            if online_gap:
                session.enable_temporal_gap()
            directory = output / 'masks' / dataset / video
            directory.mkdir(parents=True)
            spatial_peak = metadata_peak = archive_peak = 0
            for frame, path in enumerate(session.frames):
                torch.cuda.synchronize()
                start = perf_counter()
                labels, reads = session.prepare_frame(frame, engine.encode(path, session.size))
                actions = session.finish_frame(frame)
                resource = session.resources()
                torch.cuda.synchronize()
                seconds = perf_counter() - start
                reads = {str(target): trace for target, trace in reads.items()}
                spatial_peak = max(spatial_peak, resource['spatial_logical_bytes'])
                metadata_peak = max(metadata_peak, resource['metadata_logical_bytes'])
                archive_peak = max(archive_peak, resource['automatic_logical_bytes'])
                name = path.stem + '.png'
                Image.fromarray(labels).save(directory / name)
                row = {'dataset': dataset, 'video_id': video, 'frame': frame, 'file': name,
                       'budget': limits['spatial_slots'] if limits else None,
                       'budget_details': limits, 'reads': reads, 'seconds': seconds, 'actions': actions,
                       'read_automatic_logical_bytes': sum(r['bytes'] for r in reads.values()),
                       'read_prompt_logical_bytes': resource['prompt_logical_bytes'] if frame else 0,
                       'read_automatic_spatial_records': sum(len(r['spatial']) for r in reads.values()),
                       'read_automatic_pointers': sum(len(r['pointers']) for r in reads.values()), **resource}
                if mode == FULL_HISTORY_MODE:
                    row['protected_spatial'] = {key: sorted(frames) for key, frames in session.protected.items()}
                if full_history:
                    row['pool_events'] = session.pool_events
                if online_gap:
                    row['gap_calibration'] = session.gap_calibration if frame else None
                    if exchange_gate:
                        row['risk_state'] = session.exchange_gate.state
                journal.write(json.dumps(row, allow_nan=False) + '\n')
                frames += 1
            video_result = {'dataset': dataset, 'video_id': video, 'targets': len(records),
                            'spatial_record_bytes': session.spatial_record_bytes,
                            'spatial_peak_bytes': spatial_peak, 'metadata_peak_bytes': metadata_peak,
                            'automatic_peak_bytes': archive_peak, 'budget_details': limits}
            results.append(video_result)
            del session
    write_json(output / 'budgets.json', results)
    write_json(output / 'COMPLETED.json', {'frames': frames, 'videos': len(videos),
               "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated()})
