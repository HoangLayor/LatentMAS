#!/usr/bin/env python3
"""Export completed pilot data into an equal-size, independently audited view."""
import argparse
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import shutil

from summarize import atomic, page, read_rows, render_table, summarize


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finalize(source, output_root, samples=128):
    source = source.resolve()
    original_config = json.loads((source/'config.json').read_text())
    if not (source/'validation/DONE').exists() or not (source/'replay/DONE').exists():
        raise ValueError('Validation and replay must already be complete.')
    rows_by_mode = {}
    for mode in original_config['quality_modes']:
        directory = source/'quality'/mode
        if not (directory/'PILOT_DONE').exists():
            raise ValueError('Missing pilot completion marker: '+mode)
        rows = read_rows(directory/'predictions.jsonl')
        if len(rows) < samples or [r['sample_index'] for r in rows[:samples]] != list(range(samples)):
            raise ValueError('Pilot does not contain the requested continuous prefix: '+mode)
        rows_by_mode[mode] = rows[:samples]
    reference = rows_by_mode['original']
    for rows in rows_by_mode.values():
        if [(r['question_sha256'],r['gold']) for r in rows] != [(r['question_sha256'],r['gold']) for r in reference]:
            raise ValueError('Sample alignment failed.')
    expected = json.loads((source/'submission/expected_samples.json').read_text())
    if [r['question_sha256'] for r in reference] != [r['question_sha256'] for r in expected[:samples]]:
        raise ValueError('Pilot differs from the original benchmark manifest.')
    replay_rows = read_rows(source/'replay/measurements.jsonl')
    if len(replay_rows) != original_config['replay_samples']*original_config['replay_repeats']*3:
        raise ValueError('Incomplete normalized replay.')
    tag = f'kv-ablation-arc{samples}-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    root = output_root.resolve()/tag
    frozen = root/'submission/code'
    frozen.mkdir(parents=True,exist_ok=False)
    live = Path(__file__).resolve().parent
    for name in ('engine.py','experiment.py','summarize.py','submit.py','run_gpu.sh','run_report.sh','finalize_subset.py'):
        shutil.copy2(live/name,frozen/name)
    shutil.copy2(source/'config.json',root/'submission/source_config.json')
    shutil.copy2(source/'submission/expected_samples.json',root/'submission/expected_samples.json')
    for name in ('validation','replay'):
        shutil.copytree(source/name,root/name)
    provenance = []
    for mode, rows in rows_by_mode.items():
        out = root/'quality'/mode
        out.mkdir(parents=True)
        original_file = source/'quality'/mode/'predictions.jsonl'
        selected = original_file.read_bytes().splitlines(keepends=True)[:samples]
        (out/'predictions.jsonl').write_bytes(b''.join(selected))
        shutil.copy2(source/'quality'/mode/'model.json',out/'model.json')
        atomic(out/'DONE',{'at_utc':datetime.now(timezone.utc).isoformat(),'samples':samples,
                           'kind':'completed_pilot_subset','source_run_dir':str(source)})
        atomic(out/'progress.json',{'samples':samples,'expected_samples':samples,'correct':sum(r['correct'] for r in rows)})
        provenance.append({'mode':mode,'source_file':str(original_file),'source_sha256':digest(original_file),
                           'source_rows':len(read_rows(original_file)),'selected_rows':samples,
                           'selected_sha256':digest(out/'predictions.jsonl')})
    for name in ('tapes','reference_rng','logs'):
        out = root/name
        out.mkdir()
        for path in (source/name).iterdir():
            if name == 'logs':
                include = path.name.startswith('pilot_') or path.name in ('validation.log','replay.log')
            else:
                include = int(path.name.split('.')[0]) < (original_config['replay_samples'] if name == 'tapes' else samples)
            if include and path.is_file():
                shutil.copy2(path,out/path.name)
    for name in ('environment.txt','gpu.txt'):
        if (source/name).exists(): shutil.copy2(source/name,root/name)
    config = dict(original_config)
    config.update(schema_version=2,run_dir=str(root),code_dir=str(frozen),dataset_samples=original_config.get('dataset_samples',original_config['expected_samples']),
                  expected_samples=samples,pilot_samples=samples,scope='completed_small_subset',
                  automatic_scope_expansion=False,source_run_dir=str(source),source_job_id='4893787',
                  source_job_state='CANCELLED_USER_SCOPE_CHANGE',
                  measurement_code_sha256=original_config['code_sha256'],
                  code_sha256={p.name:digest(p) for p in frozen.iterdir()},
                  selection=f'First {samples} original loader-order questions from already completed pilot; no regeneration or answer-based selection.')
    atomic(root/'config.json',config)
    atomic(root/'submission/data_provenance.json',{'created_at_utc':datetime.now(timezone.utc).isoformat(),
           'source_run_dir':str(source),'quality':provenance,
           'replay_sha256':digest(root/'replay/measurements.jsonl'),
           'replay_records':len(replay_rows),'note':'Raw source files and all extra full-scope rows remain preserved in the source run.'})
    atomic(root/'DONE',{'at_utc':datetime.now(timezone.utc).isoformat(),'kind':'completed_pilot_subset',
                       'samples_per_quality_mode':samples,'source_run_dir':str(source)})
    details = render_table(['Setting','Can thiệp','Số câu'],[
        ('A','Original',samples),('B','Tái dựng KV tại handoff từ toàn bộ embeddings',samples),
        ('C','Tính lại toàn bộ prefix, không tái sử dụng KV; replay cùng workload, không chấm accuracy',
         str(config['replay_samples'])+' × '+str(config['replay_repeats'])+' lần lặp'),
        ('D','Reset trước mỗi agent; giữ 40 latent steps ở mỗi agent trung gian',samples)])
    body = '<p>Phạm vi hiện tại: '+str(samples)+' câu đầu ARC-Challenge test. Dùng cùng câu hỏi, model Qwen3-4B BF16, seed/RNG reference, 40 latent steps và realignment, max 2048 tokens/agent, batch 1.</p>'+details
    body += '<p>Pilot và replay đã hoàn thành trong cùng allocation V100 32GB. Job mở rộng đã được dừng theo yêu cầu; báo cáo này chỉ dùng dữ liệu pilot đã hoàn thành. Dữ liệu ngoài pilot giữ trong thư mục nguồn và không tham gia thống kê.</p><p>Mặc định bộ chạy mới là 128 câu, không tự chuyển sang 1172 câu. Chạy toàn bộ benchmark chỉ khi đặt target lớn hơn một cách tường minh.</p><p>Đã kiểm chứng native A trùng upstream, B/C tương đương ở FP32; sai khác BF16 được báo cáo riêng. Thống kê gồm Wilson 95% CI, bootstrap ghép cặp, McNemar, latency/VRAM, forward positions, lỗi parser và token cap.</p><pre>'+html.escape(json.dumps(config,ensure_ascii=False,indent=2))+'</pre>'
    (root/'PLAN_VI.html').write_text(page('Kế hoạch ablation nhỏ: 128 câu ARC-Challenge',body))
    result = summarize(root)
    if not result['all_complete']:
        raise RuntimeError('Final subset failed completeness checks.')
    change_path = source/'submission/scope_change.json'
    change = json.loads(change_path.read_text()) if change_path.exists() else {}
    change.update(finalized_subset_dir=str(root),subset_complete=True,quality_samples=samples)
    atomic(change_path,change)
    print(json.dumps({'run_dir':str(root),'all_complete':True,'quality':result['quality'],
                      'paired_quality':result['paired_quality'],'paired_replay':result['paired_replay']},ensure_ascii=False,indent=2))
    return root


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output-root',type=Path,default=Path('/home/hoangu/latentmas-ablation-runs'))
    parser.add_argument('--samples',type=int,default=128)
    args=parser.parse_args()
    finalize(args.source,args.output_root,args.samples)
