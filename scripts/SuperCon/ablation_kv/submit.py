#!/usr/bin/env python3
"""Freeze a reviewable experiment and submit GPU + dependent CPU reports."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess

from summarize import atomic, page, render_table, full_benchmark, summarize
from checkpoint import import_checkpoint


def create(args):
    reference = args.reference.resolve()
    old = json.loads((reference/'results'/'latent_mas'/'config.json').read_text())
    model = json.loads((reference/'results'/'latent_mas'/'model.json').read_text())
    manifest = json.loads((reference/'submission'/'expected_samples.json').read_text())
    if len(manifest) != 1172:
        raise ValueError('Expected the verified full ARC-Challenge manifest.')
    if not 1 <= args.quality_samples <= len(manifest):
        raise ValueError('Require 1 <= quality samples <= 1172.')
    pilot_samples = min(args.pilot_samples, args.quality_samples)
    if not 1 <= args.replay_samples <= pilot_samples:
        raise ValueError('Require 1 <= replay samples <= min(pilot samples, quality samples).')
    if args.replay_repeats < 1 or args.max_decode_steps < 1:
        raise ValueError('Replay repeats and decode steps must be positive.')
    source = Path(old['source_dir'])
    if subprocess.check_output(['git', '-C', str(source), 'diff', 'HEAD', '--name-only'], text=True).strip():
        raise ValueError('The verified upstream source is dirty.')
    tag = f'kv-ablation-arc{args.quality_samples}-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    root = args.output_root.resolve()/tag
    submission = root/'submission'
    frozen = submission/'code'
    frozen.mkdir(parents=True, exist_ok=False)
    code = Path(__file__).resolve().parent
    for name in ('engine.py', 'experiment.py', 'summarize.py', 'submit.py', 'checkpoint.py', 'run_gpu.sh', 'run_report.sh'):
        shutil.copy2(code/name, frozen/name)
    (submission/'expected_samples.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    upstream_args = dict(old['arguments'])
    assert upstream_args['task'] == 'arc_challenge' and upstream_args['prompt'] == 'sequential'
    assert upstream_args['generate_bs'] == 1 and upstream_args['latent_steps'] == 40
    config = {'schema_version': 2, 'created_at_utc': datetime.now(timezone.utc).isoformat(),
              'run_dir': str(root), 'code_dir': str(frozen), 'reference_full_benchmark': str(reference),
              'source_dir': old['source_dir'], 'source_commit': old['source_commit'],
              'source_file_sha256': old['source_file_sha256'], 'upstream_arguments': upstream_args,
              'model_revision': model['revision'], 'dataset_samples': len(manifest),
              'expected_samples': args.quality_samples,
              'scope': 'small_subset' if args.quality_samples < len(manifest) else 'explicit_full_benchmark',
              'automatic_scope_expansion': False,
              'pilot_samples': pilot_samples, 'replay_samples': args.replay_samples,
              'replay_repeats': args.replay_repeats, 'replay_max_decode_steps': args.max_decode_steps,
              'validation_relative_l2_tolerance': .02, 'validation_top1_agreement_min': .85,
              'validation_fp32_relative_l2_tolerance': .0001,
              'validation_protocol_revision': 'v2: keep BF16 discrepancy as diagnostic; independently gate structural equivalence with FP32 arithmetic on the same quantized weights and frozen embeddings. Added after C exceeded the initial 2% BF16 threshold.',
              'supersedes': str(args.supersedes.resolve()) if args.supersedes else None,
              'sampling_protocol': 'A uses original seed42 global Torch RNG stream; B/D restore A state before each question.',
              'quality_modes': ['original', 'rebuild_handoff', 'no_communication'],
              'replay_modes': ['original', 'rebuild_handoff', 'full_recompute'],
              'resources': {'gpu': 'v100:1 (32GB)', 'cpus': 4, 'memory': '24G', 'time_limit': args.time_limit,
                            'partition': 'gpu', 'qos': 'batch-short', 'account': 'hpc'},
              'code_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in frozen.iterdir()}}
    if args.resume_from:
        config['resume_from'] = str(args.resume_from.resolve())
        config['reused_quality_samples'] = import_checkpoint(root, args.resume_from, config)
        config['replay_reused_from'] = str(args.resume_from.resolve())
        config['quality_timing_allocations'] = 'Imported and new quality rows span allocations; use the imported same-allocation normalized replay for cache-performance attribution.'
    atomic(root/'config.json', config)
    runtime = {'ABLATION_CODE_DIR': str(frozen), 'VENV_DIR': '/scratch/hoangu/latentmas-repro-4803113/venv',
               'HF_HOME': '/scratch/hoangu/latentmas-repro-4803113/hf', 'HF_HUB_OFFLINE': '1',
               'HF_DATASETS_OFFLINE': '1', 'OMP_NUM_THREADS': '4', 'MPLBACKEND': 'Agg'}
    (root/'runtime.env').write_text('\n'.join('export '+key+'='+shlex.quote(value) for key, value in runtime.items())+'\n')
    settings = [('A / original', 'KV được giữ trong mỗi bước và giữa cả 4 agent.', 'Reference: accuracy, thời gian và bộ nhớ.'),
                ('B / rebuild_handoff', 'Bỏ KV trước Critic, Refiner, Judger; dựng lại từ toàn bộ embeddings trước đó. Giữ cache trong agent.', 'Đo chi phí tái sử dụng KV tại handoff, giữ nội dung lịch sử.'),
                ('C / full_recompute', 'Mỗi forward tính toàn bộ prefix với use_cache=False, past=None.', 'Chỉ replay A/B/C cùng embeddings và token reference; không chấm accuracy C.'),
                ('D / no_communication', 'Reset cache và lịch sử trước từng agent; vẫn thực hiện 40 latent steps cho mỗi agent trung gian.', 'Đo tác động của giao tiếp; context ngắn hơn nên tốc độ không chỉ phản ánh caching.')]
    body = '<p>Benchmark: ARC-Challenge test ('+str(len(manifest))+' câu). Phạm vi thí nghiệm: '+str(args.quality_samples)+' câu đầu, cùng thứ tự gốc. Không tự mở rộng sau pilot. Không đổi trọng số, checkout upstream, parser hay prompt.</p>'+render_table(['Setting', 'Can thiệp', 'Mục tiêu'], settings)
    if config.get('resume_from'):
        body += '<p class="notice">Tiếp tục từ checkpoint: '+str(config['reused_quality_samples'])+'. Chỉ sinh các câu còn thiếu đến target. Validation và replay đã hoàn thành được giữ nguyên cùng hồ sơ nguồn; replay vẫn là '+str(config['replay_samples'])+' câu × '+str(config['replay_repeats'])+' lần, không phải '+str(args.quality_samples)+' câu. Thời gian sinh tự do có dữ liệu từ các allocation khác nhau; kết luận về KV dựa trên replay cùng allocation.</p>'
    body += '<h2>Trình tự job</h2><ol><li>GPU validation: so khớp toàn bộ trace/câu trả lời A với hàm upstream gốc trên câu đầu; kiểm tra logits B/C trên cùng tape.</li><li>Pilot: chạy A, B, D trên '+str(pilot_samples)+' câu đầu. Các process riêng trên cùng GPU, warmup trước và ngoài thời gian đo. A ghi RNG trước/sau từng câu và tape '+str(args.replay_samples)+' câu đầu.</li><li>Replay: A/B/C dùng cùng embeddings/latent vectors/token đầu ra A, tối đa '+str(args.max_decode_steps)+' token/câu, '+str(args.replay_repeats)+' lần lặp, thứ tự mode luân phiên. Dùng số token reference thực tế nếu ngắn hơn giới hạn. Mọi mode chỉ tính logits vị trí cuối và không thu hidden states; không dùng phép đo này để chấm accuracy.</li><li>Xuất báo cáo ở giới hạn '+str(args.quality_samples)+' câu đã cấu hình. Nếu target được yêu cầu lớn hơn pilot, chỉ tiếp tục đến target đó; không tự chuyển sang toàn bộ benchmark.</li><li>Xuất báo cáo cuối. CPU job afterany xuất lại báo cáo cả khi GPU job thất bại hoặc hết giờ. Một CPU job độc lập chờ các job benchmark gốc kết thúc để tổng hợp đầy đủ ba setting trước đó.</li></ol>'
    body += '<h2>Chỉ số và thống kê</h2><ul><li>Accuracy, Wilson 95% CI; gained/lost trên từng câu; bootstrap ghép cặp 2000 lần và McNemar exact hai phía. Các phép kiểm định mang tính thăm dò.</li><li>Thời gian end-to-end ngoài model load, mean/P50/P95; replay tách agent prefill, latent steps, rebuild và Judger prefill/decode.</li><li>Peak CUDA allocated/reserved, kích thước KV, số forward và tổng số vị trí input thực sự được tính lại. Replay lấy câu hỏi làm đơn vị bootstrap sau khi trung bình các lần lặp.</li><li>Raw answer, trace, parser failure, token cap, bảng đối chiếu câu đúng/sai. Token đếm text có EOS, không bao gồm latent steps.</li></ul>'
    body += '<h2>Điều kiện hợp lệ và giới hạn</h2><p>A phải khớp upstream. B/C phải qua kiểm chứng tương đương cấu trúc bằng FP32 (relative L2 ≤ 1e-4); đồng thời BF16 giữ top1 agreement ≥ 85% trên các điểm kiểm tra. BF16 L2 error được công bố, không coi là bitwise-equivalent. Đối chứng FP32 chỉ trong process validation; mọi phép đo và sinh tự do vẫn BF16. Chênh lệch đáp án A/B có thể do làm tròn và sampling, không có nghĩa B đã bỏ mất thông tin.</p><p>Phiên bản đầu dừng khi C có BF16 relative L2 3.30%, dù top1 trùng 8/8; phiên bản này thêm FP32 để phân biệt sai số số học với lỗi prefix. Hồ sơ lần đầu được giữ tại đường dẫn supersedes trong config.</p><p>Nếu một phase lỗi, không tiến lên toàn bộ benchmark. Chỉ đánh dấu hoàn thành khi đủ mẫu và đủ phép đo. Một seed, một benchmark; hiệu năng sinh tự do có thể bị ảnh hưởng bởi độ dài output. KV bytes bằng 0 ở C không đồng nghĩa peak VRAM thấp hơn vì prefix được tính lại.</p>'
    body += '<h2>Cấu hình đóng băng</h2><pre>'+__import__('html').escape(json.dumps(config, ensure_ascii=False, indent=2))+'</pre>'
    (root/'PLAN_VI.html').write_text(page('Kế hoạch KV-cache ablation trên ARC-Challenge', body))
    if not config.get('resume_from'):
        full_benchmark(reference)
    summarize(root)
    return root, frozen, config


def submit(root, frozen, config, dry_run):
    record = {'created_at_utc': datetime.now(timezone.utc).isoformat(), 'run_dir': str(root), 'jobs': []}
    path = root/'submission'/'jobs.json'

    def add(kind, args):
        command = ['sbatch', '--parsable', '--export=ALL', *args]
        if dry_run:
            record['jobs'].append({'kind': kind, 'command': command, 'state': 'DRY_RUN'})
            atomic(path, record)
            return {'gpu_suite': 'DRY_GPU', 'ablation_report': 'DRY_REPORT', 'full_benchmark_report': 'DRY_FULL'}[kind]
        proc = subprocess.run(command, cwd=root/'submission', text=True, capture_output=True)
        job_id = proc.stdout.strip().split(';', 1)[0]
        entry = {'kind': kind, 'command': command, 'exit_code': proc.returncode,
                 'stdout': proc.stdout, 'stderr': proc.stderr, 'job_id': job_id}
        record['jobs'].append(entry)
        atomic(path, record)
        if proc.returncode or not job_id.isdigit():
            raise RuntimeError('sbatch failed: '+str(entry))
        return job_id

    gpu = add('gpu_suite', ['--time='+config['resources']['time_limit'], str(frozen/'run_gpu.sh'), str(root/'config.json')])
    add('ablation_report', ['--dependency=afterany:'+gpu, str(frozen/'run_report.sh'), str(frozen), '--run-dir', str(root)])
    if config.get('resume_from'):
        # The existing full-benchmark reporting job remains responsible for its
        # original run; extending an ablation must not submit a duplicate report.
        print(json.dumps(record, ensure_ascii=False, indent=2))
        return
    previous_jobs = json.loads((Path(config['reference_full_benchmark'])/'submission'/'jobs.json').read_text())
    active = set(subprocess.check_output(['squeue', '-h', '-u', __import__('getpass').getuser(), '-o', '%i'], text=True).split())
    # Completed jobs can already be purged from slurmctld. Depend only on live
    # jobs; the report independently verifies that every result has all samples.
    wait_ids = [j['job_id'] for j in previous_jobs['jobs'] if j['job_id'] in active]
    dependency = ['--dependency=afterany:'+':'.join(wait_ids)] if wait_ids else []
    add('full_benchmark_report', [*dependency, str(frozen/'run_report.sh'), str(frozen),
                                  '--full-benchmark-dir', config['reference_full_benchmark']])
    print(json.dumps(record, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reference', type=Path, default=Path('/home/hoangu/latentmas-batch-runs/arc-challenge-full-20261124T171255Z'))
    parser.add_argument('--output-root', type=Path, default=Path('/home/hoangu/latentmas-ablation-runs'))
    parser.add_argument('--pilot-samples', type=int, default=128)
    parser.add_argument('--quality-samples', type=int, default=128,
                        help='Total A/B/D sample limit; default 128. Full benchmark requires explicitly setting 1172.')
    parser.add_argument('--replay-samples', type=int, default=16)
    parser.add_argument('--replay-repeats', type=int, default=3)
    parser.add_argument('--max-decode-steps', type=int, default=128)
    parser.add_argument('--time-limit', default='24:00:00')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--supersedes', type=Path)
    parser.add_argument('--resume-from', type=Path,
                        help='Import compatible completed validation/replay and quality prefix; run only missing samples.')
    args = parser.parse_args()
    root, frozen, config = create(args)
    submit(root, frozen, config, args.dry_run)


if __name__ == '__main__':
    main()
