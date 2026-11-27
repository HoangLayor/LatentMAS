#!/usr/bin/env python3
"""Freeze and submit V100 compression pilot plus afterany CPU report."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

HERE=Path(__file__).resolve().parent
FILES=('codec.py','engine.py','experiment_support.py','run.py','run_gpu.sh','report.py','report_job.sh','test_codec.py','gpu_smoke.py','submit.py')

def sbatch(command):
    output=subprocess.check_output(command,text=True).strip()
    return output.split(';')[0]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--samples',type=int,default=16)
    ap.add_argument('--profile-samples',type=int,default=1)
    ap.add_argument('--time',default='06:00:00')
    ap.add_argument('--root',type=Path,default=Path('/home/hoangu/latentmas-compression-runs'))
    ap.add_argument('--dry-run',action='store_true')
    args=ap.parse_args()
    if not 1 <= args.samples <= 256 or not 0 <= args.profile_samples <= args.samples:
        raise ValueError('Invalid sample scope')
    name='kv-handoff-pilot-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    root=(args.root/name).resolve(); code=root/'submission/code'
    gpu=['sbatch','--parsable','--job-name=kv-compress-pilot','--account=hpc','--partition=gpu','--qos=batch-short',
         '--gres=gpu:v100:1','--cpus-per-task=4','--mem=24G','--time='+args.time,
         '--output='+str(root/'submission/slurm-gpu-%j.out'),
         '--export=ALL,RUN_DIR='+str(root)+',SCRIPT_DIR='+str(code)+',SAMPLES='+str(args.samples)+',PROFILE_SAMPLES='+str(args.profile_samples),
         str(code/'run_gpu.sh')]
    cpu=['sbatch','--parsable','--job-name=kv-compress-report','--account=hpc','--partition=cpu','--qos=cpu',
         '--cpus-per-task=1','--mem=4G','--time=01:00:00','--dependency=afterany:GPU_JOB_ID',
         '--output='+str(root/'submission/slurm-report-%j.out'),
         '--export=ALL,RUN_DIR='+str(root)+',SCRIPT_DIR='+str(code),str(code/'report_job.sh')]
    if args.dry_run:
        print(json.dumps({'run_dir':str(root),'gpu_command':gpu,'report_command':cpu},indent=2)); return
    code.mkdir(parents=True)
    for f in FILES: shutil.copy2(HERE/f,code/f)
    provenance={'created_at_utc':datetime.now(timezone.utc).isoformat(),'samples':args.samples,
                'profile_samples':args.profile_samples,'code_sha256':{f:hashlib.sha256((code/f).read_bytes()).hexdigest() for f in FILES},
                'gpu_command':gpu,'report_command_template':cpu}
    (root/'submission/provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    gpu_id=sbatch(gpu)
    (root/'submission/jobs.json').write_text(json.dumps({'gpu':gpu_id, 'cpu_report':None},indent=2)+'\n')
    cpu=[x.replace('GPU_JOB_ID',gpu_id) for x in cpu]
    try:
        cpu_id=sbatch(cpu)
    except Exception as e:
        print(json.dumps({'run_dir':str(root),'gpu':gpu_id,'report_submit_error':repr(e)})); raise
    (root/'submission/jobs.json').write_text(json.dumps({'gpu':gpu_id,'cpu_report':cpu_id,'report_command':cpu},indent=2)+'\n')
    print(json.dumps({'run_dir':str(root),'gpu':gpu_id,'cpu_report':cpu_id},indent=2))

if __name__=='__main__': main()
