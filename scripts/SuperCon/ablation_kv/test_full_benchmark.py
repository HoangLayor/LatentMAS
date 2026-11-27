"""Checkpoint integrity, paired-workload gates, completion and scheduler tests."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from summarize import atomic
from full_benchmark import launch_plan, quality_rows, shard_indices, validate_replay_case, validate_rows
from full_report import collect, holm


def row(index):
    question = 'question '+str(index)
    return {'sample_index':index,'question':question,'question_sha256':hashlib.sha256(question.encode()).hexdigest(),
            'gold':'a','solution':'','prediction':'a','raw_prediction':'A','agents':[],
            'correct':True,'inference_wall_sec':1.,'output_tokens_including_eos':4,
            'peak_cuda_allocated_bytes':100,'peak_kv_bytes':10}


def measurements(index, repeats=3):
    return [{'sample_index':index,'question_sha256':row(index)['question_sha256'],'mode':mode,'repeat':repeat,
             'decode_tokens':4,'latent_steps':120,'history_positions':200,'inference_wall_sec':1.+repeat,
             'phase_sec':{},'forward_stats':{'decode':{'input_positions':4}},
             'peak_kv_bytes':0 if mode=='full_recompute' else 10,'peak_cuda_allocated_bytes':100}
            for mode in ('original','rebuild_handoff','full_recompute') for repeat in range(repeats)]


class FullBenchmarkTests(unittest.TestCase):
    def test_all_questions_assigned_once_including_last(self):
        shards=[shard_indices(1172,16,i) for i in range(16)]
        flat=[i for group in shards for i in group]
        self.assertEqual(sorted(flat),list(range(1172)))
        self.assertEqual(len(flat),len(set(flat)))
        self.assertLessEqual(max(map(len,shards))-min(map(len,shards)),1)
        with self.assertRaises(ValueError):shard_indices(1172,16,16)

    def test_import_rejects_wrong_gold_or_reordered_prefix(self):
        rows=[row(0),row(1)]
        validate_rows(rows,rows)
        for changed in ([rows[1],rows[0]], [{**rows[0],'gold':'b'}], [{**rows[0],'correct':False}]):
            with self.assertRaises(ValueError):validate_rows(changed,rows)

    def test_committed_new_rows_cannot_duplicate_or_skip_prefix(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);folder=root/'quality/original';folder.mkdir(parents=True)
            (folder/'imported_predictions.jsonl').write_text(json.dumps(row(0))+'\n')
            atomic(folder/'records/0001.json',row(1))
            # An interrupted atomic write is not a committed record.
            (folder/'records/0002.json.tmp').write_text('{broken')
            self.assertEqual(len(quality_rows(root,'original',[row(i) for i in range(3)])),2)
            atomic(folder/'records/0000.json',row(0))
            with self.assertRaises(ValueError):quality_rows(root,'original',[row(i) for i in range(3)])

    def test_replay_rejects_missing_repeat_or_different_work_or_cache(self):
        config={'replay_repeats':3}
        rows=measurements(0)
        validate_replay_case(rows,0,config,row(0)['question_sha256'])
        with self.assertRaises(ValueError):validate_replay_case(rows[:-1],0,config)
        for key,value in (('decode_tokens',5),('question_sha256','bad'),('peak_kv_bytes',10)):
            bad=copy.deepcopy(rows);bad[-1][key]=value
            with self.assertRaises(ValueError):validate_replay_case(bad,0,config,row(0)['question_sha256'])

    def test_holm_controls_two_accuracy_comparisons(self):
        self.assertEqual(holm({'B':.01,'D':.04}),{'B':.02,'D':.04})
        self.assertEqual(holm({'B':.03,'D':.04}),{'B':.06,'D':.06})

    def fixture(self,root):
        config={'expected_samples':2,'replay_shards':2,'replay_repeats':3,'validation_indices':[0],
                'validation_top1_agreement_min':.85,'reference_full_benchmark':str(root/'native')}
        manifest=[row(0),row(1)]
        atomic(root/'submission/expected_samples.json',manifest)
        for mode in ('original','rebuild_handoff','no_communication'):
            folder=root/'quality'/mode;folder.mkdir(parents=True)
            (folder/'imported_predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in manifest))
            atomic(folder/'DONE',{})
        native=root/'native/results/latent_mas';native.mkdir(parents=True)
        (native/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in manifest))
        atomic(root/'validation_anchors/0000/validation/validation.json',
               {'native_fields_equal':{'raw_prediction':True},'numeric_replay_fp32':{'B':{'passed':True}},
                'numeric_replay_bf16':{'B':{'top1_agreement':1.}}})
        atomic(root/'validation_anchors/0000/validation/DONE',{})
        atomic(root/'validation/DONE',{})
        return config

    def test_quality_complete_is_not_full_experiment_complete(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);config=self.fixture(root)
            result,_,_=collect(root,config)
            self.assertFalse(result['all_complete'])
            self.assertEqual(result['replay_cases'],0)
            for i in range(2):
                atomic(root/f'replay_shards/{i:03d}/cases/{i:04d}.json',measurements(i))
                atomic(root/f'replay_shards/{i:03d}/DONE',{})
            result,_,_=collect(root,config)
            self.assertTrue(result['all_complete'])
            self.assertEqual(result['replay_measurements'],18)
            (root/'replay_shards/001/DONE').unlink()
            self.assertFalse(collect(root,config)[0]['all_complete'])

    def test_native_mismatch_prevents_complete_status(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);config=self.fixture(root)
            path=root/'native/results/latent_mas/predictions.jsonl'
            changed=[row(0),{**row(1),'raw_prediction':'different'}]
            path.write_text(''.join(json.dumps(r)+'\n' for r in changed))
            for i in range(2):
                atomic(root/f'replay_shards/{i:03d}/cases/{i:04d}.json',measurements(i))
                atomic(root/f'replay_shards/{i:03d}/DONE',{})
            result,_,_=collect(root,config)
            self.assertFalse(result['all_complete'])
            self.assertEqual(result['native_agreement']['all_fields_equal'],1)

    def test_job_graph_gates_quality_and_replay_on_validation(self):
        config={'run_dir':'/tmp/run','code_dir':'/tmp/run/code','replay_shards':16,'array_concurrency':4,
                'resources':{'account':'hpc','partition':'gpu','qos':'batch-short','gres':'gpu:v100:1',
                             'quality_time':'48:00:00','replay_time':'36:00:00'}}
        jobs={j['name']:j for j in launch_plan(config)['jobs']}
        self.assertEqual(jobs['quality_A']['dependencies'],['validation'])
        for name in ('quality_B','quality_D','paired_replay'):
            self.assertEqual(jobs[name]['dependencies'],['quality_A'])
        self.assertIn('--array=0-15%4',jobs['paired_replay']['command'])
        self.assertEqual(jobs['final_report']['dependency_type'],'afterany')
        self.assertEqual(len(jobs['final_report']['dependencies']),5)
        self.assertTrue(jobs['final_report']['command'][-2].endswith('/run_full_report.sh'))
        self.assertNotIn('--gres=gpu:v100:1',jobs['final_report']['command'])


if __name__=='__main__':unittest.main(verbosity=2)
