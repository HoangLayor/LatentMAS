"""Read saved outputs; build auditable casebook and error catalogue, no inference."""
import ast
import csv
import hashlib
import html
import json
import re
import subprocess
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
NEW = ROOT.parent / 'latentmas-repro-4868195'
METHODS = ['baseline', 'text_mas', 'latent_mas']
LABELS = {'baseline': 'Single', 'text_mas': 'TextMAS', 'latent_mas': 'LatentMAS'}
SCRIPT_RE = re.compile('[\u0600-\u06ff\u4e00-\u9fff\u0400-\u04ff]')

ANNOTATIONS = {
    6: ('Phân loại DFTD', 'Single ưu tiên chronic thay vì cơ chế cell-cycle theo passage; TextMAS và LatentMAS khớp gold B.'),
    11: ('Phương án không chứa đáp án điển hình', 'TextMAS nhận ra plasma membranes có ở cả hai loại tế bào nhưng vẫn chọn C; LatentMAS cũng tự mâu thuẫn rồi chọn C. Single chọn B, khớp gold.'),
    12: ('Đổi tiêu chí thành trực tiếp', 'TextMAS bổ sung tiêu chí direct effect và giữ C xuyên chuỗi; Single/LatentMAS giữ quan hệ năng lượng → gió → sóng và chọn A.'),
    20: ('Sai kiến thức/lập luận lặp qua agent', 'Cả ba chọn microscope D thay vì experimentation C; Critic nhắc thí nghiệm nhưng không đổi kết luận.'),
    24: ('LatentMAS thoái hóa output', 'LatentMAS trộn hệ chữ, lặp about/cụm Ả Rập và chạm 2048 tokens; hai phương pháp còn lại chọn C.'),
    27: ('Diễn giải weather/climate', 'Cả ba chọn D theo lập luận flash flood là ngoại lệ; gold B. Không có parser/cap giải thích sai số này.'),
    29: ('Single bị cắt; đáp án đúng nhưng giải thích kém', 'Single chạm cap, fallback lấy 100. TextMAS chọn C qua oxygen. LatentMAS chọn C nhưng dùng nhiều dấu gạch dưới và liên hệ C với food chain thiếu nhất quán.'),
    30: ('Cơ chế so với mô tả; gold/wording cần đọc kỹ', 'Single do dự và bị cắt; TextMAS/LatentMAS chọn porous A, gold buoyant B. Phân loại theo nhãn benchmark, không tự sửa gold.'),
    50: ('Critic sửa lựa chọn sai', 'TextMAS Planner nghiêng B, Critic chuyển sang A, Refiner/Judger giữ A. Single/LatentMAS chọn D; Single bị cắt và boxed D nằm trong think.'),
    55: ('Cần rà soát gold độc lập', 'Cả ba chọn tectonic movements B, gold asteroid impacts C. NASA mô tả tidal stress gây nứt; chưa đủ để tự đổi nhãn câu benchmark.'),
    57: ('Recording bị đổi thành visualization', 'TextMAS Critic tách chart để ghi dữ liệu với graph để biểu diễn quan hệ, cuối cùng C. LatentMAS chọn D. Refiner của TextMAS có một câu tiếng Trung nhưng final answer vẫn hợp lệ.'),
    68: ('Lỗi ngữ cảnh kết hợp thoái hóa', 'Single/TextMAS chọn sunlight D thay runoff C; Critic có nhắc runoff bồi dưỡng chất nhưng không đổi lựa chọn. LatentMAS lặp Which đến cap.'),
    70: ('Primary cause so với direct mechanism', 'TextMAS Critic đã nhắc Sun là primary driver A nhưng Refiner/Judger giữ condensation C. LatentMAS chọn A, khớp gold.'),
    71: ('Necessary bị đổi thành available', 'TextMAS Planner/Critic xét tài nguyên có trên Mặt Trăng, Critic đưa D=1, chuỗi giữ D. Single bị cắt, fallback 2. LatentMAS chọn A=4, khớp gold.'),
    73: ('Hợp thức hóa không có nguồn; thoái hóa', 'TextMAS chọn ocean depth A và viện dẫn peer-reviewed studies nhưng không đưa nguồn. Single chạm cap, boxed A trong think. LatentMAS lặp Hur đến cap; gold B.'),
    87: ('Single bị cắt; đúng nhãn chưa bảo đảm giải thích', 'Single fallback 1940 sau cap. TextMAS chọn A. LatentMAS vừa viết boxed A is incorrect vừa kết thúc boxed A; chấm đúng theo nhãn.'),
    105: ('Ưu tiên sai nguy cơ', 'Single/LatentMAS chọn dark glasses B; TextMAS giữ breathing masks C theo rủi ro hít bào tử. LatentMAS tự mô tả kính không bảo vệ bào tử nhưng cuối cùng vẫn chọn kính.'),
    113: ('Trộn độ cao, mật độ và gradient áp suất', 'Single bị cắt, fallback 3; TextMAS chọn A; LatentMAS kết hợp áp suất thấp ở cao độ lớn với chuyển động xuống thung lũng rồi chọn B.'),
    123: ('Bỏ qua từ might', 'Single loại recreational ponds vì không phổ biến, tự suy luận mining giảm landfill rồi chọn A. Hai MAS chọn D, khớp gold.'),
}

PRIMARY_ERROR = {
    'baseline': {6:'valid_label_reasoning',20:'valid_label_reasoning',27:'valid_label_reasoning',29:'cap_invalid',30:'cap_invalid',50:'cap_valid_label',55:'gold_review',68:'valid_label_reasoning',70:'valid_label_reasoning',71:'cap_invalid',73:'cap_valid_label',87:'cap_invalid',105:'valid_label_reasoning',113:'cap_invalid',123:'valid_label_reasoning'},
    'text_mas': {11:'contradiction_not_resolved',12:'criterion_drift_consensus',20:'shared_wrong_premise',27:'valid_label_reasoning',30:'wording_review',55:'gold_review',68:'context_not_used',70:'critique_not_adopted',71:'necessity_availability_confusion',73:'unsupported_authority'},
    'latent_mas': {11:'self_contradiction',20:'valid_label_reasoning',24:'repetitive_decode_cap',27:'valid_label_reasoning',30:'wording_review',50:'valid_label_reasoning',55:'gold_review',57:'task_interpretation_drift',68:'repetitive_decode_cap',73:'repetitive_decode_cap',105:'self_contradiction',113:'valid_label_reasoning'},
}


def load_run(root):
    manifest = json.loads((root / 'samples.json').read_text())
    tree = ast.parse((root / 'upstream/utils.py').read_text())
    functions = ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in {'extract_gsm8k_answer', 'normalize_answer'}], type_ignores=[])
    namespace = {'re': re, 'Optional': Optional}
    exec(compile(functions, 'upstream/utils.py', 'exec'), namespace)
    subprocess.run(['git', 'diff', '--exit-code', 'HEAD'], cwd=root / 'upstream', check=True)
    data = {}
    for method in METHODS:
        records = [json.loads(line) for line in (root / 'results' / method / 'predictions.jsonl').read_text().splitlines()]
        for i, row in enumerate(records):
            assert row['sample_index'] == i
            assert all(row[k] == manifest[i][k] for k in ['question', 'gold', 'question_sha256'])
            assert hashlib.sha256(row['question'].encode()).hexdigest() == row['question_sha256']
            assert namespace['normalize_answer'](namespace['extract_gsm8k_answer'](row['raw_prediction'])) == row['prediction']
            assert bool(row['prediction'] and row['gold'] and row['prediction'] == row['gold']) == row['correct']
            assert sum(e['output_tokens_including_eos'] for e in row['generation_events']) == row['output_tokens_including_eos']
            if method == 'latent_mas':
                assert len(row['agents']) == 4
                assert all(a['latent_steps'] == 40 and not a['output'] for a in row['agents'][:-1])
        data[method] = records
    return data


def features(row):
    words = re.findall(r'\w+', row['raw_prediction'].casefold())
    longest = streak = 0
    previous = longest_word = None
    for word in words:
        streak = streak + 1 if word == previous else 1
        if streak > longest:
            longest, longest_word = streak, word
        previous = word
    boxes = list(re.finditer(r'\\boxed\{([^}]*)\}', row['raw_prediction']))
    return {
        'sample_id': row['sample_index'] + 1, 'correct': row['correct'], 'prediction': row['prediction'],
        'invalid_answer': row['prediction'] not in ['a', 'b', 'c', 'd'], 'hit_token_cap': row['hit_token_cap'],
        'output_tokens': row['output_tokens_including_eos'],
        'non_latin_final': bool(SCRIPT_RE.search(row['raw_prediction'])),
        'non_latin_any_agent': any(SCRIPT_RE.search(a['output']) for a in row['agents']),
        'longest_identical_word_run': longest, 'longest_run_word': longest_word,
        'last_box_before_endthink': bool(boxes and boxes[-1].start() < row['raw_prediction'].rfind('</think>')),
    }


def summary(records):
    fs = [features(row) for row in records]
    return {
        'n': len(records), 'correct': sum(row['correct'] for row in records),
        'wrong': sum(not row['correct'] for row in records),
        'valid_label_wrong': sum(not f['correct'] and not f['invalid_answer'] for f in fs),
        'invalid': sum(f['invalid_answer'] for f in fs),
        'cap': sum(f['hit_token_cap'] for f in fs),
        'final_non_latin': sum(f['non_latin_final'] for f in fs),
        'final_non_latin_correct': sum(f['non_latin_final'] and f['correct'] for f in fs),
        'any_agent_non_latin': sum(f['non_latin_any_agent'] for f in fs),
        'max_word_run_ge_8_ids': [f['sample_id'] for f in fs if f['longest_identical_word_run'] >= 8],
        'boxes_before_endthink_ids': [f['sample_id'] for f in fs if f['last_box_before_endthink']],
        'features': fs,
    }


old, new = load_run(ROOT), load_run(NEW)
facts = {
    'generated_at_vietnam': datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')).isoformat(),
    'primary_run': str(ROOT), 'supplementary_run': str(NEW), 'all_sample_ids_start_at': 1,
    'audit_records': sum(map(len, old.values())) + sum(map(len, new.values())),
    'run128': {m: summary(rows) for m, rows in old.items()},
    'run256_partial': {m: summary(rows) for m, rows in new.items()},
    'common80_new': {m: summary(rows[:80]) for m, rows in new.items()},
    'cross_run_overlap': {},
}
for method in METHODS:
    overlapping = list(zip(old[method], new[method]))
    facts['cross_run_overlap'][method] = {
        'n': len(overlapping),
        'identical_final_outputs': sum(a['raw_prediction'] == b['raw_prediction'] for a, b in overlapping),
        'identical_agent_outputs': sum([x['output'] for x in a['agents']] == [x['output'] for x in b['agents']] for a, b in overlapping),
    }
lengths = [sum(len(a['input_ids']) + a.get('latent_steps', 0) for a in r['agents']) for r in old['latent_mas']]
facts['expected_context_before_judger_decode'] = {'minimum': min(lengths), 'maximum': max(lengths), 'actual_cache_lengths_logged': False}
facts['gold_unchanged'] = True
(OUT / 'findings.json').write_text(json.dumps(facts, ensure_ascii=False, indent=2) + '\n')

union = sorted({i + 1 for rows in old.values() for i, r in enumerate(rows) if not r['correct']})
assert union == sorted(ANNOTATIONS)
for method in METHODS:
    assert set(PRIMARY_ERROR[method]) == {r['sample_index'] + 1 for r in old[method] if not r['correct']}
columns = ['sample_id', 'topic', 'question', 'gold', 'baseline_prediction', 'text_mas_prediction', 'latent_mas_prediction',
           'baseline_error_type', 'text_mas_error_type', 'latent_mas_error_type', 'review']
with (OUT / 'error_catalogue_128.csv').open('w', newline='', encoding='utf-8-sig') as handle:
    writer = csv.DictWriter(handle, fieldnames=columns)
    writer.writeheader()
    for sid in union:
        topic, note = ANNOTATIONS[sid]
        record = {'sample_id': sid, 'topic': topic, 'question': old['baseline'][sid-1]['question'],
                  'gold': old['baseline'][sid-1]['gold'], 'review': note}
        for method in METHODS:
            row = old[method][sid-1]
            record[method + '_prediction'] = row['prediction']
            record[method + '_error_type'] = PRIMARY_ERROR[method].get(sid, 'correct_by_gold')
        writer.writerow(record)

extra_ids = [136, 140, 153, 183, 199, 224, 247, 252, 255]
EXTRA_NOTES = {
    136:'LatentMAS trộn English/Chinese/Vietnamese/Arabic rồi lặp cụm That ال; Single đúng B.',
    140:'Cả Single và LatentMAS do dự tới cap; đây không phải ví dụ chắc chắn của lặp từ vô nghĩa. Latent parser fallback lấy 1.',
    153:'LatentMAS chọn đúng nội dung cooled lava nhưng boxed د, chấm sai bởi alphabet A/B/C/D; không chạm cap.',
    183:'LatentMAS do dự giữa các quá trình tạo đá tới cap; không đồng nhất với kiểu lặp Which/Hur.',
    199:'LatentMAS chuyển hệ chữ và lặp chuỗi Arabic tới cap; Single đúng B.',
    224:'LatentMAS trộn hệ chữ rồi lặp tới cap; Single đúng A.',
    247:'LatentMAS kết luận elevation, khớp nội dung gold A, nhưng boxed ا nên sai theo parser gốc; không chạm cap.',
    252:'Cả hai chạm cap; LatentMAS trộn hệ chữ và lặp ال, Single suy luận kéo dài. TextMAS chưa chạy tới câu này.',
    255:'LatentMAS chuyển hệ chữ và lặp cụm The الج ال ال; Single đúng D.',
}
esc = lambda value: html.escape(str(value))
pre = lambda value: '<pre>' + esc(value) + '</pre>'
parts = ['''<!doctype html><html lang="vi"><meta charset="utf-8"><title>LatentMAS — đối chiếu hành vi</title>
<style>body{font:16px/1.6 system-ui,sans-serif;max-width:1100px;margin:35px auto;padding:0 20px;color:#182230;background:#f8fafc}article,section{background:white;border:1px solid #cbd5e1;border-radius:10px;padding:18px;margin:16px 0}h1,h2,h3{line-height:1.3}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:13px/1.55 ui-monospace,monospace}summary{cursor:pointer;font-weight:600;padding:7px}nav a{display:inline-block;padding:4px 9px}.ok{color:#0f766e}.bad{color:#b91c1c}small{color:#475569}</style>
<h1>Đối chiếu nguyên văn các câu đáng chú ý</h1><p>Phần chính: 19 câu mà ít nhất một setting sai trong lượt 128 mẫu. Phần bổ sung: 9 câu của lượt 256; TextMAS chưa có kết quả ở các ID này. ID bắt đầu từ 1. Gold và scoring giữ nguyên; nhận xét là phân tích thủ công, không phải nhãn benchmark mới. Nội dung model bên dưới là dữ liệu đã escape HTML.</p><nav>''']
for sid in union:
    parts.append(f'<a href="#old-{sid}">128/#{sid}</a>')
for sid in extra_ids:
    parts.append(f'<a href="#new-{sid}">256/#{sid}</a>')
parts.append('</nav>')
for label, dataset, ids in [('old', old, union), ('new', new, extra_ids)]:
    for sid in ids:
        reference = dataset['baseline'][sid-1]
        note = ANNOTATIONS[sid][1] if label == 'old' else EXTRA_NOTES[sid]
        parts.append(f'<article id="{label}-{sid}"><h2>{"128" if label == "old" else "256"} mẫu · Câu #{sid} · gold {esc(reference["gold"]).upper()}</h2>{pre(reference["question"])}<p><b>Nhận xét:</b> {esc(note)}</p>')
        for method in METHODS:
            if len(dataset[method]) < sid:
                parts.append(f'<p>{LABELS[method]}: chưa có kết quả cho ID này.</p>')
                continue
            row = dataset[method][sid-1]
            feat = features(row)
            status = 'ĐÚNG theo gold' if row['correct'] else 'SAI theo gold'
            parts.append(f'<section><h3 class="{"ok" if row["correct"] else "bad"}">{LABELS[method]} · {status} · prediction {esc(row["prediction"])}</h3><small>{row["output_tokens_including_eos"]} output tokens; {row["inference_wall_sec"]:.2f}s; cap={row["hit_token_cap"]}; non-Latin marker={feat["non_latin_final"]}; longest identical word run={feat["longest_identical_word_run"]}</small><details><summary>Final output đầy đủ</summary>{pre(row["raw_prediction"])}</details>')
            for agent in row['agents']:
                parts.append(f'<details><summary>{esc(agent["name"])} / {esc(agent["role"])}</summary>')
                if agent.get('latent_steps') is not None:
                    parts.append(f'<p>{agent["latent_steps"]} latent steps theo trace; không có vector/norm hay output văn bản trung gian được lưu.</p>')
                else:
                    parts.append(pre(agent['output']))
                parts.append('<details><summary>Input prompt</summary>' + pre(agent['input']) + '</details></details>')
            parts.append('</section>')
        parts.append('</article>')
parts.append('</html>')
(OUT / 'casebook.html').write_text(''.join(parts))
print(json.dumps({'audited_records': facts['audit_records'], 'catalogue_cases': len(union), 'casebook_cases':len(union)+len(extra_ids), 'cross_run_overlap':facts['cross_run_overlap']}, indent=2))
