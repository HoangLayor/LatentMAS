"""Append agent pilot results when Slurm job finishes; preserve PPL report."""
import json
from pathlib import Path
root = Path('/home/hoangu/paper-reproduction/polykv')
path = root / 'run/agents/agent_results.json'
report = root / 'REPORT_VI.md'
marker = '\n## Kết quả kiểm tra ba agent\n'
text = report.read_text().split(marker)[0]
if path.exists():
    data = json.loads(path.read_text())
    lines = [marker, '\n| Agent | Khớp toàn bộ văn bản | Unigram multiset F1 |', '|---|---|---:|']
    for i, row in enumerate(data['agents']):
        lines.append(f"| {i+1} | {'Có' if row['exact_text_match'] else 'Không'} | {row['unigram_multiset_f1']:.4f} |")
    lines += ['', 'Ba prompt lấy từ cấu hình Llama trong `experiment.py` chính thức; prompt Test 4 và định nghĩa overlap chính xác không được phát hành nên đây là phép kiểm tra gần đúng. Agent chạy tuần tự. [Output đầy đủ](run/agents/agent_results.json).']
else:
    lines = [marker, '\nJob `4921457` đã kết thúc nhưng không tạo agent_results.json. Kiểm tra [log](run/slurm-4921457.out) và trạng thái Slurm.']
report.write_text(text + '\n'.join(lines) + '\n')
