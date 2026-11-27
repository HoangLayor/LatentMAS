# Audit: OBF pilot

- Job 4921415 bị hủy khi pending trước khi chạy, nhằm thay thế 8 giờ tuần tự bằng array 4921502 với 5 task, mỗi task 2 giờ và tối đa 2 task đồng thời.
- Mã tác giả commit `36f43183e84d2fbf3b84c9bf4e3e06b7c442a523`, git status sạch khi kiểm tra.
- `launch_offline.py` SHA-256 `2dde91e6ab69f5e303dc9c40b4c4ce6f9a7444493d481639034be2acbf165e5e` là wrapper cục bộ, không sửa mã repo tác giả. Transformers 4.57.3 gọi `model_info` ngay cả khi offline để kiểm tra metadata Mistral; wrapper chỉ trả tags rỗng cho `Qwen/Qwen3-4B`. Model này không phải Mistral nên kết quả của nhánh kiểm tra tương ứng là false; các phép tính tokenizer/model/OBF không được thay đổi. Load tokenizer offline đã được kiểm tra thành công. Điều này không chứng minh bit-identical cho toàn rollout; so sánh paper còn khác GPU và tập mẫu.
- Môi trường `/scratch/hoangu/obf-paper-env`, venv độc lập, requirements của repo: Python 3.10, torch 2.9.0+cu128, transformers 4.57.3, datasets 4.4.1. Kiểm tra GPU L40S: phép nhân BF16 chạy được; dataset offline 1172 samples, tokenizer load được.
- Đối chiếu online `model_info('Qwen/Qwen3-4B')`: regex `base_model:.*mistralai` trả về false; SHA model là `1cfa9a7208912126459214e8b04321603b3df60c`, trùng cache offline. Do đó wrapper và API cho cùng quyết định trong nhánh phát hiện tokenizer Mistral.
