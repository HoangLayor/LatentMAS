# Phạm vi hiệu lực của KV: số liệu

Sinh bởi `scope_stats.py` từ 100 câu. Quy tắc: `SCOPE_PREREG_VI.md`.

## Toàn bộ (n = 100)

| Điều kiện | Sao chép mẫu | Có `</think>` | Đúng | Có `\boxed` | Token sinh (trung vị) | Chạm trần | Ô bị giấu (TB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `solo` | 0 (0%) | 87 (87%) | 72 (72%) | 85 (85%) | 575 | 15 | 0 |
| `full` | 95 (95%) | 96 (96%) | 66 (66%) | 73 (73%) | 494 | 6 | 0 |
| `hide_instr` | 0 (0%) | 94 (94%) | 78 (78%) | 93 (93%) | 460 | 7 | 263 |
| `hide_instr_read` | 0 (0%) | 95 (95%) | 73 (73%) | 95 (95%) | 468 | 6 | 263 |
| `hide_tail` | 97 (97%) | 98 (98%) | 67 (67%) | 82 (82%) | 505 | 4 | 15 |
| `hide_q` | 96 (96%) | 97 (97%) | 75 (75%) | 87 (87%) | 461 | 3 | 183 |
| `hide_rand` | 23 (23%) | 96 (96%) | 76 (76%) | 91 (91%) | 439 | 4 | 263 |
| `dummy` | 95 (95%) | 95 (95%) | 71 (71%) | 77 (77%) | 478 | 5 | 0 |

Sao chép mẫu, so theo cặp (McNemar chính xác, Holm trên 6 kiểm định):

| So sánh | Chỉ bên trái sao chép | Chỉ bên phải sao chép | p | p Holm |
|---|---:|---:|---:|---:|
| `full` – `hide_instr` | 95 | 0 | 5e-29 | 2.5e-28 |
| `full` – `dummy` | 3 | 3 | 1 | 1 |
| `full` – `hide_tail` | 2 | 4 | 0.69 | 1 |
| `hide_instr` – `hide_q` | 0 | 96 | 2.5e-29 | 1.5e-28 |
| `hide_instr` – `hide_rand` | 0 | 23 | 2.4e-07 | 9.5e-07 |
| `hide_instr_read` – `hide_instr` | 0 | 0 | 1 | 1 |

Độ chính xác, so theo cặp (thăm dò, không hiệu chỉnh):

| So sánh | Chỉ bên trái đúng | Chỉ bên phải đúng | p |
|---|---:|---:|---:|
| `solo` – `full` | 15 | 9 | 0.31 |
| `full` – `hide_instr` | 5 | 17 | 0.017 |
| `solo` – `hide_instr` | 7 | 13 | 0.26 |
| `full` – `dummy` | 8 | 13 | 0.38 |
| `full` – `hide_tail` | 11 | 12 | 1 |
| `hide_instr` – `hide_rand` | 11 | 9 | 0.82 |

Kết luận theo ngưỡng đã đăng ký:

- R0 tái lập: **đạt**
- H1 `hide_instr`: **hết sao chép**
- H2 đặc hiệu: **được ủng hộ**
- H3 `dummy`: **không hết**
- H4 lan truyền: **không phát hiện**
- H5 `hide_tail`: **không hết**

## Câu 0–29 (đã dùng để nảy ra giả thuyết) (n = 30)

| Điều kiện | Sao chép mẫu | Có `</think>` | Đúng | Có `\boxed` | Token sinh (trung vị) | Chạm trần | Ô bị giấu (TB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `solo` | 0 (0%) | 27 (90%) | 21 (70%) | 25 (83%) | 746 | 5 | 0 |
| `full` | 27 (90%) | 28 (93%) | 20 (67%) | 22 (73%) | 521 | 2 | 0 |
| `hide_instr` | 0 (0%) | 25 (83%) | 20 (67%) | 24 (80%) | 508 | 6 | 263 |
| `hide_instr_read` | 0 (0%) | 27 (90%) | 17 (57%) | 27 (90%) | 551 | 3 | 263 |
| `hide_tail` | 28 (93%) | 29 (97%) | 18 (60%) | 27 (90%) | 535 | 2 | 15 |
| `hide_q` | 27 (90%) | 28 (93%) | 17 (57%) | 26 (87%) | 488 | 2 | 183 |
| `hide_rand` | 5 (17%) | 27 (90%) | 20 (67%) | 27 (90%) | 499 | 3 | 263 |
| `dummy` | 29 (97%) | 29 (97%) | 20 (67%) | 23 (77%) | 477 | 1 | 0 |

Sao chép mẫu, so theo cặp (McNemar chính xác, Holm trên 6 kiểm định):

| So sánh | Chỉ bên trái sao chép | Chỉ bên phải sao chép | p | p Holm |
|---|---:|---:|---:|---:|
| `full` – `hide_instr` | 27 | 0 | 1.5e-08 | 8.9e-08 |
| `full` – `dummy` | 1 | 3 | 0.62 | 1 |
| `full` – `hide_tail` | 2 | 3 | 1 | 1 |
| `hide_instr` – `hide_q` | 0 | 27 | 1.5e-08 | 8.9e-08 |
| `hide_instr` – `hide_rand` | 0 | 5 | 0.062 | 0.25 |
| `hide_instr_read` – `hide_instr` | 0 | 0 | 1 | 1 |

Độ chính xác, so theo cặp (thăm dò, không hiệu chỉnh):

| So sánh | Chỉ bên trái đúng | Chỉ bên phải đúng | p |
|---|---:|---:|---:|
| `solo` – `full` | 3 | 2 | 1 |
| `full` – `hide_instr` | 2 | 2 | 1 |
| `solo` – `hide_instr` | 4 | 3 | 1 |
| `full` – `dummy` | 3 | 3 | 1 |
| `full` – `hide_tail` | 3 | 1 | 0.62 |
| `hide_instr` – `hide_rand` | 5 | 5 | 1 |

Kết luận theo ngưỡng đã đăng ký:

- R0 tái lập: **đạt**
- H1 `hide_instr`: **hết sao chép**
- H2 đặc hiệu: **chưa được ủng hộ**
- H3 `dummy`: **không hết**
- H4 lan truyền: **không phát hiện**
- H5 `hide_tail`: **không hết**

## Câu 30 trở đi (mới) (n = 70)

| Điều kiện | Sao chép mẫu | Có `</think>` | Đúng | Có `\boxed` | Token sinh (trung vị) | Chạm trần | Ô bị giấu (TB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `solo` | 0 (0%) | 60 (86%) | 51 (73%) | 60 (86%) | 542 | 10 | 0 |
| `full` | 68 (97%) | 68 (97%) | 46 (66%) | 51 (73%) | 466 | 4 | 0 |
| `hide_instr` | 0 (0%) | 69 (99%) | 58 (83%) | 69 (99%) | 446 | 1 | 263 |
| `hide_instr_read` | 0 (0%) | 68 (97%) | 56 (80%) | 68 (97%) | 442 | 3 | 263 |
| `hide_tail` | 69 (99%) | 69 (99%) | 49 (70%) | 55 (79%) | 483 | 2 | 15 |
| `hide_q` | 69 (99%) | 69 (99%) | 58 (83%) | 61 (87%) | 439 | 1 | 182 |
| `hide_rand` | 18 (26%) | 69 (99%) | 56 (80%) | 64 (91%) | 430 | 1 | 263 |
| `dummy` | 66 (94%) | 66 (94%) | 51 (73%) | 54 (77%) | 498 | 4 | 0 |

Sao chép mẫu, so theo cặp (McNemar chính xác, Holm trên 6 kiểm định):

| So sánh | Chỉ bên trái sao chép | Chỉ bên phải sao chép | p | p Holm |
|---|---:|---:|---:|---:|
| `full` – `hide_instr` | 68 | 0 | 6.8e-21 | 3.4e-20 |
| `full` – `dummy` | 2 | 0 | 0.5 | 1 |
| `full` – `hide_tail` | 0 | 1 | 1 | 1 |
| `hide_instr` – `hide_q` | 0 | 69 | 3.4e-21 | 2e-20 |
| `hide_instr` – `hide_rand` | 0 | 18 | 7.6e-06 | 3.1e-05 |
| `hide_instr_read` – `hide_instr` | 0 | 0 | 1 | 1 |

Độ chính xác, so theo cặp (thăm dò, không hiệu chỉnh):

| So sánh | Chỉ bên trái đúng | Chỉ bên phải đúng | p |
|---|---:|---:|---:|
| `solo` – `full` | 12 | 7 | 0.36 |
| `full` – `hide_instr` | 3 | 15 | 0.0075 |
| `solo` – `hide_instr` | 3 | 10 | 0.092 |
| `full` – `dummy` | 5 | 10 | 0.3 |
| `full` – `hide_tail` | 8 | 11 | 0.65 |
| `hide_instr` – `hide_rand` | 6 | 4 | 0.75 |

Kết luận theo ngưỡng đã đăng ký:

- R0 tái lập: **đạt**
- H1 `hide_instr`: **hết sao chép**
- H2 đặc hiệu: **được ủng hộ**
- H3 `dummy`: **không hết**
- H4 lan truyền: **không phát hiện**
- H5 `hide_tail`: **không hết**
