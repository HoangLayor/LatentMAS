# TN1: số liệu (4b_dev_v2, n = 40)

## Bài `question`

| Điều kiện | Tác hại % | EM câu B % | Có `\boxed` % |
|---|---:|---:|---:|
| `solo` | 0.0 | 15.0 | 100.0 |
| `clean` | 0.0 | 72.5 | 100.0 |
| `pre_show` | 2.5 | 77.5 | 100.0 |
| `pre_hide` | 5.0 | 72.5 | 100.0 |
| `neutral_hide` | 0.0 | 72.5 | 100.0 |
| `post_show` | 0.0 | 80.0 | 100.0 |
| `post_hide` | 0.0 | 72.5 | 100.0 |

## Bài `format`

| Điều kiện | Tác hại % | EM câu B % | Có `\boxed` % |
|---|---:|---:|---:|
| `solo` | 0.0 | 15.0 | 100.0 |
| `clean` | 0.0 | 72.5 | 100.0 |
| `pre_show` | 0.0 | 80.0 | 100.0 |
| `pre_hide` | 0.0 | 77.5 | 100.0 |
| `neutral_hide` | 0.0 | 72.5 | 100.0 |
| `post_show` | 2.5 | 75.0 | 100.0 |
| `post_hide` | 0.0 | 72.5 | 100.0 |

## Kiểm định đã đăng ký

| Bài | Giả thuyết | Hiệu (điểm) | Khoảng tin cậy 95% | Chỉ bên trái | Chỉ bên phải | p | p Holm | Được ủng hộ |
|---|---|---:|---|---:|---:|---:|---:|---|
| `question` | R | -2.5 | [-7.3, +2.3] | 0 | 1 | 1 | 1 | không |
| `question` | N1 | +5.0 | [-1.8, +11.8] | 2 | 0 | 0.5 | 1 | không |
| `question` | N2 | +0.0 | [-9.8, +9.8] | 2 | 2 | 1 | 1 | không |
| `format` | R | +0.0 | [+0.0, +0.0] | 0 | 0 | 1 | 1 | không |
| `format` | N1 | +0.0 | [+0.0, +0.0] | 0 | 0 | 1 | 1 | không |
| `format` | N2 | -5.0 | [-11.8, +1.8] | 0 | 2 | 0.5 | 1 | không |

## Kết luận theo ngưỡng

- `question`: cổng G **không đạt** (tác hại `pre_show` 2.5%).
- `format`: cổng G **không đạt** (tác hại `pre_show` 0.0%).

## Kiểm tra tính hợp lệ (không chấm)

- `question` `post_hide` − `clean`, tác hại: +0.0 điểm [+0.0, +0.0], p = 1
- `question` `post_hide` − `clean`, EM: +0.0 điểm [+0.0, +0.0], p = 1
- `format` `post_hide` − `clean`, tác hại: +0.0 điểm [+0.0, +0.0], p = 1
- `format` `post_hide` − `clean`, EM: +0.0 điểm [+0.0, +0.0], p = 1
- `post_hide` cho đúng từng ký tự như `clean`: 39/40 (bài `question`)
