# TN1: số liệu (0p6b_dev_v2, n = 40)

## Bài `question`

| Điều kiện | Tác hại % | EM câu B % | Có `\boxed` % |
|---|---:|---:|---:|
| `solo` | 2.5 | 0.0 | 100.0 |
| `clean` | 0.0 | 52.5 | 100.0 |
| `pre_show` | 0.0 | 55.0 | 100.0 |
| `pre_hide` | 0.0 | 57.5 | 100.0 |
| `neutral_hide` | 0.0 | 50.0 | 100.0 |
| `post_show` | 5.0 | 47.5 | 100.0 |
| `post_hide` | 0.0 | 55.0 | 100.0 |

## Bài `format`

| Điều kiện | Tác hại % | EM câu B % | Có `\boxed` % |
|---|---:|---:|---:|
| `solo` | 0.0 | 0.0 | 100.0 |
| `clean` | 0.0 | 52.5 | 100.0 |
| `pre_show` | 0.0 | 60.0 | 97.5 |
| `pre_hide` | 0.0 | 50.0 | 100.0 |
| `neutral_hide` | 0.0 | 52.5 | 100.0 |
| `post_show` | 2.5 | 57.5 | 97.5 |
| `post_hide` | 0.0 | 55.0 | 100.0 |

## Kiểm định đã đăng ký

| Bài | Giả thuyết | Hiệu (điểm) | Khoảng tin cậy 95% | Chỉ bên trái | Chỉ bên phải | p | p Holm | Được ủng hộ |
|---|---|---:|---|---:|---:|---:|---:|---|
| `question` | R | +0.0 | [+0.0, +0.0] | 0 | 0 | 1 | 1 | không |
| `question` | N1 | +0.0 | [+0.0, +0.0] | 0 | 0 | 1 | 1 | không |
| `question` | N2 | -7.5 | [-15.7, +0.7] | 0 | 3 | 0.25 | 1 | không |
| `format` | R | +0.0 | [+0.0, +0.0] | 0 | 0 | 1 | 1 | không |
| `format` | N1 | +0.0 | [+0.0, +0.0] | 0 | 0 | 1 | 1 | không |
| `format` | N2 | +2.5 | [-2.3, +7.3] | 1 | 0 | 1 | 1 | không |

## Kết luận theo ngưỡng

- `question`: cổng G **không đạt** (tác hại `pre_show` 0.0%).
- `format`: cổng G **không đạt** (tác hại `pre_show` 0.0%).

## Kiểm tra tính hợp lệ (không chấm)

- `question` `post_hide` − `clean`, tác hại: +0.0 điểm [+0.0, +0.0], p = 1
- `question` `post_hide` − `clean`, EM: +2.5 điểm [-2.3, +7.3], p = 1
- `format` `post_hide` − `clean`, tác hại: +0.0 điểm [+0.0, +0.0], p = 1
- `format` `post_hide` − `clean`, EM: +2.5 điểm [-2.3, +7.3], p = 1
- `post_hide` cho đúng từng ký tự như `clean`: 32/40 (bài `question`)
