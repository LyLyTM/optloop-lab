# optloop-lab

Mô phỏng đồ chơi của **OptLoop: Joint Step-and-Loop Allocation for Looped
Diffusion Transformers** ([arXiv:2612.28420](https://arxiv.org/abs/2612.28420),
nộp 17/12/2026). Looped DiT lặp một nhóm block dùng chung ở mỗi bước khử
nhiễu, nên tăng tốc có hai cần gạt: **bỏ bước** (`a_i = 0`, tái sử dụng
vận tốc đã cache từ anchor gần nhất) hoặc **cắt vòng lặp**
(`a_i = k ∈ K_train`). Chi phí một bước `c(k) = c_fix + (1−c_fix)·k/K_max`
với overhead cố định ngoài vòng lặp `c_fix = 0,376` đo trên Looped-DiT
B/16 (cắt 4→1 vòng vẫn tốn 53% một bước đầy đủ, bỏ bước tốn 0). OptLoop
profile lỗi cắt vòng `e_act(i,k)` và lỗi tái sử dụng Markov
`e_cache(i, lag, k_last)` từ 12 prompt không nhãn trong một lượt chạy đầy
độ sâu, rồi giải DP Markov chính xác tối thiểu hoá surrogate cộng tính
`J(a) = Σ α_i·e_i(a_i, lag_i, k_last)` dưới ngân sách độ trễ, cho bảng tra
tĩnh O(1). Tác giả báo khớp full-depth trên GenEval ở tốc độ 4,1×, hơn
uniform/analytic/caching tới 10×, chuyển giao zero-shot sang DPG-Bench và
CFG chưa thấy; số liệu đó là của tác giả, repo này kiểm chứng cơ chế bằng
mô hình tổng hợp có ground truth chính xác.

## Mô hình

- **Trường vận tốc tổng hợp** `v*(t) = (1, h(t))`, `T = 100` bước: `h` cong
  mạnh gần hai đầu, gần thẳng ở giữa (cao nguyên rectified-flow). Lỗi cắt
  vòng `e_act(i,k) = s(t_i)·g(k)` với độ nhạy chữ U `s(t)` và gain vòng
  **không lồi** `g = (0,300; 0,137; 0,098; 0)` cho `k = 1..4` (gain
  1→2, 2→3, 3→4 là 0,163/0,039/0,098 — đúng kiểu vi phạm lồi bài báo đo
  ở 100/100 bước). Lỗi cache
  `e_cache(i,lag,k_last) = hypot(|h(t_i)−h(t_anchor)|, e_act(anchor,k_last))`:
  trôi vận tốc cộng lỗi cắt vòng của chính anchor, trực giao theo cấu trúc.
- **Lỗi thật đầu-cuối** truyền qua động lực học lỗi tuyến tính hoá
  `δ ← (1−L·dt)δ + dt·(v_áp_dụng − v*)`, nên surrogate và cận Proposition 1
  kiểm chứng được so với đại lượng chúng chặn.
- **DP Pareto chính xác** theo trạng thái Markov `(skip run, k_last)` như
  công thức truy hồi của bài báo, nhưng mỗi trạng thái giữ frontier
  (chi phí, lỗi) thay vì trục ngân sách lượng tử hoá — một lần giải cho
  mọi ngân sách. Có biến thể lượng tử hoá `c(K_max) = q` kiểu bài báo
  (q = 100), exhaustive search cho `T` nhỏ, và baseline uniform
  skip/loop, lưới analytic theo mật độ độ nhạy, threshold caching kiểu
  TeaCache, greedy chèn anchor, online early-exit có chi phí probe.
- Profile nhiễu theo prompt (hệ số lognormal cấp prompt + cấp bước, trung
  bình `M` prompt), dịch phân phối profile→deploy, tái sử dụng residual
  ẩn, cache ngoại suy Taylor, và `c_fix` hiệu dụng theo batch size.

## Phát hiện chính (benchmark 16 bảng, ~2,5 phút)

- **DP chính xác thật, và chế độ vận hành khớp bài báo.** DP khớp
  exhaustive enumeration tới 0,00e+00 ở mọi ngân sách thử (`T = 12`).
  Gain của joint so với step-only (`{0,4}`) theo `c_fix` × ngân sách:
  `c_fix = 0` cho +17,8%/+9,6%/+0,4% tại ρ = 6%/10%/15%; `c_fix = 0,376`
  (Looped-DiT) cho +5,6%/+0,6%/0%; `c_fix = 0,638` (Surjo-Image) cho 0%
  mọi ngân sách thử — mixed-depth chỉ sống ở ngân sách chặt và overhead
  thấp, đúng ranh giới bài báo vẽ (họ đo +3,4% tại (0,38; 6%) và tới
  +11,4% tại `c_fix = 0`). Ở ρ ≥ 15% lịch tối ưu của đồ chơi là step-only
  thuần: mọi anchor đều `k = 4`.
- **Bỏ bước rẻ hơn cắt vòng theo mỗi đơn vị độ trễ tiết kiệm, nhất là ở
  hai đầu.** Giữa quỹ đạo (t = 0,5): skip lag 1/3/6 lỗi 0,019/0,057/0,112
  tiết kiệm 100% chi phí bước, trong khi cắt xuống k = 3/2/1 lỗi
  0,030/0,041/0,091 mà chỉ tiết kiệm 16%/31%/47% (lỗi trên đơn vị tiết
  kiệm 0,19/0,13/0,19). Ở t = 0,02 tỉ số đó là 1,04/0,73/1,06 so với skip
  lag-1 lỗi 0,085 — cắt vòng ở đầu quỹ đạo đắt gấp ~10× bỏ bước theo
  cùng thước đo (bài báo đo 5–15× trên cao nguyên).
- **Lịch DP đặt anchor không đều một cách có cấu trúc.** Tại ρ = 10%:
  anchor ở bước 0, 3, 7, 14 (đầy độ sâu, dày ở đầu), 35/43/50/56
  (k = 3/2/2/2 ở giữa — chỗ duy nhất mixed-depth xuất hiện), 63, 72, rồi
  khoảng skip 24 bước và anchor cuối ở 97. Gỡ anchor đầu (bước 3) làm
  surrogate 4,662 → 5,692, gỡ anchor cuối → 5,201, gỡ một anchor giữa
  k = 2 → 5,385 nhưng chỉ tiết kiệm 0,69 chi phí so với 1,0 của anchor
  đầu/cuối. Uniform skip tệ gấp 1,7–2,0× DP, lưới analytic 1,4×,
  threshold caching 1,16–1,64×, greedy chèn anchor 1,05–1,07× (surrogate,
  ρ = 6–40%); loop-only không khả thi dưới ρ ≈ 53% và ở ρ = 25% (nếu ép
  được) tệ hơn joint ~10×.
- **Surrogate là proxy tốt nhưng không phải mục tiêu thật.** Tương quan
  hạng Spearman(surrogate, lỗi thật) = 0,877 trên 300 lịch ngẫu nhiên;
  cận Proposition 1 lỏng đúng 3,0× ở cả ρ = 10% và 25%. Lịch tối ưu
  surrogate tại `T = 12` đạt regret lỗi thật 0% ở ρ = 25% nhưng 12,1% ở
  ρ = 40% so với exhaustive tối ưu theo lỗi thật — DP tối ưu đúng bài
  toán nó được giao, sai lệch nằm ở surrogate. Trọng số α đều thắng
  α = s_t (lỗi thật 0,0280 so 0,0347 tại ρ = 10%; 0,0087 so 0,0172 tại
  ρ = 25%), thắng cả trọng số Lipschitz của cận (0,0323/0,0097) và trọng
  số theo độ nhạy (0,0321/0,0097) — khớp lựa chọn α = 1 của bài báo, và
  cho thấy trọng số "đúng lý thuyết" của cận không phải trọng số tốt cho
  lỗi thật.
- **12 prompt là đủ, nhưng vì lý do cấu trúc.** Chia phương sai log lỗi
  cache: timestep 96,0%, prompt 1,2%, tương tác 2,8% (bài báo: 92,75% /
  2,57%). Lịch từ profile M = 1/3/12/48 prompt cho surrogate thật vượt
  oracle 4,6%/4,2%/0,5%/0,3% tại ρ = 10% — một prompt đã gần đủ, 12
  prompt chạm sàn. Chi phí profile (12 lượt đầy đủ) hoà vốn sau
  12,8–20 ảnh tuỳ ρ. Nhưng chuyển giao **mong manh theo hình dạng, bền
  theo thang đo**: profile trên mô hình gốc rồi deploy khi `act_scale`
  ×1,5 (kiểu đổi CFG) chỉ vượt 7,6%, trôi vận tốc ×1,5 vượt 1,2%, trong
  khi độ cong đầu quỹ đạo hẹp đi một nửa (`tau` ×0,5) vượt 46,9% và độ
  cong giữa ×2 vượt 40,5% — anchor đặt theo hình dạng cũ sai chỗ. Tuyên
  bố chuyển giao zero-shot của bài báo do đó phụ thuộc vào việc hình dạng
  profile không đổi giữa các benchmark, không chỉ thang lỗi.
- **Gain không lồi làm greedy kẹt, đúng như bài báo cảnh báo — nhưng mức
  kẹt vừa phải.** Loop-only greedy nâng một vòng mỗi lần vượt DP 2,2% tại
  ρ = 60% và 0,4% tại ρ = 75% với gain không lồi, và 0,0% với gain lồi
  cùng thang. Greedy chèn anchor (xét mọi độ sâu đích) vượt joint DP
  5–7% surrogate; nếu chỉ xét nâng từng vòng một, greedy còn kẹt cứng vì
  chèn anchor nông có thể làm surrogate *tệ đi* (lỗi cắt vòng của anchor
  đi vào mọi bước skip sau nó).
- **`R_max` và lượng tử hoá: một cái cắn, một cái không.** `R_max = 35`
  của bài báo không ràng buộc trong đồ chơi (bằng `R_max = 99` mọi ngân
  sách; skip run dài nhất lịch tối ưu dùng là 28 tại ρ = 6%), nhưng
  `R_max = 12` đã làm lỗi tăng 39% tại ρ = 6% và 16% tại ρ = 10%, còn
  `R_max ≤ 6` làm ngân sách ρ = 6% bất khả thi. Lượng tử hoá chi phí
  q = 100/20/10 cho lịch y hệt DP chính xác; q = 5 mới mất mixed-depth
  (4,689 thay 4,662 tại ρ = 10%) — độ phân giải 1% của bài báo thừa an
  toàn, và frontier Pareto bỏ qua được lượng tử hoá hoàn toàn.
- **Online early-exit thua vì cấu trúc, không chỉ vì probe.** Mọi bước
  đều phải chạy nên sàn chi phí là `T·c(1)` = 53,2 (58,2 với probe
  0,05/bước): ngân sách ρ = 25% không thể chạm tới dù tol lỏng vô hạn.
  Tại chi phí 74,9, online exit cho surrogate 4,11 (probe 0) tới 7,38
  (probe 0,10/bước) trong khi DP tĩnh cùng chi phí cho 0,084 — chênh
  ~50–90×, phần lớn vì không được bỏ bước chứ không phải vì probe. Đây
  là dạng cực đoan của kết quả DynamicExit trong bài báo (71,7–106,4% độ
  trễ đầy đủ).
- **Trong `K_train`, k = 2 là cần cẩu, k = 1 vô dụng, k = 3 marginal.**
  Tại ρ = 6%: `{0,4}` cho 8,065, thêm k = 1 không đổi (8,065 — DP không
  bao giờ chọn), thêm k = 2 cho 8,034, `{0,1,2,4}` cho 7,609 (toàn bộ
  gain mixed-depth), thêm k = 3 chỉ cải thiện ở ρ = 10% (4,689 → 4,662).
  Checkpoint chỉ train `{1,4}` sẽ mất gần hết lợi ích mixed-depth trong
  đồ chơi này.
- **Cơ chế tái sử dụng mạnh hơn đổi cả chế độ.** Residual ẩn (lỗi cắt
  vòng /3, mức bài báo đo 2,7–3,6×) hạ surrogate ρ = 6% từ 7,609 xuống
  6,241 và tăng số anchor mixed-depth 3 → 8 (ρ = 10%: 4 → 11) — cắt vòng
  rẻ đi thì mixed-depth sống lại ở ngân sách rộng hơn. Cache ngoại suy
  Taylor còn mạnh hơn nhiều trong đồ chơi (surrogate ρ = 10%: 1,057 so
  4,662; lỗi thật 0,0005 so 0,0280, sai phân hữu hạn 0,0013) và lịch tối
  ưu quay về step-only thuần — nhưng con số này thổi phồng: trường vận
  tốc đồ chơi trơn một chiều nên ngoại suy gần như chính xác, khác
  TaylorSeer trên mô hình thật. Hướng đáng tin là: khung DP hấp thụ được
  bất kỳ bảng lỗi cache nào, và cache càng mạnh thì vòng lặp càng ít
  việc.
- **Batch size dịch ranh giới chế độ.** Nếu overhead cố định là chi phí
  launch không theo batch, `c_fix` hiệu dụng giảm 0,376 (bs = 1) →
  0,131/0,070/0,018 (bs = 4/8/32): lịch profile ở bs = 1 dùng thiếu ngân
  sách khi deploy bs lớn (chi phí 9,28–9,48 so ngân sách 10) và giải lại
  theo `c_fix` hiệu dụng cải thiện lỗi ~6% với mixed-depth 4 → 7 anchor.
  Một bảng tra tĩnh cho mọi batch size do đó để lại ~6% trên bàn trong mô
  hình này — profile theo batch là rẻ vì DP giải lại trong ~2 giây
  (`T = 100`, frontier 253 điểm; `T = 200` mất 9,7 giây, frontier 366).

## Chạy

```bash
python3 -m unittest discover -s tests   # 26 test
python3 benchmarks/bench_optloop.py     # 16 bảng, ~2,5 phút
```

Python thuần, không phụ thuộc ngoài.

## English summary

Toy simulation of OptLoop (arXiv:2612.28420): joint step-skipping
(velocity reuse) and loop-depth allocation for looped diffusion
transformers via an exact Markov DP over profiled truncation/cache error
tables. Findings: the Pareto-frontier DP matches exhaustive search
exactly, and the operating regimes reproduce the paper's boundary —
mixed loop depths gain +17.8% over step-only at (c_fix=0, rho=6%),
+5.6% at (0.376, 6%), and 0% at moderate budgets or c_fix=0.638, where
pure step-skipping is optimal. Skipping beats truncation per unit saved
latency everywhere, by ~10x at the trajectory endpoints. The additive
surrogate ranks schedules well (Spearman 0.877 vs true final error) but
its optimum carries up to 12.1% true-objective regret at small T; the
Proposition 1 bound is a uniform 3.0x loose; uniform step weights beat
both s_t and Lipschitz weights on true error. Profiling saturates by 12
prompts (0.5% excess) because timestep structure dominates prompt
identity (96% vs 1.2% of log-error variance), and profiling breaks even
after ~13-20 images — but transfer is fragile to profile *shape* shifts
(+47% excess when endpoint curvature narrows 2x) while robust to scale
shifts (CFG-like x1.5: +7.6%). Non-convex loop gains stall one-loop
greedy by 2.2% (0% under convex gains); R_max=35 never binds but
R_max=12 costs +39% at rho=6%; cost quantisation is harmless down to
q=10. Online early exit cannot reach tight budgets at all (floor cost
53-58% of full) and trails static DP ~50-90x at matched cost, mostly
because it cannot skip. Within K_train, k=2 carries the mixed-depth
gain, k=1 is never chosen, k=3 is marginal. Stronger reuse (hidden
residuals, Taylor extrapolation) revives or replaces mixed depth, and
batch-size-driven c_fix shrinkage leaves ~6% on the table for a single
static schedule. Pure Python, 26 tests, 16 benchmark tables.
