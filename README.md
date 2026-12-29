# rlunscramble-lab

Kiểm chứng số học chính xác các con số headline của arXiv:2612.45376
*RL Can Be Unscrambled: LLM Checkpoints Show What Was Really Rewarded*
(Ely Sheikh; nộp 28/12/2026).

**Phạm vi trung thực:** chỉ đọc abstract (qua bản tái đăng kèm ID vì trang
abs chính thức chưa vào chỉ mục tìm kiếm), không tái lập thí nghiệm gốc.
Abstract báo cáo: bốn model 30B huấn luyện trên cùng một log khai 12
penalty nhưng thực áp tất cả/không/half — weights đọc đúng 48/48 claim,
log không phân biệt được; kiểm tra giữ trên 8B math full fine-tuning qua
AdamW, Hybrid Muon, averaged checkpoints, PPO, vỡ khi Pure Muon cập nhật
trực tiếp output matrix; public runs weights lộ cả 479 hidden steps, đọc
mù nêu đúng response được thưởng ở 94% cặp; sealed test trên run 120B
chưa mở: weights (khi được chỉ chỗ) lộ 194/200 log giả, text judge tinh
chỉnh sau lộ 192, digest một-bit 25 kB giữ weights riêng tư vẫn lộ 193;
không gợi ý thì tìm kiếm 120B thất bại, nhưng 12 online runs một LLM khác
đọc residual nêu đúng 3/6 rule ẩn, không báo động giả trên run sạch; với
LoRA missing steps không lộ nhưng reward thì có. Abstract không nêu: mẫu
số cặp 94%, số run chứa 479 hidden steps, mẫu số run sạch cho "không báo
động giả", phân phối điều kiện của model thứ tư.

## Phát hiện chính

1. **Census + điểm của chính log:** 4 × 12 = 48 claim. Ba điều kiện
   tất cả/không/half trên bốn model ⟹ tổng penalty thực áp ∈ {18, 24, 30},
   nên log khai "áp tất cả" chỉ đúng 3/8, 1/2 hoặc 5/8 claim — weights
   48/48 thắng log ngay cả ở trường hợp log may nhất. Đoán xu từng claim
   đúng hết là 2⁻⁴⁸; đoán điều kiện trong 3 lựa chọn cho 4 model là 1/81.
2. **"Đúng hết" chứng nhận bao nhiêu tuỳ đơn vị độc lập:** 0 lỗi/48 claim
   cho cận trên lỗi 95% là 6,05% nếu claim độc lập, nhưng cụm theo 4
   model thì cận là 52,7% — cần 29 model hoàn hảo để chứng nhận lỗi
   <10%, 59 model cho <5%. Tương tự 479/479 hidden steps cho cận bỏ sót
   0,62% ngây thơ, nhưng abstract không nêu số run chứa chúng.
3. **94% cặp đọc mù:** lỗi 6% co 25/3 ≈ 8,33× so với đoán 50%, odds ratio
   47/3 ≈ 15,67. Mẫu số không nêu; 94% làm tròn khả thi từ n=16
   (15/16 = 93,75%), và z so với 50% đã là 6,22 ngay ở n=50 đồ chơi —
   hướng quyết định được, độ chính xác thì không.
4. **194 vs 192 vs 193 trên 200 không xếp hạng được:** 97,0 / 96,0 /
   96,5%. Từ hai biên weights–judge, cặp bất đồng ∈ [2, 14] và McNemar
   p ∈ [0,50; 0,79] ở mọi chồng lấp khả thi — chênh 2 log không có ý
   nghĩa thống kê từ abstract, kể cả khi text judge được tinh chỉnh sau.
5. **Digest 25 kB:** 125 byte (1.000 bit) cho mỗi log trong 200 log; nén
   600.000× so với weights 120B một-bit, 9.600.000× so với FP16, chỉ
   mất 1 log so với weights đầy đủ và hơn text judge 1 log — trong
   chênh lệch không ý nghĩa ở mục 4.
6. **3/6 rule + không báo động giả:** recall 1/2, Wilson 95%
   [18,8; 81,2]% — rất rộng. "Không báo động giả" trên mẫu số run sạch
   không nêu (≤12): trường hợp tốt nhất n=12 cận trên tỉ lệ báo động giả
   vẫn 22,1%, nếu chỉ 6 run sạch thì 39,3%.
7. **Phụ thuộc gợi ý:** có gợi ý lộ 194/200, không gợi ý tìm kiếm thất
   bại (không con số). Đồ chơi: gợi ý thu ứng viên từ V từ xuống 1,
   tức log₂V bit thông tin định vị (V=10⁴ ⟹ ~13,3 bit) — kết quả
   headline là kết quả có gợi ý, không phải quét mù.

## Chạy

```bash
python3 -m unittest discover -s tests -v
python3 benchmarks/run_benchmarks.py
```

Thư viện chuẩn thuần, số học `Fraction` chính xác ở mọi chỗ đầu vào là số
nguyên/phần trăm.

*English summary: exact-arithmetic audit of the headline numbers in
arXiv:2612.45376 (abstract only): the log itself scores at most 5/8 of
the 48 claims the weights read perfectly; 48/48 certifies a 6.05% error
bound per claim but only 52.7% clustered by the 4 models; 194 vs 192 vs
193 of 200 sealed logs is not a significant ranking (McNemar p in
[0.50, 0.79]); the 25 kB digest is 125 bytes per log, a 600,000x
compression of 1-bit 120B weights; 3/6 rules has a Wilson interval of
[18.8, 81.2]% and zero false alarms on at most 12 clean runs still
allows a 22.1% false-alarm rate.*
