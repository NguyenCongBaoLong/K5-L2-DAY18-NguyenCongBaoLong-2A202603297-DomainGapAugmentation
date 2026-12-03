# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính.

Mã số: 2A202603297
Link fork GitHub: https://github.com/NguyenCongBaoLong/K5-L2-DAY18-NguyenCongBaoLong-2A202603297-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Máy cá nhân Windows 11 · GPU NVIDIA GeForce RTX 3050 Laptop (4 GB VRAM, CUDA)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Kết quả chạy lệnh `python scripts/lab.py labels` sau khi rà soát thủ công từng ảnh như sau:
- Tập `test_real` (24 ảnh): còn **105 `car`, 23 `person`**; so với nhãn gán sẵn của YOLO26x: **giữ nguyên 82, chỉnh 37, thêm 9, xóa 24**.
- Tập `real_train` (30 ảnh): còn **141 `car`, 16 `person`**; so với nhãn gán sẵn: **giữ nguyên 131, chỉnh 14, thêm 12, xóa 32**.

Các lỗi hệ thống phổ biến của nhãn tự động YOLO26x gồm bốn nhóm chính:
1. **Nhận nhầm nắp capo xe gắn camera hành trình (ego-vehicle hood)** ở sát mép dưới khung hình (`y ≈ 268–300`) thành `car` (xuất hiện ở rất nhiều ảnh như `r019.jpg`, `r030.jpg`, `r045.jpg`, `r047.jpg`, `r058.jpg`, `r068.jpg`, nhiều ảnh còn bị sinh 2 box chồng nhau trên cùng nắp capo).
2. **Vi phạm quy tắc loại trừ của bài lab**: gán người đang đạp xe hoặc đi mô-tô thành `person` (`r011.jpg` có hai người đi xe đạp vàng bên phải, `r012.jpg`, `r018.jpg`, `r025.jpg`, `r029.jpg`, `r031.jpg`, `r033.jpg`, `r034.jpg`); ở `r028.jpg` góc trái model vừa gán người lái mô-tô là `person` vừa gán thân chiếc mô-tô thể thao là `car`; ở `r045.jpg` gán nhầm chiếc xe buýt vàng thành `car`; ở `r031.jpg` gán biển hiệu đá xanh bên lề phải là `car` và ở `r014.jpg` gán vật trang trí tròn trước hàng rào là `person`.
3. **Bỏ sót vật thể bị làm mờ bảo mật hoặc ở xa**: do ảnh Udacity dùng khối chữ nhật xám che khuôn mặt người đi bộ, YOLO26x bỏ sót tới 3/4 người đang băng qua vạch kẻ đường ở `r058.jpg`, hoặc chỉ đóng khung từ cổ trở xuống như ở `r024.jpg`, `r025.jpg`, `r026.jpg`; đồng thời bỏ sót người đi bộ nhỏ trên vỉa hè (`r011.jpg`, `r015.jpg`, `r068.jpg`) và xe nhỏ/bị khuất một phần ở xa (`r011.jpg`, `r029.jpg`, `r031.jpg`, `r034.jpg`, `r053.jpg`, `r056.jpg`).
4. **Khung bao trùng lặp hoặc ôm cả vùng bị che khuất**: điển hình ở `r015.jpg` (xe xám sẫm bị xe trắng tiền cảnh che một phần nhưng box gốc vươn sâu sang phần thân xe trắng) và `r028.jpg`, `r032.jpg` (hai box chồng lên cùng một chiếc SUV).

**Trường hợp khó quyết định**: Ở `r020.jpg` (`x = 348..365`), người bên phải đứng chờ ngay cột đèn giao thông và giơ tay bấm nút xin qua đường nhưng dưới chân có đặt trên một tấm ván trượt nhỏ (skateboard). Đối chiếu quy tắc chỉ loại người đi xe đạp hoặc xe máy, trạng thái cơ thể và hình thái thị giác của đối tượng hoàn toàn là người đứng chờ sang đường trên vỉa hè nên tôi quyết định giữ nhãn `person`. Một ca cân nhắc khác là các người đi bộ bị khối xám che kín đầu ở `r024.jpg` và `r058.jpg`: tôi thống nhất kéo cạnh trên `ytl` bao trùm luôn vùng đầu bị làm mờ để tỷ lệ khung hình toàn thân khớp tự nhiên với nhãn người đi bộ đầy đủ đầu-chân từ CARLA.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 64.3

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 44.9 | 63.3 | 26.5 | 80.8 |
| synth_only | 32.7 | 43.5 | 21.9 | 97.0 |

Trên bảng đối chiếu, `synth_only` đạt gần như tuyệt đối trên tập kiểm tra cùng miền mô phỏng (`AP50 synth = 97.0`) nhưng sụt giảm tới **64.3 điểm AP50** khi đánh giá trên `test_real` (`AP50 thật = 32.7`, `Recall` chỉ đạt `28.1%`, dù `Precision` cao `81.8%`). Ngược lại, `real_only` chỉ học từ 30 ảnh thật đã đạt `44.9` AP50 chung nhưng bị lệch lớp nghiêm trọng: `car` đạt `63.3` trong khi `person` chỉ đạt `26.5` vì toàn bộ `real_train` chỉ có vỏn vẹn 16 mẫu `person` so với 141 mẫu `car`.

Quan sát `results/synth_only_misses.jpg`, mô hình `synth_only` bỏ sót nặng nề trên các ảnh như `r028.jpg` (bỏ sót toàn bộ 3 người đi bộ, xe SUV trắng lớn sát tiền cảnh bên phải và dãy xe đỗ nối đuôi góc trái), `r011.jpg` (bỏ sót cả xe tải thùng Penske lẫn toàn bộ nhóm người đi bộ và ô tô ở ngã tư), `r015.jpg`, `r020.jpg`, `r032.jpg` và `r026.jpg` (chỉ bắt được 1 người lớn nhất bên phải, bỏ sót 4 người đi bộ còn lại trong vùng bóng râm). Nguyên nhân cốt lõi đến từ các khác biệt miền (domain gap) rõ rệt giữa ảnh thật và ảnh CARLA:
1. **Phân bố quy mô, mật độ và che khuất (layout/scale shift)**: Ảnh CARLA hầu hết chỉ chứa 1 người đi bộ cỡ vừa-lớn đứng tách biệt và 0–1 ô tô, trong khi ảnh đường thật (`r028.jpg`, `r015.jpg`, `r020.jpg`) có hàng chục xe đỗ sát nhau che khuất chồng chéo cùng nhiều vật thể nhỏ (`12×12` đến `25×18` pixel) nằm sát đường chân trời.
2. **Ánh sáng, kết cấu cảm biến và nhiễu cảnh mô phỏng**: Ảnh thật có dải tương phản gắt (bầu trời chói sáng ngược nắng đi kèm bóng cây tối sẫm ở `r026.jpg`, `r032.jpg`), nhiễu nén JPEG và ô xám che mặt/biển số; trái lại, ảnh CARLA có bề mặt 3D nhẵn, hơn một nửa số khung hình bị một chiếc xe buýt trắng-xanh đỗ chắn ngang giữa đường và nhiều cảnh đêm/mưa/sương mù không xuất hiện trong tập ảnh thật ban ngày.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Trước khi trộn dữ liệu, tôi rà soát toàn bộ 448 ảnh CARLA cùng `data/synth.csv` và phát hiện hai đặc điểm quan trọng: (1) mọi ảnh synthetic đều có ít nhất 1 `person` (nguồn bù đắp lý tưởng cho sự thiếu hụt 16 mẫu `person` của `real_train`), nhưng (2) có tới **251/448 ảnh** bị chiếc xe buýt trắng-xanh của CARLA đỗ chắn ngang chính giữa khung hình (khiến nhiều box xe phía sau chỉ lộ dải bánh xe cao 4–7 px dưới gầm xe buýt như `m021`, `m045`, `train-s-01-0013`) hoặc bị lỗi gán nhãn nắp capo xe gắn camera (`mix-s-04-0023`, `train-s-03-0054`, `val-s-01-0001`). Tôi xuất danh sách 251 ảnh này vào `experiments/synth_exclude.txt` (giữ lại **197 ảnh đường thoáng sạch** trải đều cả ngày, đêm, mưa, sương) và lập thêm `experiments/synth_glitches.txt` (chỉ loại 17 ảnh lỗi hình học box cực đoan) để kiểm chứng từng bước:

1. **`exp1_mix_raw90` (30 thật + 90 synth ngẫu nhiên chưa lọc, không aug, 400 bước, `imgsz=480`, `freeze=10`)**:
   - *Giả thuyết*: Bổ sung 90 ảnh mô phỏng giàu mẫu `person` sẽ giúp cải thiện AP50 lớp `person` so với `real_only`.
   - *Kết quả*: AP50 thật tăng mạnh từ `44.9` lên **52.3** (`car` `70.3`, `person` `34.3`, `Precision` đạt `80.2%`).
   - *Quyết định*: Trộn thêm synthetic thực sự hiệu quả; bước tiếp theo kiểm tra việc lọc sạch ảnh mô phỏng và giới hạn điều kiện ban ngày.

2. **`exp2_mix_curated90` (đổi duy nhất cách lọc synth: dùng `synth_exclude.txt` + chỉ lấy ban ngày `night=0`, giữ `count=90`)**:
   - *Giả thuyết*: Loại bỏ xe buýt chắn ngang và chỉ giữ ảnh ban ngày giống tập thật sẽ tiếp tục nâng AP50.
   - *Kết quả*: AP50 thật giảm về **45.3** (`car` `67.8`, `person` tụt xuống `22.8`). Phân tích nguyên nhân cho thấy tập `test_real` có nhiều người đi bộ đứng dưới bóng râm tối (`r026.jpg`, `r028.jpg`, `r032.jpg`); việc gạt bỏ toàn bộ ảnh `night=1` khiến mô hình mất đi các mẫu người độ tương phản thấp, đồng thời mất cả các cảnh xe buýt trắng đóng vai trò mẫu âm khó (hard negative) giúp giảm báo nhầm.
   - *Quyết định*: Kiểm tra tác động của lượng ảnh synthetic khi giảm một nửa số mẫu mô phỏng ở lượt 3, và ở các lượt sau khi dùng `synth_exclude.txt` sẽ **không** lọc bỏ `night=1`.

3. **`exp3_mix_curated45` (đổi một yếu tố từ `exp2`: giảm `synth.count` từ `90` xuống `45`)**:
   - *Giả thuyết*: Giảm lượng synthetic từ 90 xuống 45 giúp nâng tỷ trọng ảnh thật từ 25% lên 40%, hạn chế sự lấn át của miền mô phỏng.
   - *Kết quả*: AP50 thật phục hồi từ `45.3` lên **48.1** (`person` tăng từ `22.8` lên `29.8`), xác nhận tỷ lệ cân bằng giữa ảnh thật và ảnh mô phỏng đóng vai trò rất quan trọng.
   - *Quyết định*: Quay lại nền `30+90` của `exp1` để đo riêng tác động của augmentation đơn giản.

4. **`exp4_simple_aug` (đổi một yếu tố từ `exp1`: bật riêng augmentation đơn giản `fliplr=0.5`, `hsv_h=0.015`, `hsv_s=0.5`, `hsv_v=0.35`, `translate=0.1`, `scale=0.4`)**:
   - *Giả thuyết*: Biến đổi màu sắc/độ sáng HSV kết hợp co giãn tỷ lệ (`scale=0.4`) và lật ngang sẽ thu hẹp khoảng cách ánh sáng và kích thước vật thể giữa hai miền.
   - *Kết quả*: AP50 thật vọt lên **56.5** (+4.2 so với `exp1`, +11.6 so với `real_only`; `car` đạt `73.3`, `person` đạt `39.7`, `Recall` tăng từ `53.9%` lên `60.9%`). Kiểm tra `results/exp4_simple_aug_batch.jpg` (ví dụ ô `r051.jpg`, `r056.jpg`, `r067.jpg`, `train-s-03-0025.jpg`), các khung bao bám khít chính xác sau phép lật và co giãn, vật thể nhỏ vẫn rõ nét.
   - *Quyết định*: Thử thêm augmentation nâng cao offline (đổi phong cách FDA và dán vật thể nhỏ).

5. **`exp5_adv_offline` (bật `offline`: `copies=1`, `apply_to="synth"`, `style="fda"`, `paste_car=3`, `paste_person=3`, loại 17 ảnh lỗi bằng `synth_glitches.txt`)**:
   - *Giả thuyết*: Chuyển phổ tần số thấp từ ảnh thật sang ảnh synth bằng FDA kết hợp dán thêm xe/người cỡ nhỏ sẽ tăng tiếp khả năng bắt vật nhỏ.
   - *Kết quả*: AP50 thật giảm xuống **50.8** (`person` còn `30.2`). Khi soát kỹ `results/exp5_adv_offline_augmented.jpg`, tôi phát hiện hai lỗi trực quan rất rõ: (a) áp FDA từ ảnh thật ban ngày sang ảnh CARLA ban đêm (hàng 3 bên phải) tạo quầng lóa trắng-hồng phi thực tế dưới mặt đường; (b) dán vật thể theo chân trời cố định `y = 148` lên các ảnh chưa lọc xe buýt (hàng 1 và hàng 3 bên phải) khiến ô tô nhỏ bị dán lơ lửng ngay trên thân xe buýt trắng! Thêm vào đó, tạo 90 bản sao synth làm tỷ lệ ảnh thật bị pha loãng chỉ còn `30/210 = 14.3%`.
   - *Quyết định*: Bỏ FDA trên ảnh đêm, dùng `synth_exclude.txt` (giữ đủ cả ngày lẫn đêm trong 197 ảnh đường thoáng không có xe buýt), lặp ảnh thật `real=3` để cân bằng 90 thật : 90 synth, bật `mosaic` và tăng độ phân giải `imgsz=640`.

6. **`exp6_adv_mosaic_bal` (`real=3` tức 90 lượt ảnh thật + 90 ảnh synth sạch từ `synth_exclude.txt` gồm cả ngày và đêm, bật `mosaic=0.6`, `imgsz=640`, `freeze=4`, `iterations=800`)**:
   - *Giả thuyết*: Cân bằng miền 50/50, ghép ảnh `mosaic` giữa hai miền và nâng `imgsz=640` cùng mở khóa tầng backbone giữa (`freeze=4`) sẽ tăng recall cho vật thể nhỏ.
   - *Kết quả*: `Recall` tăng lên **64.1%** và `person` lên **40.9**, nhưng `car` giảm nhẹ xuống `69.9` (AP50 chung đạt **55.4**). Trên `results/exp6_adv_mosaic_bal_batch.jpg`, các mảnh ghép 4 ảnh giữa đường phố thật (`r060.jpg`, `r069.jpg`) và CARLA (`train-s-03-0051.jpg`) có box chuẩn xác, nhưng thiếu sự đa dạng mẫu `person` ngay trên nền đường thật.
   - *Quyết định*: Giữ cấu hình `exp6` và chuyển phép dán vật thể nhỏ (`paste_person=3`, `paste_car=2`, `copies=2`) sang áp dụng trực tiếp lên **ảnh đường thật** (`apply_to="real"`).

7. **`exp7_adv_paste_real640` (từ `exp6`, bật `offline` dán `paste_person=3`, `paste_car=2`, `brightness=0.15`, `contrast=0.15` với `copies=2` trên `apply_to="real"`, `iterations=1000`)**:
   - *Giả thuyết*: Dán vật thể cắt sẵn từ simulator lên chính nền đường thật (nơi luôn có đường chân trời thoáng quanh `y = 148`) sẽ giải quyết triệt để cơn khát mẫu `person` trên nền thật mà không gặp lỗi dán đè lên xe buýt.
   - *Kết quả*: AP50 thật bứt phá lên **62.5** (`car` `74.5`, `person` nhảy vọt lên **50.5**, `Recall` đạt `66.4%`). Soát `results/exp7_adv_paste_real640_augmented.jpg`, người đi bộ và ô tô nhỏ được dán lên lề đường và vạch sang đường của ảnh thật nhìn rất hợp phối cảnh; tuy nhiên trên `results/exp7_adv_paste_real640_batch.jpg` (ô `r061_c2.jpg`) vẫn đôi lúc xuất hiện xe nhỏ dán đè lên thân xe minivan lớn ở tiền cảnh (do điều kiện chống chồng lấp 30% trong `augment.py` tính theo diện tích box sẵn có lớn thay vì box mới nhỏ). Ngoài ra, việc mở khóa `freeze=4` có dấu hiệu làm backbone hơi khớp quá mức vào 30 cảnh nền thật và chi tiết cắt dán.
   - *Quyết định*: Thực hiện thêm một lượt đối chứng duy nhất đóng băng lại toàn bộ backbone COCO (`freeze=10` thay vì `4`) để giữ đặc trưng nền tổng quát.

8. **`exp8_paste_real640_f10` (đổi duy nhất một yếu tố từ `exp7`: đặt `freeze=10` thay vì `freeze=4`)**:
   - *Giả thuyết*: Giữ cố định 10 tầng đầu của backbone tiền huấn luyện COCO giúp bảo toàn bộ trích xuất đặc trưng cạnh/kết cấu tổng quát, tránh học vẹt viền cắt dán và nền của 30 ảnh train thật.
   - *Kết quả*: AP50 thật tăng thêm **+6.5 điểm** lên **69.0** (`car` đạt **79.7**, `person` đạt **58.2**, `Recall` **71.1%**, `Precision` **74.6%**, `AP50 synth` **99.6%**). Kiểm tra `results/exp8_paste_real640_f10_misses.jpg`, phần lớn người đi bộ và xe tầm trung ở `r015.jpg`, `r026.jpg`, `r032.jpg`, `r020.jpg` đã được phát hiện chính xác (khung xanh), chỉ còn sót vài xe rất nhỏ bị che khuất nặng ở hậu cảnh `r028.jpg`. Đây là cấu hình tốt nhất được chốt cuối cùng.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 44.9 | 63.3 | 26.5 | 58.6 | 69.4 | 80.8 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 32.7 | 43.5 | 21.9 | 28.1 | 81.8 | 97.0 |
| exp8_paste_real640_f10 | 90+90+60 | 1000 | 640 | 10 | 69.0 | 79.7 | 58.2 | 71.1 | 74.6 | 99.6 |
| exp7_adv_paste_real640 | 90+90+60 | 1000 | 640 | 4 | 62.5 | 74.5 | 50.5 | 66.4 | 71.4 | 99.5 |
| exp4_simple_aug | 30+90+0 | 400 | 480 | 10 | 56.5 | 73.3 | 39.7 | 60.9 | 72.2 | 99.8 |
| exp6_adv_mosaic_bal | 90+90+0 | 800 | 640 | 4 | 55.4 | 69.9 | 40.9 | 64.1 | 71.9 | 99.2 |
| exp1_mix_raw90 | 30+90+0 | 400 | 480 | 10 | 52.3 | 70.3 | 34.3 | 53.9 | 80.2 | 99.7 |
| exp5_adv_offline | 30+90+90 | 400 | 480 | 10 | 50.8 | 71.4 | 30.2 | 55.5 | 71.0 | 99.5 |
| exp3_mix_curated45 | 30+45+0 | 400 | 480 | 10 | 48.1 | 66.5 | 29.8 | 54.7 | 76.1 | 97.6 |
| exp2_mix_curated90 | 30+90+0 | 400 | 480 | 10 | 45.3 | 67.8 | 22.8 | 56.2 | 74.2 | 97.2 |

- **Cấu hình đã chọn**: **`exp8_paste_real640_f10`** — kết hợp lặp 3 lần tập ảnh thật (`90` lượt ảnh thật), trộn `90` ảnh CARLA đã lọc bỏ hoàn toàn xe buýt chắn ngang và lỗi khung bao (`synth_exclude.txt`, giữ đủ cả cảnh ngày và đêm), tạo thêm `60` ảnh offline bằng cách dán vật thể nhỏ (`paste_person=3`, `paste_car=2`) trực tiếp lên nền đường thật, kết hợp augmentation lúc train (`fliplr`, `HSV`, `translate`, `scale`, `mosaic=0.5`), độ phân giải `imgsz=640`, đóng băng backbone `freeze=10` trong `1000` bước huấn luyện.
- **Chênh lệch so với `real_only`**: Tăng **+24.1 điểm AP50** trên tập ảnh thật (`69.0` so với `44.9`), trong đó lớp `car` tăng **+16.4 điểm** (`63.3` → `79.7`), lớp khó `person` tăng hơn gấp đôi với **+31.7 điểm** (`26.5` → `58.2`), `Recall` tăng từ `58.6%` lên `71.1%` và `Precision` tăng từ `69.4%` lên `74.6%`, đồng thời vẫn duy trì `99.6` AP50 trên ảnh mô phỏng.
- **Giới hạn của bằng chứng khi chọn cấu hình trên cùng 24 ảnh thật**: Tập `test_real` chỉ gồm 24 khung hình (105 `car` và đặc biệt chỉ có **23 mẫu `person`**), lại được dùng lặp đi lặp lại để quan sát lỗi và chọn cấu hình tốt nhất qua 8 lượt thử nghiệm. Việc tái sử dụng cùng một tập kiểm tra nhỏ nhiều lần tạo ra thiên lệch chọn lọc (selection bias / overfitting siêu tham số ở mức tập đánh giá): chỉ cần thay đổi 2–3 dự đoán đúng/sai ở lớp `person` cũng làm AP50 dao động vài điểm, và cấu hình đạt đỉnh trên 24 ảnh này có thể hưởng lợi một phần từ phương sai ngẫu nhiên của seed hoặc đặc thù bối cảnh ngoại ô ban ngày của Udacity. Do đó, cần kiểm chứng thêm trên một tập test độc lập hoàn toàn (như tập chấm riêng của Coach) và nhiều seed khác nhau để đánh giá chính xác mức độ tổng quát hóa thực tế.
