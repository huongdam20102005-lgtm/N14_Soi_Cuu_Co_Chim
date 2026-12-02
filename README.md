# Mô phỏng Hệ sinh thái kết hợp: Sói – Cừu – Cỏ & Đàn chim (Boids)

**Nhóm 14 – Lớp 03 (Ca 10h sáng Thứ 3)**  
Dự án mô phỏng đa tác nhân (Agent-Based Modeling) sử dụng **Python** và thư viện **Mesa 3.x**, kết hợp hai tầng tương tác trên cùng bản đồ `20×20` nối vòng (`torus=True`):
- **Lưới rời rạc (`MultiGrid`):** Cỏ (`OCo`), Cừu (`Cuu`), Sói (`Soi`).
- **Không gian liên tục (`ContinuousSpace`):** Đàn chim (`ChimBoid`).

## Yêu cầu cài đặt

- Python 3.10+
- Cài đặt thư viện cần thiết:

```bash
pip install "mesa>=3" numpy matplotlib
```

## Cách chạy

```bash
python N14_Soi_Cuu_Co_Chim.py
```

## Cơ chế mô hình

- **Cỏ (`400` ô):** Ban đầu phủ xanh 50% bản đồ (~200 ô); khi bị ăn sẽ thành đất trống và cần 15 bước để mọc lại.
- **Cừu (`90` con):** Ưu tiên ăn cỏ tại chỗ; nếu không có thì tìm ô cỏ gần nhất trong bán kính 3 ô (không thấy thì đi ngẫu nhiên).
- **Sói (`12` con):** Đuổi theo Cừu gần nhất trong bán kính 5 ô (không thấy thì đi ngẫu nhiên); khi vào cùng ô với Cừu sẽ thử bắt.
- **Đàn chim (`30` con):** Bay theo 3 quy tắc Boids (tụ đàn, đồng hướng, tách nhau), kết hợp lượn nhẹ về vùng cỏ xanh và né Sói.
  - Bay qua ô đất trống đang chờ mọc lại sẽ **rút ngắn 1 bước** thời gian mọc cỏ.
  - Ở gần nơi Sói gặp Cừu ($d^2 \le 2.0$) sẽ tạo hiệu ứng báo động, giảm xác suất Sói bắt được Cừu từ `90%` xuống `55%`.

## Giao diện & Chỉ số đo

- **Điều khiển trực quan:** 3 nút bấm (`Run / Pause`, `Step (+1)`, `Reset`) và 6 thanh trượt chỉnh tham số (`Tốc độ`, `Số Cừu`, `Số Sói`, `Số Chim`, `Tầm nhìn Sói`, `Tầm nhìn Cừu`).
- **4 chỉ số thực nghiệm:**
  1. `Tỷ lệ ăn cỏ/lượt`
  2. `XS bắt khi gặp` (chung)
  3. `Có Chim báo`
  4. `Không có Chim`
