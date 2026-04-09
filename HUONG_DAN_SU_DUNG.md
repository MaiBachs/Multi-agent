# Hướng Dẫn Sử Dụng: Mạng Lưới Multi-Agent Local

Đây là tài liệu hướng dẫn sử dụng nhanh dành cho hệ thống Multi-Agent Local mà bạn vừa cấu hình.

## 1. Yêu cầu hệ thống
- Môi trường đã được cài đặt thông qua `requirements.txt`.
- Đã cấu hình khoá API. Hệ thống hiện đang phân phối tác vụ thông qua **OpenRouter**, trong tệp `.env` cần có:
```bash
OPENROUTER_API_KEY=sk-or-...
```

## 2. Tổ chức của các Đặc Vụ (Agents)
Hệ thống tích hợp 5 đặc vụ chính hoạt động theo cơ chế chuyên biệt hoá:
1. **Planner Agent:** Lên lịch và phân tích bài toán (chia nhỏ task).
2. **Summarizer Agent:** Tóm tắt, rút gọn các đoạn văn bản dài.
3. **Extractor Agent:** Trích xuất các Action item, cấu trúc hoá dạng JSON từ nội dung rời rạc.
4. **Memory Agent:** Cập nhật vùng nhớ và phân tích ngữ cảnh của cuộc trò chuyện trong Knowledge Base.
5. **Merger Agent:** Tổ hợp tất cả các kết quả rời rạc từ các Agent khác thành một Output hoàn chỉnh để trả về cho người dùng.

## 3. Cách chạy Hệ Thống (Mặc định)

Chỉ cần gõ lệnh sau để khởi động với Task mẫu:
```bash
python main.py
```
Hệ thống sẽ:
1. `Summoner Agent` nhận yêu cầu.
2. Điều hướng `Planner Agent` mổ xẻ yêu cầu thành các sub-task.
3. Kích hoạt `Summarizer` và `Extractor` chạy song song (Parallel execution) để tiết kiệm thời gian.
4. Gom kết quả in ra màn hình ở dạng log JSON terrminal.

## 4. Chạy Task Tùy Chỉnh

Để hệ thống xử lý công việc của riêng bạn, truyền tham số `--task`:
```bash
python main.py --task "Phân tích doanh thu của Apple trong quý 3 năm 2023 và đưa ra 3 kết luận chính."
```

Nếu bạn **chỉ muốn gọi trực tiếp** không cần lên kế hoạch (Skip Planning), thêm `--skip-planning`:
```bash
python main.py --task "Tóm tắt đoạn văn bản này..." --skip-planning
```

## 5. Chuyển Đổi Mô Hình (Local & Cloud)

Mọi thay đổi về cấu hình LLM đều diễn ra trong file `config/config.yaml`.
Hiện tại, hệ thống hỗ trợ 3 tùy chọn nằm trong mục `llm.provider`:
- `openrouter`: Gọi qua OpenRouter, sử dụng model `google/gemini-2.0-flash-lite-preview-02-05:free` (miễn phí) hoặc các mô hình khác tuỳ chọn (Claude, O1, Llama3...).
- `ollama`: Kéo Llama3.2/Deepseek về rambo local mà không tốn tiền mạng. Cần cài đặt Ollama app trước.
- `gemini`: Trực tiếp qua Google. (Tuy nhiên tài khoản hiện tại quota=0 nên tạm tắt).

Để thiết lập:
1. Vào `config/config.yaml`.
2. Thay đổi `provider: openrouter`.
3. Lưu lại và chạy `main.py`. Mọi thay đổi áp dụng tức thời.

Chúc bạn có một trải nghiệm coding vui vẻ!
