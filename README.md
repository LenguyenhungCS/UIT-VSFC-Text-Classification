# Bài Thực Hành 1: Phân Lớp Văn Bản Sử Dụng Pre-trained Word Embedding

## Thông tin chung

**Môn học**: Xử lý ngôn ngữ tự nhiên cho Khoa học dữ liệu (DS310)

**Bộ dữ liệu**: UIT-VSFC (Vietnamese Students' Feedback Corpus for Sentiment Analysis)

**Mục tiêu**: Thực hiện phân loại văn bản tiếng Việt sử dụng pre-trained word embedding

## Cấu trúc thư mục

```
.
├── bai1_sentiment_classification.ipynb    # Bài 1: Phân loại cảm xúc (sentiment-based)
├── bai2_topic_classification.ipynb        # Bài 2: Phân loại chủ đề (topic-based)
├── requirements.txt                        # Danh sách thư viện cần thiết
├── README.md                               # Hướng dẫn sử dụng
├── BTTH1.pdf                              # Đề bài thực hành
└── UIT-VSFC/                              # Thư mục chứa dữ liệu (cần tải về)
    ├── train/
    │   ├── sents.txt
    │   ├── sentiments.txt
    │   └── topics.txt
    ├── dev/
    │   ├── sents.txt
    │   ├── sentiments.txt
    │   └── topics.txt
    └── test/
        ├── sents.txt
        ├── sentiments.txt
        └── topics.txt
```

## Cài đặt

### 1. Cài đặt các thư viện cần thiết

```bash
pip install -r requirements.txt
```

### 2. Tải xuống dữ liệu UIT-VSFC

Tải dữ liệu từ nguồn chính thức và đặt vào thư mục `UIT-VSFC/`

Tham khảo: https://github.com/vietnlp/etnlp

### 3. Tải Pre-trained Word Embedding W2V_ner

Tải file `W2V_ner.vec` và đặt ở thư mục gốc của project.

Link tải: https://github.com/vietnlp/etnlp

## Nội dung bài thực hành

### Bài 1: Phân loại cảm xúc (Sentiment Classification)

**File**: `bai1_sentiment_classification.ipynb`

**Mục tiêu**: Phân loại các phản hồi của sinh viên thành 3 loại cảm xúc:
- Positive (tích cực)
- Negative (tiêu cực)
- Neutral (trung tính)

**Nội dung thực hiện**:
1. Tiền xử lý dữ liệu văn bản tiếng Việt
2. Xây dựng vocabulary và word-to-index mapping
3. Encoding và padding sequences
4. Load pre-trained word embedding (W2V_ner)
5. Xây dựng embedding matrix
6. Huấn luyện mô hình với 2 phương pháp:
   - **Static** (trainable=False): Không cập nhật embedding weights
   - **Jointly** (trainable=True): Fine-tune embedding weights
7. So sánh và đánh giá kết quả

### Bài 2: Phân loại chủ đề (Topic Classification)

**File**: `bai2_topic_classification.ipynb`

**Mục tiêu**: Phân loại các phản hồi của sinh viên theo chủ đề

**Nội dung thực hiện**:
1. Tiền xử lý dữ liệu cho bài toán topic classification
2. Xây dựng vocabulary và word-to-index mapping
3. Encoding và padding sequences
4. Load pre-trained word embedding (W2V_ner)
5. Xây dựng embedding matrix
6. Huấn luyện mô hình với 2 phương pháp:
   - **Static** (trainable=False): Không cập nhật embedding weights
   - **Jointly** (trainable=True): Fine-tune embedding weights
7. So sánh và đánh giá kết quả

## Cách chạy

### Sử dụng Jupyter Notebook

```bash
jupyter notebook
```

Sau đó mở file `bai1_sentiment_classification.ipynb` hoặc `bai2_topic_classification.ipynb` và chạy từng cell.

### Lưu ý quan trọng

1. **Dữ liệu**: Đảm bảo đã tải và đặt đúng cấu trúc thư mục UIT-VSFC
2. **Pre-trained Embedding**: File `W2V_ner.vec` phải được đặt ở thư mục gốc
3. **PyVi**: Thư viện PyVi được sử dụng để tokenize tiếng Việt
4. **TensorFlow/Keras**: Đảm bảo cài đặt đúng phiên bản

## Kiến trúc mô hình

```
Input (max_len=100)
    ↓
Embedding Layer (num_words × 300)
    - Static: trainable=False
    - Jointly: trainable=True
    ↓
Flatten Layer
    ↓
Dense Layer (num_classes)
    ↓
Output (Sigmoid activation)
```

## Kết quả mong đợi

Sau khi chạy xong các notebook, bạn sẽ có:

1. **Kết quả huấn luyện**: 
   - Training và validation accuracy/loss qua các epochs
   - Test accuracy cho cả 2 phương pháp (Static và Jointly)

2. **Biểu đồ so sánh**:
   - Đồ thị accuracy comparison
   - Đồ thị loss comparison

3. **Đánh giá**:
   - So sánh hiệu quả giữa Static và Jointly embedding
   - Nhận xét về kết quả

## Hai phương pháp sử dụng Pre-trained Embedding

### 1. Static Embedding (trainable=False)
- Sử dụng toàn bộ trọng số đã được huấn luyện trước
- Không cập nhật trong quá trình huấn luyện mô hình
- Phù hợp khi: Dữ liệu ít, pre-trained embedding chất lượng cao

### 2. Jointly Embedding (trainable=True)
- Sử dụng pre-trained weights làm khởi tạo
- Tiếp tục fine-tune trong quá trình huấn luyện mô hình
- Phù hợp khi: Có đủ dữ liệu, muốn adapt embedding cho task cụ thể

## Tham khảo

- **UIT-VSFC Dataset**: https://github.com/vietnlp/etnlp
- **PyVi Documentation**: https://pypi.org/project/pyvi/
- **TensorFlow/Keras**: https://www.tensorflow.org/

## Tác giả

Bài thực hành môn DS310 - Xử lý ngôn ngữ tự nhiên cho Khoa học dữ liệu

## License

Educational purpose only

