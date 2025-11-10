from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import SentenceTransformerEmbeddings
from langchain.vectorstores import FAISS
import os
from datetime import datetime

def process_and_store(pdf_path, db_folder="faiss_db", document_date=None):
    """
    Hàm đọc PDF, chia nhỏ văn bản, tạo embeddings và lưu vào vector store.
    
    Args:
        pdf_path: Đường dẫn đến file PDF
        db_folder: Thư mục lưu database
        document_date: Ngày của văn bản (format: "YYYY-MM-DD" hoặc "DD/MM/YYYY"). 
                      Nếu None, sử dụng ngày hiện tại.
    """
    print(f"Bắt đầu xử lý file: {pdf_path}")

    # Xử lý ngày văn bản
    if document_date is None:
        # Sử dụng ngày hiện tại
        doc_date = datetime.now().strftime("%Y-%m-%d")
        doc_timestamp = datetime.now().timestamp()
    else:
        # Chuyển đổi định dạng ngày nếu cần
        try:
            # Thử format DD/MM/YYYY
            if "/" in document_date:
                date_obj = datetime.strptime(document_date, "%d/%m/%Y")
            else:
                # Thử format YYYY-MM-DD
                date_obj = datetime.strptime(document_date, "%Y-%m-%d")
            doc_date = date_obj.strftime("%Y-%m-%d")
            doc_timestamp = date_obj.timestamp()
        except ValueError:
            print(f"Cảnh báo: Không thể parse ngày '{document_date}', sử dụng ngày hiện tại.")
            doc_date = datetime.now().strftime("%Y-%m-%d")
            doc_timestamp = datetime.now().timestamp()
    
    print(f"Ngày văn bản: {doc_date}")

    # 1. Tải và đọc file PDF
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    print(f"Đã tải {len(documents)} trang từ PDF.")

    # 2. Chia nhỏ văn bản và thêm metadata ngày
    # Chúng ta chia văn bản thành các đoạn nhỏ hơn để dễ dàng tìm kiếm.
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=200)
    docs = text_splitter.split_documents(documents)
    
    # Thêm metadata ngày cho tất cả documents
    for doc in docs:
        doc.metadata['document_date'] = doc_date
        doc.metadata['document_timestamp'] = doc_timestamp
    
    print(f"Đã chia văn bản thành {len(docs)} đoạn (chunks) với metadata ngày.")

    # 3. Tạo embeddings
    # Embeddings là các vector số biểu diễn ngữ nghĩa của văn bản.
    # Chúng ta dùng một mô hình mã nguồn mở hiệu quả để làm việc này.
    embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

    # 4. Tạo và lưu trữ vector store
    # FAISS sẽ lập chỉ mục các embeddings để tìm kiếm nhanh.
    db = FAISS.from_documents(docs, embeddings)
    db.save_local(db_folder)
    print(f"Đã lưu trữ vector database vào thư mục '{db_folder}'.")

if __name__ == '__main__':
    # Đặt file PDF của bạn vào cùng thư mục và cập nhật tên file ở đây
    pdf_file = "STSV.pdf"
    if os.path.exists(pdf_file):
        process_and_store(pdf_file)
    else:
        print(f"Lỗi: Không tìm thấy file '{pdf_file}'. Vui lòng kiểm tra lại.")