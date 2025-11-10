#!/usr/bin/env python3
"""
Script to add a new PDF to the existing FAISS database
This script adds qd2210-qd-hoc-phi-hk.pdf to the existing database without modifying process_pdf.py
"""

from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import SentenceTransformerEmbeddings
from langchain.vectorstores import FAISS
import os
from datetime import datetime

def add_pdf_to_existing_db(pdf_path, db_folder="faiss_db", document_date=None):
    """
    Hàm thêm PDF mới vào database đã tồn tại.
    
    Args:
        pdf_path: Đường dẫn đến file PDF
        db_folder: Thư mục lưu database
        document_date: Ngày của văn bản (format: "YYYY-MM-DD" hoặc "DD/MM/YYYY"). 
                      Nếu None, sử dụng ngày hiện tại.
    """
    print(f"Bắt đầu thêm file: {pdf_path} vào database hiện có")
    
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
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=200)
    docs = text_splitter.split_documents(documents)
    
    # Thêm metadata ngày cho tất cả documents
    for doc in docs:
        doc.metadata['document_date'] = doc_date
        doc.metadata['document_timestamp'] = doc_timestamp
    
    print(f"Đã chia văn bản thành {len(docs)} đoạn (chunks) với metadata ngày.")

    # 3. Tạo embeddings
    embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

    # 4. Tải database hiện có (nếu tồn tại)
    if os.path.exists(db_folder):
        print(f"Tải database hiện có từ '{db_folder}'...")
        db = FAISS.load_local(db_folder, embeddings, allow_dangerous_deserialization=True)
        print("Đã tải database hiện có thành công.")
    else:
        print("Không tìm thấy database hiện có, tạo database mới...")
        db = FAISS.from_documents(docs, embeddings)
        db.save_local(db_folder)
        print(f"Đã tạo và lưu database mới vào '{db_folder}'.")
        return

    # 5. Thêm documents mới vào database hiện có
    print("Đang thêm documents mới vào database...")
    db.add_documents(docs)
    
    # 6. Lưu database đã cập nhật
    db.save_local(db_folder)
    print(f"Đã cập nhật và lưu database vào '{db_folder}'.")
    print(f"Tổng cộng đã thêm {len(docs)} đoạn văn bản mới.")

def main():
    """Main function to add the new PDF"""
    pdf_file = "tb-dky-hoc-hk-i-.pdf"
    # Có thể chỉ định ngày văn bản, ví dụ: "20/10/2024" hoặc None để dùng ngày hiện tại
    document_date = "3/11/2024"  # Thay đổi thành "20/10/2024" nếu cần
    
    if os.path.exists(pdf_file):
        print(f"Adding {pdf_file} to the existing database...")
        add_pdf_to_existing_db(pdf_file, document_date=document_date)
        print("✅ Successfully added the PDF to the database!")
    else:
        print(f"❌ Error: File '{pdf_file}' not found.")
        print("Please make sure the PDF file is in the same directory as this script.")

if __name__ == "__main__":
    main()
