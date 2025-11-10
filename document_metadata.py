"""
Module quản lý metadata ngoài cho documents PDF.
Cho phép cập nhật ngày văn bản mà không cần reprocess FAISS database.
"""

import json
import os
from datetime import datetime
from typing import Dict, Optional


METADATA_FILE = "document_metadata.json"


def load_metadata(file_path: str = METADATA_FILE) -> Dict[str, dict]:
    """
    Tải metadata từ file JSON.
    
    Args:
        file_path: Đường dẫn đến file metadata
        
    Returns:
        Dictionary mapping filename -> metadata
    """
    if not os.path.exists(file_path):
        return {}
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except (json.JSONDecodeError, IOError) as e:
        print(f"Cảnh báo: Không thể đọc file metadata: {e}")
        return {}


def save_metadata(metadata: Dict[str, dict], file_path: str = METADATA_FILE):
    """
    Lưu metadata vào file JSON.
    
    Args:
        metadata: Dictionary mapping filename -> metadata
        file_path: Đường dẫn đến file metadata
    """
    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
    except IOError as e:
        print(f"Lỗi: Không thể ghi file metadata: {e}")


def get_document_date(pdf_filename: str, file_path: str = METADATA_FILE) -> Optional[float]:
    """
    Lấy timestamp của document từ metadata ngoài.
    
    Args:
        pdf_filename: Tên file PDF (có thể là full path hoặc chỉ tên file)
        file_path: Đường dẫn đến file metadata
        
    Returns:
        Timestamp (float) hoặc None nếu không tìm thấy
    """
    # Chỉ lấy tên file (không có path)
    filename = os.path.basename(pdf_filename)
    
    metadata = load_metadata(file_path)
    
    if filename in metadata:
        date_str = metadata[filename].get('document_date')
        if date_str:
            try:
                # Thử parse format YYYY-MM-DD
                if "-" in date_str:
                    date_obj = datetime.strptime(date_str, "%Y-%m-%d")
                elif "/" in date_str:
                    # Thử parse format DD/MM/YYYY
                    date_obj = datetime.strptime(date_str, "%d/%m/%Y")
                else:
                    return None
                return date_obj.timestamp()
            except ValueError:
                return None
    
    return None


def set_document_date(pdf_filename: str, document_date: str, file_path: str = METADATA_FILE):
    """
    Đặt ngày cho document trong metadata ngoài.
    
    Args:
        pdf_filename: Tên file PDF
        document_date: Ngày văn bản (format: "YYYY-MM-DD" hoặc "DD/MM/YYYY")
        file_path: Đường dẫn đến file metadata
    """
    filename = os.path.basename(pdf_filename)
    
    # Parse và validate ngày
    try:
        if "/" in document_date:
            date_obj = datetime.strptime(document_date, "%d/%m/%Y")
        else:
            date_obj = datetime.strptime(document_date, "%Y-%m-%d")
        
        doc_date = date_obj.strftime("%Y-%m-%d")
        doc_timestamp = date_obj.timestamp()
    except ValueError:
        print(f"Lỗi: Không thể parse ngày '{document_date}'. Sử dụng format 'DD/MM/YYYY' hoặc 'YYYY-MM-DD'")
        return
    
    # Load metadata hiện có
    metadata = load_metadata(file_path)
    
    # Cập nhật metadata
    if filename not in metadata:
        metadata[filename] = {}
    
    metadata[filename]['document_date'] = doc_date
    metadata[filename]['document_timestamp'] = doc_timestamp
    metadata[filename]['updated_at'] = datetime.now().isoformat()
    
    # Lưu lại
    save_metadata(metadata, file_path)
    print(f"Đã cập nhật metadata cho '{filename}': {doc_date}")


def get_file_modification_date(pdf_path: str) -> Optional[float]:
    """
    Lấy ngày sửa đổi file PDF như một fallback option.
    
    Args:
        pdf_path: Đường dẫn đến file PDF
        
    Returns:
        Timestamp của file modification date hoặc None
    """
    if os.path.exists(pdf_path):
        try:
            mod_time = os.path.getmtime(pdf_path)
            return mod_time
        except OSError:
            return None
    return None


def extract_document_timestamp(doc_metadata: dict, metadata_file: str = METADATA_FILE) -> Optional[float]:
    """
    Lấy timestamp từ nhiều nguồn theo thứ tự ưu tiên:
    1. Metadata trong document (nếu có)
    2. Metadata ngoài từ file JSON
    3. File modification date
    
    Args:
        doc_metadata: Metadata từ LangChain document
        metadata_file: Đường dẫn đến file metadata ngoài
        
    Returns:
        Timestamp hoặc None
    """
    # Ưu tiên 1: Metadata trong document
    if 'document_timestamp' in doc_metadata:
        timestamp = doc_metadata['document_timestamp']
        try:
            return float(timestamp)
        except (ValueError, TypeError):
            pass
    
    # Ưu tiên 2: Metadata ngoài từ file JSON
    source = doc_metadata.get('source', '')
    if source:
        # Extract filename từ source
        filename = os.path.basename(source)
        timestamp = get_document_date(filename, metadata_file)
        if timestamp is not None:
            return timestamp
    
    # Ưu tiên 3: File modification date
    if source:
        pdf_path = source if os.path.isfile(source) else None
        if pdf_path:
            return get_file_modification_date(pdf_path)
    
    return None

