#!/usr/bin/env python3
"""
Script helper để quản lý metadata ngoài cho documents PDF.
Cho phép cập nhật ngày văn bản mà không cần reprocess FAISS database.

Cách sử dụng:
    python update_metadata.py "filename.pdf" "20/10/2024"
    python update_metadata.py "filename.pdf" "2024-10-20"
    python update_metadata.py --list  # Liệt kê tất cả metadata
    python update_metadata.py --remove "filename.pdf"  # Xóa metadata của file
"""

import sys
import argparse
from document_metadata import (
    set_document_date, 
    load_metadata, 
    save_metadata,
    get_document_date
)
from datetime import datetime


def main():
    parser = argparse.ArgumentParser(
        description="Quản lý metadata ngoài cho documents PDF (không cần cập nhật FAISS)"
    )
    
    parser.add_argument(
        "filename",
        nargs="?",
        help="Tên file PDF (ví dụ: tb-dky-hoc-hk-i-.pdf)"
    )
    
    parser.add_argument(
        "date",
        nargs="?",
        help="Ngày văn bản (format: DD/MM/YYYY hoặc YYYY-MM-DD, ví dụ: 20/10/2024)"
    )
    
    parser.add_argument(
        "--list",
        action="store_true",
        help="Liệt kê tất cả metadata hiện có"
    )
    
    parser.add_argument(
        "--remove",
        metavar="FILENAME",
        help="Xóa metadata của file cụ thể"
    )
    
    parser.add_argument(
        "--file",
        default="document_metadata.json",
        help="Đường dẫn đến file metadata (mặc định: document_metadata.json)"
    )
    
    args = parser.parse_args()
    
    # Xử lý lệnh --list
    if args.list:
        metadata = load_metadata(args.file)
        if not metadata:
            print("Không có metadata nào trong file.")
            return
        
        print("\n=== Danh sách metadata ===")
        for filename, meta in sorted(metadata.items()):
            doc_date = meta.get('document_date', 'N/A')
            updated_at = meta.get('updated_at', 'N/A')
            print(f"\nFile: {filename}")
            print(f"  Ngày văn bản: {doc_date}")
            print(f"  Cập nhật lúc: {updated_at}")
        print("\n=== Kết thúc danh sách ===\n")
        return
    
    # Xử lý lệnh --remove
    if args.remove:
        filename = args.remove
        metadata = load_metadata(args.file)
        
        if filename in metadata:
            del metadata[filename]
            save_metadata(metadata, args.file)
            print(f"✅ Đã xóa metadata của '{filename}'")
        else:
            print(f"❌ Không tìm thấy metadata cho '{filename}'")
        return
    
    # Xử lý lệnh cập nhật metadata
    if not args.filename or not args.date:
        parser.print_help()
        print("\nVí dụ:")
        print('  python update_metadata.py "tb-dky-hoc-hk-i-.pdf" "20/10/2024"')
        print('  python update_metadata.py "tb-dky-hoc-hk-i-.pdf" "2024-10-20"')
        print('  python update_metadata.py --list')
        print('  python update_metadata.py --remove "tb-dky-hoc-hk-i-.pdf"')
        return
    
    # Validate và parse ngày
    try:
        if "/" in args.date:
            date_obj = datetime.strptime(args.date, "%d/%m/%Y")
        else:
            date_obj = datetime.strptime(args.date, "%Y-%m-%d")
        
        # Cập nhật metadata
        set_document_date(args.filename, args.date, args.file)
        print(f"✅ Đã cập nhật metadata cho '{args.filename}' với ngày {args.date}")
        
    except ValueError:
        print(f"❌ Lỗi: Không thể parse ngày '{args.date}'")
        print("Vui lòng sử dụng format DD/MM/YYYY (ví dụ: 20/10/2024) hoặc YYYY-MM-DD (ví dụ: 2024-10-20)")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Lỗi: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

