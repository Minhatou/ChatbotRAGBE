from flask import Flask, request, jsonify
from flask_cors import CORS
from chatbot import PDFChatbot # Import class chatbot từ file chatbot.py
from pdf_image_extractor import extract_page_as_image, get_pdf_path_from_metadata
from document_metadata import get_document_date
from datetime import datetime
import os

# Khởi tạo ứng dụng Flask
app = Flask(__name__)
CORS(app) # Cho phép các yêu cầu từ tên miền khác (trang web của bạn)

# Tạo một instance duy nhất của chatbot khi ứng dụng khởi động
# Điều này giúp tiết kiệm thời gian và tài nguyên, không cần tải lại mô hình mỗi lần có yêu cầu
try:
    bot = PDFChatbot()
    print("Chatbot đã được khởi tạo thành công.")
except Exception as e:
    bot = None
    print(f"Lỗi khởi tạo chatbot: {e}")

@app.route('/ask', methods=['POST'])
def ask_question():
    if not bot:
        return jsonify({"error": "Chatbot chưa được khởi tạo đúng cách."}), 500

    # Lấy câu hỏi từ dữ liệu JSON được gửi đến
    data = request.get_json()
    query = data.get('query')

    if not query:
        return jsonify({"error": "Không có câu hỏi nào được cung cấp."}), 400

    try:
        # Gọi hàm ask của chatbot
        response = bot.ask(query)
        
        # Trích xuất các hình ảnh của trang được tham chiếu cùng với các đoạn văn bản
        referenced_images = []
        if 'source_documents' in response:
            # Group documents by (pdf_path, page_number)
            # Track relevance order: source_documents are ordered by relevance (most relevant first)
            pages_dict = {}
            
            for relevance_index, doc in enumerate(response['source_documents']):
                metadata = doc.metadata
                # PyPDFLoader stores pages as 0-indexed, convert to 1-indexed for display
                page_number_0_indexed = metadata.get('page', 0)
                page_number_1_indexed = page_number_0_indexed + 1
                
                # Get PDF file path from metadata
                pdf_path = get_pdf_path_from_metadata(metadata, pdf_directory=".")
                
                if not pdf_path:
                    # Try to find PDF file in current directory
                    source_file = metadata.get('source', '')
                    if source_file:
                        pdf_filename = os.path.basename(source_file)
                        pdf_path = os.path.join(".", pdf_filename)
                
                if pdf_path and os.path.exists(pdf_path):
                    # Create unique key for this page (use 1-indexed for grouping)
                    page_key = (os.path.abspath(pdf_path), page_number_1_indexed)
                    
                    # Initialize page entry if not exists
                    if page_key not in pages_dict:
                        pages_dict[page_key] = {
                            'pdf_path': pdf_path,
                            'page_number': page_number_1_indexed,  # Store as 1-indexed
                            'page_number_0_indexed': page_number_0_indexed,  # Keep 0-indexed for reference
                            'relevance_index': relevance_index,  # Track the earliest relevance (most relevant)
                            'paragraphs': []
                        }
                    else:
                        # Update relevance_index if this is more relevant (lower index = more relevant)
                        if relevance_index < pages_dict[page_key]['relevance_index']:
                            pages_dict[page_key]['relevance_index'] = relevance_index
                    
                    # Add paragraph content to this page
                    pages_dict[page_key]['paragraphs'].append({
                        'content': doc.page_content,
                        'metadata': metadata
                    })
            
            # Extract images and combine with paragraphs, store with relevance for sorting
            image_data_list = []
            for page_key, page_data in pages_dict.items():
                pdf_path = page_data['pdf_path']
                page_number_1_indexed = page_data['page_number']
                
                # Extract page as image (extract_page_as_image expects 1-indexed)
                page_image = extract_page_as_image(pdf_path, page_number_1_indexed)
                
                # Lấy metadata ngày từ paragraphs (nếu có)
                document_date = None
                document_timestamp = None
                
                # Kiểm tra paragraphs để lấy ngày
                if page_data['paragraphs']:
                    first_paragraph_metadata = page_data['paragraphs'][0].get('metadata', {})
                    document_date = first_paragraph_metadata.get('document_date')
                    document_timestamp = first_paragraph_metadata.get('document_timestamp')
                
                # Nếu không có trong metadata, thử lấy từ metadata ngoài
                if document_date is None or document_timestamp is None:
                    filename = os.path.basename(pdf_path)
                    timestamp = get_document_date(filename)
                    if timestamp:
                        document_timestamp = timestamp
                        document_date = datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d")
                
                if page_image:
                    image_data = {
                        'page_number': page_number_1_indexed,  # Display as 1-indexed
                        'pdf_source': os.path.basename(pdf_path),
                        'image': page_image,  # Base64 encoded image
                        'image_format': 'jpeg',
                        'referenced_paragraphs': page_data['paragraphs'],  # Include paragraphs from this page
                        'relevance_index': page_data['relevance_index']  # For sorting only
                    }
                    
                    # Thêm metadata ngày nếu có
                    if document_date:
                        image_data['document_date'] = document_date
                    if document_timestamp:
                        image_data['document_timestamp'] = document_timestamp
                    
                    image_data_list.append(image_data)
            
            # Sort referenced_images by relevance (most relevant first)
            # Lower relevance_index means higher relevance
            image_data_list.sort(key=lambda x: x['relevance_index'])
            
            # Remove relevance_index from final output (it's only used for sorting)
            for img_data in image_data_list:
                del img_data['relevance_index']
                referenced_images.append(img_data)
        
        return jsonify({
            "answer": response['answer'],
            "referenced_images": referenced_images
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    # Chạy server API trên cổng 5000
    app.run(host='0.0.0.0', port=5000, debug=True)