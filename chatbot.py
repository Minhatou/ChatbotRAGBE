# chatbot.py

from langchain.vectorstores import FAISS
from langchain.embeddings import SentenceTransformerEmbeddings
# Thay thế OpenAI bằng ChatOpenAI để có thể tùy chỉnh API base
from langchain.chat_models import ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.schema import BaseRetriever, Document
from typing import List, Optional
from dotenv import load_dotenv
from datetime import datetime
import os
from document_metadata import extract_document_timestamp

# Tải các biến môi trường (OPENROUTER_API_KEY)
load_dotenv()


class DatePrioritizedRetriever(BaseRetriever):
    """
    Custom retriever ưu tiên documents mới hơn trong kết quả tìm kiếm.
    Lấy nhiều kết quả từ FAISS, sau đó sắp xếp theo ngày (mới nhất trước), 
    và trả về top k kết quả.
    """
    
    def __init__(self, base_retriever: BaseRetriever, k: int = 5, search_k_multiplier: int = 4, metadata_file: str = "document_metadata.json"):
        """
        Args:
            base_retriever: Retriever gốc từ FAISS
            k: Số lượng kết quả trả về cuối cùng
            search_k_multiplier: Hệ số để lấy nhiều kết quả hơn khi tìm kiếm ban đầu
                                (ví dụ: k=5, multiplier=4 => lấy 20 kết quả, sau đó chọn top 5)
            metadata_file: Đường dẫn đến file metadata ngoài (không cần cập nhật FAISS)
        """
        # Khởi tạo BaseRetriever với empty dict để tránh validation errors
        super().__init__()
        # Lưu trữ các thuộc tính dưới dạng private attributes để tránh Pydantic validation
        self._base_retriever = base_retriever
        self._k = k
        self._search_k_multiplier = search_k_multiplier
        self._metadata_file = metadata_file
    
    @property
    def base_retriever(self):
        """Property để truy cập base retriever"""
        return self._base_retriever
    
    @property
    def k(self):
        """Property để truy cập k"""
        return self._k
    
    @property
    def metadata_file(self):
        """Property để truy cập metadata_file"""
        return self._metadata_file
    
    def get_relevant_documents(self, query: str) -> List[Document]:
        """
        Lấy documents liên quan, ưu tiên documents mới hơn.
        Sử dụng metadata từ nhiều nguồn:
        1. Metadata trong document (nếu có)
        2. Metadata ngoài từ file JSON (không cần cập nhật FAISS)
        3. File modification date
        """
        # Lấy nhiều kết quả hơn từ base retriever
        docs = self._base_retriever.get_relevant_documents(query)
        
        # Sắp xếp theo timestamp (mới nhất trước)
        # Documents không có timestamp sẽ được đẩy xuống cuối
        def get_timestamp(doc):
            # Sử dụng extract_document_timestamp để lấy từ nhiều nguồn
            timestamp = extract_document_timestamp(doc.metadata, self._metadata_file)
            
            if timestamp is None:
                # Nếu không có timestamp từ bất kỳ nguồn nào, đẩy xuống cuối
                return float('-inf')
            
            return timestamp
        
        # Sắp xếp theo timestamp giảm dần (mới nhất trước)
        sorted_docs = sorted(docs, key=get_timestamp, reverse=True)
        
        # Trả về top k kết quả
        return sorted_docs[:self.k]
    
    async def aget_relevant_documents(self, query: str) -> List[Document]:
        """
        Async version của get_relevant_documents.
        """
        # Lấy nhiều kết quả hơn từ base retriever
        docs = await self._base_retriever.aget_relevant_documents(query)
        
        # Sắp xếp theo timestamp (mới nhất trước)
        def get_timestamp(doc):
            # Sử dụng extract_document_timestamp để lấy từ nhiều nguồn
            timestamp = extract_document_timestamp(doc.metadata, self._metadata_file)
            
            if timestamp is None:
                return float('-inf')
            
            return timestamp
        
        sorted_docs = sorted(docs, key=get_timestamp, reverse=True)
        
        # Trả về top k kết quả
        return sorted_docs[:self.k]

class PDFChatbot:
    def __init__(self, db_folder="faiss_db", k=5, search_k_multiplier=4, metadata_file="document_metadata.json"):
        """
        Args:
            db_folder: Thư mục chứa FAISS database
            k: Số lượng kết quả trả về cuối cùng
            search_k_multiplier: Hệ số để lấy nhiều kết quả hơn khi tìm kiếm ban đầu
            metadata_file: Đường dẫn đến file metadata ngoài (không cần cập nhật FAISS)
        """
        # 1. Tải mô hình embeddings (không thay đổi)
        self.embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

        # 2. Tải vector store (không thay đổi)
        self.db = FAISS.load_local(db_folder, self.embeddings, allow_dangerous_deserialization=True)

        # 3. Khởi tạo LLM trỏ đến OpenRouter
        self.llm = ChatOpenAI(
            model_name="openai/gpt-oss-20b:free", # Có thể thay đổi model ở đây
            openai_api_key=os.getenv("OPENROUTER_API_KEY"),
            openai_api_base="https://openrouter.ai/api/v1",
            temperature=0.7,
            max_tokens=1000
        )

        # 4. Tạo base retriever và wrap bằng DatePrioritizedRetriever
        # Lấy nhiều kết quả hơn để có thể sắp xếp và chọn top k
        base_retriever = self.db.as_retriever(search_kwargs={"k": k * search_k_multiplier})
        prioritized_retriever = DatePrioritizedRetriever(
            base_retriever, 
            k=k, 
            search_k_multiplier=search_k_multiplier,
            metadata_file=metadata_file
        )
        
        # 5. Tạo chuỗi xử lý RetrievalQA với retriever ưu tiên ngày
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=prioritized_retriever,
            return_source_documents=True
        )
        
        # Lưu metadata_file để sử dụng trong ask()
        self.metadata_file = metadata_file

    def ask(self, query):
        print(f"Đang xử lý câu hỏi: {query}")
        result = self.qa_chain({"query": query})
        
        # Thêm metadata ngày vào source_documents
        enriched_documents = []
        for doc in result.get('source_documents', []):
            # Lấy ngày từ metadata trong document hoặc metadata ngoài
            doc_date = doc.metadata.get('document_date')
            doc_timestamp = doc.metadata.get('document_timestamp')
            
            # Nếu không có trong metadata, thử lấy từ metadata ngoài
            if doc_date is None or doc_timestamp is None:
                from document_metadata import get_document_date
                source = doc.metadata.get('source', '')
                if source:
                    filename = os.path.basename(source)
                    timestamp = get_document_date(filename, self.metadata_file)
                    if timestamp:
                        doc_timestamp = timestamp
                        doc_date = datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d")
            
            # Tạo enriched metadata
            enriched_metadata = doc.metadata.copy()
            if doc_date:
                enriched_metadata['document_date'] = doc_date
            if doc_timestamp:
                enriched_metadata['document_timestamp'] = doc_timestamp
            
            # Tạo Document mới với metadata đầy đủ
            from langchain.schema import Document
            enriched_doc = Document(
                page_content=doc.page_content,
                metadata=enriched_metadata
            )
            enriched_documents.append(enriched_doc)
        
        return {
            'answer': result['result'],
            'source_documents': enriched_documents
        }

if __name__ == '__main__':
    bot = PDFChatbot()

    print("Chatbot PDF (OpenRouter) đã sẵn sàng! Gõ 'thoat' để kết thúc.")
    while True:
        user_query = input("Bạn: ")
        if user_query.lower() == 'thoat':
            break
        response = bot.ask(user_query)
        print(f"Bot: {response['answer']}")
        
        # Hiển thị các đoạn văn bản được tham chiếu
        if response['source_documents']:
            print("\n--- Các đoạn văn bản được tham chiếu (sắp xếp theo mức độ mới) ---")
            for i, doc in enumerate(response['source_documents'], 1):
                # Lấy ngày từ metadata trong document hoặc metadata ngoài
                doc_date = doc.metadata.get('document_date')
                if doc_date is None:
                    # Thử lấy từ metadata ngoài
                    from document_metadata import get_document_date
                    source = doc.metadata.get('source', '')
                    if source:
                        filename = os.path.basename(source)
                        timestamp = get_document_date(filename)
                        if timestamp:
                            doc_date = datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d")
                
                doc_date = doc_date or 'N/A'
                print(f"\nĐoạn {i} (Ngày: {doc_date}):")
                print(f"Trang: {doc.metadata.get('page', 'N/A')}")
                print(f"Nội dung: {doc.page_content[:200]}...")
            print("--- Kết thúc tham chiếu ---\n")