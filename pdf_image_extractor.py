"""
Utility module to extract PDF pages as images
"""

import base64
from io import BytesIO
import os

try:
    import fitz  # PyMuPDF
    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False
    print("Warning: PyMuPDF not available. Trying pdf2image...")
    try:
        from pdf2image import convert_from_path
        PDF2IMAGE_AVAILABLE = True
    except ImportError:
        PDF2IMAGE_AVAILABLE = False
        print("Error: Neither PyMuPDF nor pdf2image is available. Please install one of them.")


def extract_page_as_image(pdf_path, page_number):
    """
    Extract a specific page from a PDF and return it as a base64 encoded image
    
    Args:
        pdf_path: Path to the PDF file
        page_number: Page number (1-indexed, as stored in LangChain metadata)
    
    Returns:
        base64_encoded_image: Base64 encoded string of the page image, or None if error
    """
    try:
        if not os.path.exists(pdf_path):
            print(f"PDF file not found: {pdf_path}")
            return None
        
        if PYMUPDF_AVAILABLE:
            return _extract_with_pymupdf(pdf_path, page_number)
        elif PDF2IMAGE_AVAILABLE:
            return _extract_with_pdf2image(pdf_path, page_number)
        else:
            print("No PDF library available for image extraction")
            return None
        
    except Exception as e:
        print(f"Error extracting page {page_number} from {pdf_path}: {e}")
        return None


def _extract_with_pymupdf(pdf_path, page_number):
    """Extract page using PyMuPDF (fitz) - recommended method"""
    try:
        doc = fitz.open(pdf_path)
        
        # PyMuPDF uses 0-indexed pages, LangChain uses 1-indexed
        page_index = page_number - 1
        
        if page_index < 0 or page_index >= len(doc):
            print(f"Page {page_number} is out of range (document has {len(doc)} pages)")
            doc.close()
            return None
        
        page = doc[page_index]
        
        # Render page to image with good quality (zoom factor = 2.0 gives ~150 DPI)
        mat = fitz.Matrix(2.0, 2.0)  # 2x zoom = 144 DPI, can increase for higher quality
        pix = page.get_pixmap(matrix=mat)
        
        # Convert to bytes
        img_data = pix.tobytes("jpeg")
        
        # Encode to base64
        img_str = base64.b64encode(img_data).decode()
        
        doc.close()
        return img_str
        
    except Exception as e:
        print(f"Error with PyMuPDF: {e}")
        return None


def _extract_with_pdf2image(pdf_path, page_number):
    """Extract page using pdf2image - fallback method"""
    try:
        from PIL import Image
        
        # pdf2image uses 1-indexed pages
        images = convert_from_path(
            pdf_path,
            first_page=page_number,
            last_page=page_number,
            dpi=150
        )
        
        if not images:
            return None
        
        img = images[0]
        
        # Convert to RGB if necessary
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        # Save to bytes buffer
        buffered = BytesIO()
        img.save(buffered, format="JPEG", quality=85)
        img_str = base64.b64encode(buffered.getvalue()).decode()
        
        return img_str
        
    except Exception as e:
        print(f"Error with pdf2image: {e}")
        return None


def get_pdf_path_from_metadata(metadata, pdf_directory="."):
    """
    Extract PDF file path from document metadata
    
    Args:
        metadata: Metadata dictionary from LangChain document
        pdf_directory: Directory where PDF files are stored
    
    Returns:
        Full path to the PDF file, or None if not found
    """
    source = metadata.get('source', '')
    
    # Handle different metadata formats
    # LangChain might store full path or just filename
    if os.path.isfile(source):
        return source
    elif os.path.isfile(os.path.join(pdf_directory, source)):
        return os.path.join(pdf_directory, source)
    else:
        # Try to extract filename from path
        filename = os.path.basename(source) if source else None
        if filename:
            potential_path = os.path.join(pdf_directory, filename)
            if os.path.isfile(potential_path):
                return potential_path
    
    return None

