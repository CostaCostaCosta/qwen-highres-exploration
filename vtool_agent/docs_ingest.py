"""
Document Ingestion Pipeline

Converts PDFs, TIFFs, and other document formats into per-page PIL images.
"""

import os
from pathlib import Path
from typing import List, Dict, Optional, Union
from PIL import Image
import json


class DocumentIngester:
    """
    Ingests documents from various formats and converts them to page images.
    """

    def __init__(self, output_dir: Optional[str] = None, dpi: int = 300):
        """
        Args:
            output_dir: Directory to save processed page images (optional)
            dpi: DPI for PDF rendering
        """
        self.output_dir = Path(output_dir) if output_dir else None
        self.dpi = dpi

        if self.output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)

    def ingest_pdf(self, pdf_path: Union[str, Path]) -> List[Dict]:
        """
        Convert a PDF to per-page images.

        Args:
            pdf_path: Path to the PDF file

        Returns:
            List of dicts, one per page:
                - page_num: int
                - image: PIL.Image.Image
                - path: Optional[str], saved path if output_dir is set
        """
        try:
            from pdf2image import convert_from_path
        except ImportError:
            raise ImportError(
                "pdf2image is required for PDF ingestion. "
                "Install with: pip install pdf2image"
            )

        pdf_path = Path(pdf_path)
        pages = convert_from_path(pdf_path, dpi=self.dpi)

        results = []
        for page_num, page_image in enumerate(pages, start=1):
            result = {
                "page_num": page_num,
                "image": page_image,
                "path": None,
                "source": str(pdf_path),
            }

            if self.output_dir:
                doc_name = pdf_path.stem
                page_dir = self.output_dir / doc_name
                page_dir.mkdir(parents=True, exist_ok=True)

                page_path = page_dir / f"page_{page_num}.png"
                page_image.save(page_path, "PNG")
                result["path"] = str(page_path)

            results.append(result)

        return results

    def ingest_image(self, image_path: Union[str, Path]) -> List[Dict]:
        """
        Ingest a single image file.

        Args:
            image_path: Path to the image file

        Returns:
            List with one dict:
                - page_num: 1
                - image: PIL.Image.Image
                - path: Optional[str], saved path if output_dir is set
        """
        image_path = Path(image_path)
        image = Image.open(image_path)

        result = {
            "page_num": 1,
            "image": image.copy(),
            "path": None,
            "source": str(image_path),
        }

        if self.output_dir:
            doc_name = image_path.stem
            page_dir = self.output_dir / doc_name
            page_dir.mkdir(parents=True, exist_ok=True)

            page_path = page_dir / "page_1.png"
            image.save(page_path, "PNG")
            result["path"] = str(page_path)

        return [result]

    def ingest_folder(
        self,
        folder_path: Union[str, Path],
        extensions: Optional[List[str]] = None,
    ) -> Dict[str, List[Dict]]:
        """
        Ingest all documents in a folder.

        Args:
            folder_path: Path to folder containing documents
            extensions: List of file extensions to process (default: ['.pdf', '.png', '.jpg', '.jpeg', '.tiff'])

        Returns:
            Dict mapping document name -> list of page dicts
        """
        if extensions is None:
            extensions = ['.pdf', '.png', '.jpg', '.jpeg', '.tiff', '.tif']

        folder_path = Path(folder_path)
        results = {}

        for file_path in folder_path.iterdir():
            if not file_path.is_file():
                continue

            if file_path.suffix.lower() not in extensions:
                continue

            print(f"Ingesting: {file_path.name}")

            try:
                if file_path.suffix.lower() == '.pdf':
                    pages = self.ingest_pdf(file_path)
                else:
                    pages = self.ingest_image(file_path)

                results[file_path.stem] = pages
            except Exception as e:
                print(f"Error ingesting {file_path.name}: {e}")

        return results

    def save_metadata(self, results: Dict[str, List[Dict]], metadata_path: Union[str, Path]):
        """
        Save ingestion metadata to JSON.

        Args:
            results: Results from ingest_folder()
            metadata_path: Path to save metadata JSON
        """
        metadata = {}
        for doc_name, pages in results.items():
            metadata[doc_name] = [
                {
                    "page_num": p["page_num"],
                    "path": p.get("path"),
                    "source": p["source"],
                }
                for p in pages
            ]

        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)


def ingest_documents(
    input_path: Union[str, Path],
    output_dir: Optional[str] = None,
    dpi: int = 300,
) -> Dict[str, List[Dict]]:
    """
    Convenience function to ingest documents.

    Args:
        input_path: Path to a single file or folder of documents
        output_dir: Optional directory to save page images
        dpi: DPI for PDF rendering

    Returns:
        Dict mapping document name -> list of page dicts
    """
    ingester = DocumentIngester(output_dir=output_dir, dpi=dpi)
    input_path = Path(input_path)

    if input_path.is_file():
        if input_path.suffix.lower() == '.pdf':
            return {input_path.stem: ingester.ingest_pdf(input_path)}
        else:
            return {input_path.stem: ingester.ingest_image(input_path)}
    elif input_path.is_dir():
        return ingester.ingest_folder(input_path)
    else:
        raise ValueError(f"Invalid path: {input_path}")
