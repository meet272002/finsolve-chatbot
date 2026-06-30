"""
Document Parser for Markdown Files
Extracts chunks based on header hierarchy
"""

import re
from typing import List, Dict, Optional
from config import CHUNKING_CONFIG


class MarkdownParser:
    """
    Parses markdown documents and creates chunks based on headers
    """

    def __init__(self, department: str):
        """
        Initialize parser with department-specific config

        Args:
            department: Name of department (engineering, finance, etc.)
        """
        self.department = department
        self.config = CHUNKING_CONFIG.get(department, {})
        self.header_levels = self.config.get("header_levels", [2])

    def parse_file(self, file_path: str) -> List[Dict]:
        """
        Parse markdown file and extract chunks

        Args:
            file_path: Path to markdown file

        Returns:
            List of chunk dicts with: chunk_id, content, metadata
        """
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()

            chunks = self._extract_chunks(content, file_path)
            print(f"✓ Parsed {file_path}: {len(chunks)} chunks extracted")
            return chunks

        except Exception as e:
            print(f"✗ Error parsing file {file_path}: {str(e)}")
            raise

    def _extract_chunks(self, content: str, file_path: str) -> List[Dict]:
        """
        Extract chunks based on header levels

        Args:
            content: Full markdown content
            file_path: Source file path

        Returns:
            List of chunks
        """
        chunks = []
        lines = content.split("\n")

        # Find all headers and their positions
        headers = self._find_headers(lines)

        # Extract content between headers
        for i, (level, title, line_no) in enumerate(headers):
            if level not in self.header_levels:
                continue

            # Find end position (next header or end of file)
            if i + 1 < len(headers):
                next_line_no = headers[i + 1][2]
                chunk_content = "\n".join(lines[line_no : next_line_no])
            else:
                chunk_content = "\n".join(lines[line_no:])

            # Clean content
            chunk_content = chunk_content.strip()

            # Skip small chunks
            if len(chunk_content) < self.config.get("min_chunk_size", 50):
                continue

            # Create chunk dict
            chunk = {
                "chunk_id": self._generate_chunk_id(title, len(chunks)),
                "content": chunk_content,
                "metadata": {
                    "source_file": file_path,
                    "section_title": title,
                    "section_level": level,
                    "department": self.department,
                    "required_role": [self.department, "c_level"],
                    "tags": self._extract_tags(title, chunk_content),
                },
            }

            chunks.append(chunk)

        return chunks

    def _find_headers(self, lines: List[str]) -> List[tuple]:
        """
        Find all headers in markdown

        Returns:
            List of (level, title, line_number) tuples
        """
        headers = []

        for line_no, line in enumerate(lines):
            # Match markdown headers: # Title, ## Title, etc.
            match = re.match(r"^(#{1,6})\s+(.+)$", line.strip())
            if match:
                level = len(match.group(1))  # Count of # chars
                title = match.group(2).strip()
                headers.append((level, title, line_no))

        return headers

    def _generate_chunk_id(self, title: str, index: int) -> str:
        """
        Generate unique chunk ID from title

        Args:
            title: Section title
            index: Chunk index

        Returns:
            Unique chunk_id (e.g., "eng_002_system_architecture")
        """
        # Abbreviate department
        dept_abbr = self.department[:3].lower()

        # Clean title
        clean_title = (
            title.lower()
            .replace(" ", "_")
            .replace(".", "")
            .replace("-", "_")[:20]
        )

        return f"{dept_abbr}_{index:03d}_{clean_title}"

    def _extract_tags(self, title: str, content: str) -> List[str]:
        """
        Extract relevant tags from title and content

        Args:
            title: Section title
            content: Section content

        Returns:
            List of tags
        """
        tags = []

        # Add title words as tags (remove common words)
        common_words = {"the", "a", "an", "and", "or", "in", "on", "at", "to", "for"}
        title_words = [
            word.lower()
            for word in title.split()
            if len(word) > 3 and word.lower() not in common_words
        ]
        tags.extend(title_words[:5])

        # Extract technical terms (simplified)
        if self.department == "engineering":
            keywords = [
                "kubernetes",
                "aws",
                "microservice",
                "database",
                "api",
                "security",
                "deployment",
                "monitoring",
                "scaling",
                "docker",
                "ci/cd",
                "testing",
            ]
            for keyword in keywords:
                if keyword.lower() in content.lower():
                    tags.append(keyword)

        return list(set(tags))  # Remove duplicates


# Example usage helper
def parse_engineering_document(file_path: str) -> List[Dict]:
    """
    Parse engineering markdown document

    Args:
        file_path: Path to engineering_master_doc.md

    Returns:
        List of chunks ready for Vector DB
    """
    parser = MarkdownParser("engineering")
    return parser.parse_file(file_path)

# Example usage helper
def parse_finance_document(file_path: str) -> List[Dict]:
    """
    Parse finance markdown document

    Args:
        file_path: Path to finance_data.md

    Returns:
        List of chunks ready for Vector DB
    """
    parser = MarkdownParser("finance")
    return parser.parse_file(file_path)

def parse_marketing_document(file_path: str) -> List[Dict]:
    """
    Parse marketing markdown document

    Args:
        file_path: Path to marketing_data.md

    Returns:
        List of chunks ready for Vector DB
    """
    parser = MarkdownParser("marketing")
    return parser.parse_file(file_path)

def parse_general_document(file_path: str) -> List[Dict]:
    """
    Parse general markdown document

    Args:
        file_path: Path to employee_handbook.md

    Returns:
        List of chunks ready for Vector DB
    """
    parser = MarkdownParser("general")
    return parser.parse_file(file_path)