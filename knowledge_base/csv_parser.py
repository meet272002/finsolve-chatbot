"""
CSV Parser for HR Data
Converts each row into a searchable chunk
"""

import pandas as pd
from typing import List, Dict
from config import CHUNKING_CONFIG, UserRole, SENSITIVE_DATA_ACCESS, SENSITIVE_FIELDS


class CSVParser:
    """
    Parses CSV files and creates chunks based on rows
    Handles sensitive data appropriately
    """

    def __init__(self, department: str):
        """
        Initialize parser for CSV

        Args:
            department: Name of department (hr, finance, etc.)
        """
        self.department = department
        self.config = CHUNKING_CONFIG.get(department, {})
        self.sensitive_fields = SENSITIVE_FIELDS.get(department, [])

    def parse_file(self, file_path: str) -> List[Dict]:
        """
        Parse CSV file and create chunks

        Args:
            file_path: Path to CSV file

        Returns:
            List of chunk dicts
        """
        try:
            df = pd.read_csv(file_path)
            chunks = self._create_row_chunks(df, file_path)
            print(f"✓ Parsed {file_path}: {len(chunks)} chunks extracted")
            return chunks

        except Exception as e:
            print(f"✗ Error parsing file {file_path}: {str(e)}")
            raise

    def _create_row_chunks(self, df: pd.DataFrame, file_path: str) -> List[Dict]:
        """
        Convert each row into a searchable chunk

        Args:
            df: Pandas DataFrame
            file_path: Source file path

        Returns:
            List of chunks
        """
        chunks = []

        for idx, row in df.iterrows():
            # Create content string from row
            content = self._row_to_text(row)

            # Create chunk
            chunk = {
                "chunk_id": f"{self.department}_{row.get('employee_id', idx)}",
                "content": content,
                "metadata": {
                    "source_file": file_path,
                    "section_title": f"Employee: {row.get('full_name', 'Unknown')}",
                    "section_level": 1,
                    "department": self.department,
                    "required_role": ["hr", "c_level"],  # Only HR and C-Level access
                    "tags": self._extract_tags(row),
                    "sensitivity_level": "high",  # HR data is sensitive
                    "row_data": row.to_dict(),  # Store original row data
                },
            }

            chunks.append(chunk)

        return chunks

    def _row_to_text(self, row: pd.Series) -> str:
        """
        Convert a CSV row to searchable text

        Args:
            row: Pandas Series (one row)

        Returns:
            Formatted text string
        """
        text_parts = []

        # Always include non-sensitive fields
        non_sensitive_fields = [
            "employee_id",
            "full_name",
            "role",
            "department",
            "email",
            "location",
            "date_of_joining",
            "attendance_pct",
        ]

        for field in non_sensitive_fields:
            if field in row.index:
                text_parts.append(f"{field}: {row[field]}")

        # Include sensitive fields only in content (for HR/C-Level to search)
        for field in row.index:
            if field in self.sensitive_fields:
                text_parts.append(f"{field}: {row[field]}")

        return " | ".join(text_parts)

    def _extract_tags(self, row: pd.Series) -> List[str]:
        """
        Extract tags from row for better searchability

        Args:
            row: Pandas Series

        Returns:
            List of tags
        """
        tags = []

        # Add role as tag
        if "role" in row.index:
            tags.append(row["role"].lower().replace(" ", "_"))

        # Add department as tag
        if "department" in row.index:
            tags.append(row["department"].lower().replace(" ", "_"))

        # Add location as tag
        if "location" in row.index:
            tags.append(row["location"].lower().replace(" ", "_"))

        # Add performance level as tag
        if "performance_rating" in row.index:
            rating = row["performance_rating"]
            if rating >= 4:
                tags.append("high_performer")
            elif rating <= 2:
                tags.append("low_performer")
            else:
                tags.append("average_performer")

        # Add attendance level as tag
        if "attendance_pct" in row.index:
            attendance = row["attendance_pct"]
            if attendance >= 95:
                tags.append("excellent_attendance")
            elif attendance < 85:
                tags.append("low_attendance")

        return list(set(tags))  # Remove duplicates

    def mask_sensitive_data(
        self, chunk: Dict, user_role: str
    ) -> Dict:
        """
        Mask sensitive data based on user role

        Args:
            chunk: Chunk dict
            user_role: User's role

        Returns:
            Modified chunk with masked data if needed
        """
        # Check if user has permission to see sensitive data
        if not SENSITIVE_DATA_ACCESS.get(user_role, False):
            # Remove sensitive fields from content and metadata
            if "row_data" in chunk["metadata"]:
                row_data = chunk["metadata"]["row_data"].copy()
                for field in self.sensitive_fields:
                    if field in row_data:
                        row_data[field] = "[REDACTED]"
                chunk["metadata"]["row_data"] = row_data

        return chunk


# Example usage helper
def parse_hr_data(file_path: str) -> List[Dict]:
    """
    Parse HR CSV file

    Args:
        file_path: Path to hr_data.csv

    Returns:
        List of chunks ready for Vector DB
    """
    parser = CSVParser("hr")
    return parser.parse_file(file_path)