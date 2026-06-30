from typing import Dict, List
from enum import Enum
import os

class UserRole(str, Enum):
    FINANCE = "finance"
    MARKETING = "marketing"
    ENGINEERING = "engineering"
    HR = "hr"
    C_LEVEL = "c_level"
    EMPLOYEE = "employee"

ROLE_ACCESS_MAPPING: Dict[UserRole, List[str]] = {
    UserRole.FINANCE: ["finance"],
    UserRole.MARKETING: ["marketing"],
    UserRole.ENGINEERING: ["engineering"],
    UserRole.HR: ["hr"],
    UserRole.EMPLOYEE: ["general"],
    UserRole.C_LEVEL: ["finance", "marketing", "engineering", "hr", "general"],
}

VECTOR_DB_CONFIG = {
    "type": "faiss",
    "db_path": "../data/vector_db",
    "embedding_model": "all-MiniLM-L6-v2",  # Lightweight, fast embeddings
    "embedding_dimension": 384,
    "index_type": "IVF",  # Inverted File Index for scalability
}

DATA_PATHS = {
    "engineering": "../data/engineering/engineering_master_doc.md",
    "finance": [
        "../data/finance/financial_summary.md",
        "../data/finance/quarterly_financial_report.md",
    ],
    "marketing": [
        "../data/marketing/market_report_q4_2024.md",
        "../data/marketing/marketing_report_2024.md",
        "../data/marketing/marketing_report_q1_2024.md",
        "../data/marketing/marketing_report_q2_2024.md",
        "../data/marketing/marketing_report_q3_2024.md"
    ],
    "hr": "../data/hr/hr_data.csv",
    "general": "../data/general/employee_handbook.md",
}

CHUNKING_CONFIG = {
    "engineering": {
        "strategy": "header_based",
        "header_levels": [2],  # Only ## level headers
        "min_chunk_size": 10,
        "max_chunk_size": 2000,
    },
    "hr": {
        "strategy": "row_based",
        "batch_size": 1,  # Each row is one chunk
    },
    "finance": {
        "strategy": "header_based",
        "header_levels": [2],
        "min_chunk_size": 100,
    },
    "marketing": {
        "strategy": "header_based",
        "header_levels": [2],
        "min_chunk_size": 100,
    },
    "general": {
        "strategy": "header_based",
        "header_levels": [2],
        "min_chunk_size": 100,
    },
}

METADATA_FIELDS = {
    "chunk_id": str,
    "source_file": str,
    "section_title": str,
    "section_level": int,
    "required_role": list,
    "department": str,
    "tags": list,
}

SENSITIVE_FIELDS = {
    "hr": ["salary", "performance_rating", "personal_email"],
}

SENSITIVE_DATA_ACCESS = {
    UserRole.HR: True,
    UserRole.C_LEVEL: True,
    UserRole.FINANCE: False,
    UserRole.MARKETING: False,
    UserRole.ENGINEERING: False,
    UserRole.EMPLOYEE: False,
}