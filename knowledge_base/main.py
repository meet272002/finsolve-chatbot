"""
Main Pipeline for Knowledge Base Construction
Orchestrates: Data Loading → Parsing → Embedding → Storage in Faiss
"""

import sys
from pathlib import Path
from vector_dbManager import VectorDBManager
from markdown_parser import parse_engineering_document,parse_finance_document,parse_marketing_document, parse_general_document
from csv_parser import parse_hr_data
from config import DATA_PATHS


class KnowledgeBasePipeline:
    """
    Main pipeline for building the Knowledge Base
    """

    def __init__(self):
        """Initialize the pipeline"""
        self.vector_db = VectorDBManager()
        self.chunks_by_source = {}

    def load_engineering_data(self):
        """
        Load and process Engineering Master Document
        """
        print("\n" + "=" * 60)
        print("STEP 1: LOADING ENGINEERING DATA")
        print("=" * 60)

        file_path = DATA_PATHS.get("engineering")
        print(file_path)

        if not Path(file_path).exists():
            print(f"✗ File not found: {file_path}")
            return False

        try:
            chunks = parse_engineering_document(file_path)

            if not chunks:
                print("✗ No chunks extracted from engineering document")
                return False

            self.vector_db.add_chunks_batch(chunks)
            self.chunks_by_source["engineering"] = len(chunks)
            return True

        except Exception as e:
            print(f"✗ Error loading engineering data: {str(e)}")
            return False

    def load_hr_data(self):
        """
        Load and process HR Data (CSV)
        """
        print("\n" + "=" * 60)
        print("STEP 2: LOADING HR DATA")
        print("=" * 60)

        file_path = DATA_PATHS.get("hr")

        if not Path(file_path).exists():
            print(f"✗ File not found: {file_path}")
            return False

        try:
            chunks = parse_hr_data(file_path)

            if not chunks:
                print("✗ No chunks extracted from HR data")
                return False

            self.vector_db.add_chunks_batch(chunks)
            self.chunks_by_source["hr"] = len(chunks)
            return True

        except Exception as e:
            print(f"✗ Error loading HR data: {str(e)}")
            return False

    def load_finance_data(self):
        """
        Load and process Finance Data
        """
        print("\n" + "=" * 60)
        print("STEP 3: LOADING FINANCE DATA")
        print("=" * 60)

        file_path = DATA_PATHS.get("finance")
        print(file_path)

        for file in file_path:
            print(file)

            if not Path(file).exists():
                print(f"✗ File not found: {file}")
                return False

        try:
            chunks = parse_finance_document(file)

            if not chunks:
                print("✗ No chunks extracted from finance document")
                return False

            self.vector_db.add_chunks_batch(chunks)
            self.chunks_by_source["finance"] = len(chunks)
            return True

        except Exception as e:
            print(f"✗ Error loading finance document: {str(e)}")
            return False
    
    def load_marketing_data(self):
        """
        Load and process Marketing Data
        """
        print("\n" + "=" * 60)
        print("STEP 4: LOADING MARKETING DATA")
        print("=" * 60)

        file_path = DATA_PATHS.get("marketing")
        print(file_path)

        for file in file_path:
            print(file)

            if not Path(file).exists():
                print(f"✗ File not found: {file}")
                return False

        try:
            chunks = parse_marketing_document(file)

            if not chunks:
                print("✗ No chunks extracted from marketing data")
                return False

            self.vector_db.add_chunks_batch(chunks)
            self.chunks_by_source["marketing"] = len(chunks)
            return True

        except Exception as e:
            print(f"✗ Error loading marketing data: {str(e)}")
            return False
    
    def load_general_data(self):
        """
        Load and process General Data
        """
        print("\n" + "=" * 60)
        print("STEP 5: LOADING GENERAL DATA")
        print("=" * 60)

        file_path = DATA_PATHS.get("general")
        print(file_path)

        if not Path(file_path).exists():
            print(f"✗ File not found: {file_path}")
            return False

        try:
            chunks = parse_general_document(file_path)

            if not chunks:
                print("✗ No chunks extracted from general document")
                return False

            self.vector_db.add_chunks_batch(chunks)
            self.chunks_by_source["general"] = len(chunks)
            return True

        except Exception as e:
            print(f"✗ Error loading general data: {str(e)}")
            return False

    def run(self):
        """
        Execute the complete pipeline
        """
        print("\n")
        print("╔" + "=" * 58 + "╗")
        print("║" + " " * 58 + "║")
        print("║" + "KNOWLEDGE BASE CONSTRUCTION PIPELINE".center(58) + "║")
        print("║" + " " * 58 + "║")
        print("╚" + "=" * 58 + "╝")

        # Step 1: Load Engineering Data
        eng_success = self.load_engineering_data()

        # Step 2: Load HR Data
        hr_success = self.load_hr_data()

        # Step 3: Load Finance Data
        finance_success = self.load_finance_data()

        # Step 4: Load Marketing Data
        marketing_success = self.load_marketing_data()

        # Step 5: Load General Data
        general_success = self.load_general_data()

        # Step 6: Save Vector DB
        if eng_success or hr_success or finance_success or marketing_success or general_success:
            print("\n" + "=" * 60)
            print("STEP 6: SAVING VECTOR DATABASE")
            print("=" * 60)
            self.vector_db.save()

            # Print summary
            print("\n" + "=" * 60)
            print("PIPELINE SUMMARY")
            print("=" * 60)
            for source, count in self.chunks_by_source.items():
                print(f"  ✓ {source.upper():15} : {count:3} chunks")

            stats = self.vector_db.get_stats()
            print(f"\n  Total Chunks in Vector DB: {stats['total_chunks']}")
            print(f"  Embedding Dimension      : {stats['embedding_dimension']}")
            print(f"  Index Type               : {stats['index_type']}")
            print("=" * 60)

            return True
        else:
            print("\n✗ Pipeline failed to load data")
            return False


def main():
    """Main entry point"""
    try:
        pipeline = KnowledgeBasePipeline()
        success = pipeline.run()

        if success:
            print("\n✅ Knowledge Base construction completed successfully!")
            return 0
        else:
            print("\n❌ Knowledge Base construction failed!")
            return 1

    except Exception as e:
        print(f"\n❌ Pipeline error: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)