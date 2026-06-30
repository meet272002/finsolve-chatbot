"""
Test and Demo Script for Vector DB Search
Demonstrates querying with role-based access control
"""

from vector_dbManager import VectorDBManager
from config import UserRole


def print_search_result(result: dict, index: int):
    """Pretty print a search result"""
    print(f"\n  [{index}] {result['section_title']}")
    print(f"      Similarity: {result['similarity_score']} | Department: {result['department']}")
    print(f"      Tags: {', '.join(result['tags'][:3])}")
    print(f"      Preview: {result['content_preview'][:80]}...")


def test_search():
    """
    Test vector DB search functionality
    """
    print("\n" + "=" * 70)
    print("VECTOR DB SEARCH TEST")
    print("=" * 70)

    # Load vector DB
    print("\nInitializing Vector DB...")
    vdb = VectorDBManager()

    # Check if DB has data
    stats = vdb.get_stats()
    if stats["total_chunks"] == 0:
        print("⚠ Vector DB is empty. Run main_pipeline.py first to build KB.")
        return False

    print(f"✓ Loaded {stats['total_chunks']} chunks")

    # Test 1: Engineering query (ENGINEERING role)
    print("\n" + "-" * 70)
    print("TEST 1: Engineering Team Query")
    print("-" * 70)
    query = "What is the system architecture and microservices?"
    print(f"Query: {query}")
    print(f"Role: {UserRole.ENGINEERING.value}")

    results = vdb.search(query, top_k=3, user_role=UserRole.ENGINEERING)
    if results:
        for i, result in enumerate(results, 1):
            print_search_result(result, i)
    else:
        print("  No results found")

    # Test 2: Marketing query (MARKETING role)
    print("\n" + "-" * 70)
    print("TEST 2: Marketing Team Query")
    print("-" * 70)
    query = "What are the key marketing strategies for Q1 2024?"
    print(f"Query: {query}")
    print(f"Role: {UserRole.MARKETING.value}")

    results = vdb.search(query, top_k=3, user_role=UserRole.MARKETING)
    if results:
        for i, result in enumerate(results, 1):
            print_search_result(result, i)
    else:
        print("  No results found")

    # Test 3: Finance query (FINANCE     role)
    print("\n" + "-" * 70)
    print("TEST 3: Finance Team Query")
    print("-" * 70)
    query = "What is the Q1 - January to March 2024?"
    print(f"Query: {query}")
    print(f"Role: {UserRole.FINANCE.value}")

    results = vdb.search(query, top_k=3, user_role=UserRole.FINANCE)
    if results:
        for i, result in enumerate(results, 1):
            print_search_result(result, i)
    else:
        print("  No results found")


    # Test 4: HR query (HR role)
    print("\n" + "-" * 70)
    print("TEST 4: HR Team Query")
    print("-" * 70)
    query = "Show me employees in Finance department"
    print(f"Query: {query}")
    print(f"Role: {UserRole.HR.value}")

    results = vdb.search(query, top_k=3, user_role=UserRole.HR)
    if results:
        for i, result in enumerate(results, 1):
            print_search_result(result, i)
    else:
        print("  No results found")

    # Test 5: C-Level query (should access all departments)
    print("\n" + "-" * 70)
    print("TEST 5: C-Level Executive Query (Full Access)")
    print("-" * 70)
    query = "Technology and architecture overview"
    print(f"Query: {query}")
    print(f"Role: {UserRole.C_LEVEL.value}")

    results = vdb.search(query, top_k=3, user_role=UserRole.C_LEVEL)
    if results:
        for i, result in enumerate(results, 1):
            print_search_result(result, i)
    else:
        print("  No results found")

    # Test 5: Employee query (limited access)
    print("\n" + "-" * 70)
    print("TEST 5: Employee Query (Limited Access)")
    print("-" * 70)
    query = "Company policies and information"
    print(f"Query: {query}")
    print(f"Role: {UserRole.EMPLOYEE.value}")

    results = vdb.search(query, top_k=3, user_role=UserRole.EMPLOYEE)
    if results:
        for i, result in enumerate(results, 1):
            print_search_result(result, i)
    else:
        print("  No results found (Access denied)")

    print("\n" + "=" * 70)
    return True


def list_accessible_chunks():
    """
    List all chunks accessible by each role
    """
    print("\n" + "=" * 70)
    print("ACCESSIBLE CHUNKS BY ROLE")
    print("=" * 70)

    vdb = VectorDBManager()

    for role in UserRole:
        print(f"\n{role.value.upper()}:")
        chunks = vdb.list_all_chunks(role=role)
        print(f"  Total accessible: {len(chunks)}")

        # Show sample chunks
        for chunk in chunks[:3]:
            print(f"    - {chunk['chunk_id']}: {chunk['section_title']}")

        if len(chunks) > 3:
            print(f"    ... and {len(chunks) - 3} more")


def main():
    """Main test function"""
    try:
        test_search()
        list_accessible_chunks()
        print("\n✅ All tests completed!")
        return 0

    except Exception as e:
        print(f"\n❌ Test error: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    import sys
    exit_code = main()
    sys.exit(exit_code)