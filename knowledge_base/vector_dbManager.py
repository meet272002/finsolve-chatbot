import faiss
import numpy as np
import pickle
import os
from typing import Dict, List, Tuple, Optional
from sentence_transformers import SentenceTransformer
from config import VECTOR_DB_CONFIG, UserRole, ROLE_ACCESS_MAPPING
import json

"""
Manages Faiss vector database operations
- Stores embeddings of document chunks
- Retrieves similar chunks based on queries
- Manages metadata for access control
"""
class VectorDBManager:
    def __init__(self):
        self.db_path = VECTOR_DB_CONFIG["db_path"]
        self.embedding_model_name = VECTOR_DB_CONFIG["embedding_model"]
        self.embedding_dimension = VECTOR_DB_CONFIG["embedding_dimension"]
        self.index_type = VECTOR_DB_CONFIG["index_type"]

        os.makedirs(self.db_path, exist_ok=True)

        print(f"Loading embedding model: {self.embedding_model_name}")
        self.embedding_model = SentenceTransformer(self.embedding_model_name)

        self.index = None
        self.metadata_store = []  # List of metadata dicts for each vector
        self.chunk_id_to_index = {}  # Map chunk_id to index position

        self._load_or_create_index()

    def _load_or_create_index(self):
        index_path = os.path.join(self.db_path, "faiss_index.bin")
        metadata_path = os.path.join(self.db_path, "metadata.pkl")

        if os.path.exists(index_path) and os.path.exists(metadata_path):
            print("Loading existing Faiss index...")
            self.index = faiss.read_index(index_path)
            with open(metadata_path, "rb") as f:
                self.metadata_store = pickle.load(f)
            # Rebuild chunk_id mapping
            for idx, metadata in enumerate(self.metadata_store):
                self.chunk_id_to_index[metadata["chunk_id"]] = idx
            print(f"Loaded index with {len(self.metadata_store)} chunks")
        else:
            print("Creating new Faiss index...")
            # Create IVF index (Inverted File)
            self.index = faiss.IndexFlatL2(self.embedding_dimension)
            # quantizer = faiss.IndexFlatL2(self.embedding_dimension)
            # self.index = faiss.IndexIVFFlat(
            #     quantizer, self.embedding_dimension, min(100, self.embedding_dimension)
            # )
            print("New Faiss index created") 

    def add_chunk(
        self,
        chunk_id: str,
        content: str,
        metadata: Dict,
    ):
        try:
            # Generate embedding
            embedding = self.embedding_model.encode([content], normalize_embeddings=True)
            embedding = embedding.astype("float32")
 
            # Add to Faiss index
            self.index.add(embedding)
            full_metadata = {
                "chunk_id": chunk_id,
                "content_preview": content[:200],  # First 200 chars
                **metadata,
            }
            self.metadata_store.append(full_metadata)
            self.chunk_id_to_index[chunk_id] = len(self.metadata_store) - 1
 
            print(f"✓ Added chunk: {chunk_id}")
 
        except Exception as e:  
            print(f"✗ Error adding chunk {chunk_id}: {str(e)}")
            raise
    
    def add_chunks_batch(self, chunks: List[Dict]):
        """
        Add multiple chunks at once (more efficient)
 
        Args:
            chunks: List of dicts with keys: chunk_id, content, metadata
        """
        if not chunks:
            print("No chunks to add")
            return

        print(f"Adding {len(chunks)} chunks in batch...")

        contents = [chunk["content"] for chunk in chunks]
        embeddings = self.embedding_model.encode(
            contents, normalize_embeddings=True
        )
        embeddings = embeddings.astype("float32")

        if isinstance(self.index, faiss.IndexIVFFlat):
            if not self.index.is_trained:
                print("Training Faiss index...")
                self.index.train(embeddings)
        
        self.index.add(embeddings)

        for chunk in chunks:
            full_metadata = {
                "chunk_id": chunk["chunk_id"],
                "content_preview": chunk["content"][:200],
                **chunk["metadata"],
            }
            self.metadata_store.append(full_metadata)
            self.chunk_id_to_index[chunk["chunk_id"]] = len(self.metadata_store) - 1
 
        print(f"✓ Added {len(chunks)} chunks successfully")

    def search(
        self, query: str, top_k: int = 5, user_role: UserRole = UserRole.EMPLOYEE
    ) -> List[Dict]:
        """
        Search for similar chunks based on query
 
        Args:
            query: Search query text
            top_k: Number of results to return
            user_role: User's role for access control
 
        Returns:
            List of matching chunks with metadata and scores
        """
        if self.index.ntotal == 0:
            print("Vector DB is empty. Add chunks first.")
            return []
        
        try:
            # Get allowed departments for this role
            allowed_departments = ROLE_ACCESS_MAPPING.get(user_role, [])
 
            # Encode query
            query_embedding = self.embedding_model.encode(
                [query], normalize_embeddings=True
            )
            query_embedding = query_embedding.astype("float32")
 
            # Search in Faiss
            distances, indices = self.index.search(query_embedding, k=len(self.metadata_store))
 
            results = []
            for idx, distance in zip(indices[0], distances[0]):
                if idx == -1:  # Invalid index
                    continue
 
                metadata = self.metadata_store[idx]

                chunk_department = metadata.get("department")
                if chunk_department not in allowed_departments:
                    continue  # Skip chunks user doesn't have access to
 
                # Convert distance to similarity score (0-1)
                similarity_score = 1 / (1 + distance)
 
                results.append({
                    "chunk_id": metadata["chunk_id"],
                    "section_title": metadata.get("section_title", ""),
                    "content_preview": metadata.get("content_preview", ""),
                    "department": chunk_department,
                    "tags": metadata.get("tags", []),
                    "similarity_score": round(similarity_score, 3),
                    "distance": round(float(distance), 3),
                })
 
                if len(results) >= top_k:
                    break
 
            return results
 
        except Exception as e:
            print(f"✗ Error during search: {str(e)}")
            raise
    
    def save(self):
        """Save Faiss index and metadata to disk"""
        try:
            index_path = os.path.join(self.db_path, "faiss_index.bin")
            metadata_path = os.path.join(self.db_path, "metadata.pkl")
 
            faiss.write_index(self.index, index_path)
            with open(metadata_path, "wb") as f:
                pickle.dump(self.metadata_store, f)
 
            print(f"✓ Vector DB saved to {self.db_path}")
        except Exception as e:
            print(f"✗ Error saving Vector DB: {str(e)}")
            raise
    
    def get_chunk_by_id(self, chunk_id: str) -> Optional[Dict]:
        """Retrieve full chunk metadata by ID"""
        if chunk_id not in self.chunk_id_to_index:
            return None
        idx = self.chunk_id_to_index[chunk_id]
        return self.metadata_store[idx]
    
    def get_stats(self) -> Dict:
        """Get statistics about the vector DB"""
        return {
            "total_chunks": self.index.ntotal,
            "embedding_dimension": self.embedding_dimension,
            "index_type": self.index_type,
            "metadata_stored": len(self.metadata_store),
        }
    
    def list_all_chunks(self, role: UserRole = UserRole.EMPLOYEE) -> List[Dict]:
        """List all accessible chunks for a given role"""
        allowed_departments = ROLE_ACCESS_MAPPING.get(role, [])
 
        accessible_chunks = [
            {
                "chunk_id": m["chunk_id"],
                "section_title": m.get("section_title", ""),
                "department": m.get("department"),
                "tags": m.get("tags", []),
            }
            for m in self.metadata_store
            if m.get("department") in allowed_departments
        ]
 
        return accessible_chunks