from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

client = QdrantClient(url="http://127.0.0.1:6333")
client.delete_collection(collection_name="personal_knowledge")
print("Deleted old collection.")

client.create_collection(
    collection_name="personal_knowledge",
    vectors_config=VectorParams(size=768, distance=Distance.COSINE),
)
print("Created new 768-dimension collection.")