from pathlib import Path

import chromadb

client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_or_create_collection("lending")

for file in Path("data/documents").glob("*.md"):
    parts = file.read_text(encoding="utf-8").split("\n## ")
    title = parts[0].strip("# \n")

    for number, section in enumerate(parts[1:]):
        collection.upsert(
            ids=[f"{file.name}-{number}"],
            documents=[f"{title}. {section.strip()}"],
            metadatas=[{"source": file.name}],
        )

print("Chunks stored:", collection.count())
