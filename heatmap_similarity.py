import google.generativeai as genai
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from dotenv import load_dotenv
import os

load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

embed_model = "models/text-embedding-004"


def read_document(filename):
    with open(filename, "r", encoding="utf-8") as f:
        content = f.read().strip()
        return [p.strip() for p in content.split("\n\n") if p.strip()]

doc1_paras = read_document("document1.txt")
doc2_paras = read_document("document2.txt")

print(f"Document 1 paragraphs: {len(doc1_paras)}")
print(f"Document 2 paragraphs: {len(doc2_paras)}")


def get_embedding(text):
    response = genai.embed_content(
        model=embed_model,
        content=text,
        task_type="semantic_similarity"
    )
    return response["embedding"]

emb1 = [get_embedding(p) for p in doc1_paras]
emb2 = [get_embedding(p) for p in doc2_paras]


similarity_matrix = cosine_similarity(emb1, emb2)
similarity_matrix_percent = (similarity_matrix * 100).round(2)

print("\nSimilarity Matrix (%):")
print(similarity_matrix_percent)

df = pd.DataFrame(
    similarity_matrix_percent,
    columns=[f"Doc2_P{i+1}" for i in range(len(doc2_paras))],
    index=[f"Doc1_P{i+1}" for i in range(len(doc1_paras))]
)
df.to_csv("paragraph_similarity_matrix.csv")
print("CSV saved as: paragraph_similarity_matrix.csv")

plt.figure(figsize=(8, 6))
plt.imshow(similarity_matrix_percent)
plt.colorbar(label="Similarity (%)")
plt.title("Paragraph Similarity Heatmap")
plt.xlabel("Document 2 Paragraphs")
plt.ylabel("Document 1 Paragraphs")
plt.xticks(range(len(doc2_paras)))
plt.yticks(range(len(doc1_paras)))

plt.savefig("similarity_heatmap.png", dpi=300, bbox_inches='tight')
plt.show()

print("Heatmap saved as: similarity_heatmap.png")
print("\nAnalysis Complete!")
