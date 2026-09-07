import chromadb
import os

client = chromadb.CloudClient(
  api_key=os.getenv('CHROMADB_API_KEY'),
  tenant=os.getenv('CHROMADB_TENANT'),
  database=os.getenv('CHROMADB_DATABASE')
)