import os
import sys
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# Redirect stderr to avoid interfering with JSON-RPC on stdout
# But we can still use print for debugging by writing to stderr
def debug_print(*args, **kwargs):
    print(*args, file=sys.stderr, **kwargs)

# =============================
# CONFIGURATION
# =============================
# Get the directory where this script is located
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "data")
VECTOR_STORE_DIR = os.path.join(SCRIPT_DIR, "vector_store")
INDEX_FILE = os.path.join(VECTOR_STORE_DIR, "index.faiss")
DOCS_FILE = os.path.join(VECTOR_STORE_DIR, "docs.json")
EMBED_MODEL = "all-MiniLM-L6-v2"

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(VECTOR_STORE_DIR, exist_ok=True)

# =============================
# LOAD / INIT MODEL
# =============================
debug_print("Loading embedding model...")
model = SentenceTransformer(EMBED_MODEL)
debug_print("Model loaded.")

# =============================
# TRAINING (Building the Index)
# =============================
def build_index():
    debug_print("Building FAISS index from local data...")
    docs = []
    embeddings = []

    for filename in os.listdir(DATA_DIR):
        if filename.endswith((".txt", ".md")):
            path = os.path.join(DATA_DIR, filename)
            with open(path, "r", encoding="utf-8") as f:
                content = f.read().strip()
                if content:
                    docs.append({"file": filename, "content": content})
                    embeddings.append(model.encode(content))

    if not docs:
        debug_print("⚠️ No training data found in ./data/")
        return None, None

    embeddings = np.array(embeddings).astype("float32")
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    faiss.write_index(index, INDEX_FILE)
    with open(DOCS_FILE, "w", encoding="utf-8") as f:
        json.dump(docs, f, ensure_ascii=False, indent=2)

    debug_print(f"✅ Indexed {len(docs)} documents.")
    return index, docs

def load_index():
    if os.path.exists(INDEX_FILE) and os.path.exists(DOCS_FILE):
        debug_print("Loading existing FAISS index...")
        index = faiss.read_index(INDEX_FILE)
        with open(DOCS_FILE, "r", encoding="utf-8") as f:
            docs = json.load(f)
        debug_print(f"✅ Loaded {len(docs)} documents.")
        return index, docs
    else:
        return build_index()

index, docs = load_index()

# =============================
# SEARCH FUNCTION
# =============================
def search_local_data(query: str, top_k: int = 3):
    global index, docs
    if index is None or docs is None:
        return [{"error": "Index not built. Please add files to ./data and retrain."}]
    query_vec = model.encode([query]).astype("float32")
    D, I = index.search(query_vec, top_k)
    results = []
    seen_indices = set()
    for idx in I[0]:
        if idx < len(docs) and idx not in seen_indices:
            seen_indices.add(idx)
            results.append({
                "file": docs[idx]["file"],
                "content": docs[idx]["content"][:500]  # limit snippet length
            })
    return results

def retrain_index():
    global index, docs
    index, docs = build_index()
    return {"status": "success", "message": f"Retrained index with {len(docs) if docs else 0} documents"}

# =============================
# MCP SERVER (STDIO-BASED)
# =============================
def create_response(request_id, result=None, error=None):
    """Create a JSON-RPC 2.0 response"""
    response = {
        "jsonrpc": "2.0",
        "id": request_id
    }
    if error:
        response["error"] = error
    else:
        response["result"] = result
    return response

def handle_request(data):
    """Handle a JSON-RPC 2.0 request"""
    request_id = data.get("id")
    method = data.get("method")
    params = data.get("params", {})
    
    debug_print(f"MCP Request: method={method}, id={request_id}")
    
    # Handle initialize
    if method == "initialize":
        debug_print(f"Initialize request received with params: {params}")
        response = create_response(request_id, {
            "protocolVersion": "2024-11-05",
            "capabilities": {
                "tools": {}
            },
            "serverInfo": {
                "name": "local-mcp-server",
                "version": "1.0.0"
            }
        })
        debug_print(f"Sending initialize response")
        return response
    
    # Handle initialized notification (no response needed)
    elif method == "initialized":
        debug_print("Initialized notification received - server ready")
        return None  # Notifications don't need responses
    
    # Handle tools/list
    elif method == "tools/list":
        debug_print("tools/list request received")
        tools_list = {
            "tools": [
                {
                    "name": "search_local_data",
                    "description": "Search through local documents using semantic search",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "The search query"
                            },
                            "top_k": {
                                "type": "integer",
                                "description": "Number of results to return (default: 3)",
                                "default": 3
                            }
                        },
                        "required": ["query"]
                    }
                },
                {
                    "name": "retrain_index",
                    "description": "Rebuild the vector index from files in the data directory",
                    "inputSchema": {
                        "type": "object",
                        "properties": {}
                    }
                }
            ]
        }
        response = create_response(request_id, tools_list)
        debug_print(f"Sending tools/list response with {len(tools_list['tools'])} tools")
        return response
    
    # Handle tools/call
    elif method == "tools/call":
        tool_name = params.get("name")
        tool_args_raw = params.get("arguments", {})
        
        # Handle arguments as both dict and JSON string
        if isinstance(tool_args_raw, str):
            try:
                tool_args = json.loads(tool_args_raw)
            except json.JSONDecodeError:
                tool_args = {}
        else:
            tool_args = tool_args_raw if isinstance(tool_args_raw, dict) else {}
        
        debug_print(f"tools/call: {tool_name} with args: {tool_args}")
        
        try:
            if tool_name == "search_local_data":
                query = tool_args.get("query", "")
                top_k = tool_args.get("top_k", 3)
                results = search_local_data(query, top_k)
                response = create_response(request_id, {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(results, indent=2)
                        }
                    ]
                })
            elif tool_name == "retrain_index":
                result = retrain_index()
                response = create_response(request_id, {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(result, indent=2)
                        }
                    ]
                })
            else:
                response = create_response(
                    request_id,
                    error={
                        "code": -32601,
                        "message": f"Unknown tool: {tool_name}"
                    }
                )
        except Exception as e:
            debug_print(f"Error executing tool {tool_name}: {e}")
            import traceback
            traceback.print_exc(file=sys.stderr)
            response = create_response(
                request_id,
                error={
                    "code": -32603,
                    "message": f"Internal error: {str(e)}"
                }
            )
        
        return response
    
    # Handle other methods
    elif request_id is not None:
        # It's a request with an ID, respond with method not found
        return create_response(
            request_id,
            error={
                "code": -32601,
                "message": f"Method not found: {method}"
            }
        )
    
    # If no ID, it's a notification, no response needed
    return None

def main():
    """Main MCP server loop - reads from stdin, writes to stdout"""
    debug_print("MCP Server starting (stdio mode)...")
    
    # Read from stdin line by line
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        
        try:
            data = json.loads(line)
        except json.JSONDecodeError as e:
            debug_print(f"Invalid JSON received: {line}")
            continue
        
        # Handle JSON-RPC 2.0 protocol
        if "jsonrpc" in data and data.get("jsonrpc") == "2.0":
            response = handle_request(data)
            if response is not None:
                # Write response to stdout
                print(json.dumps(response), flush=True)
        else:
            debug_print(f"Unknown message format: {json.dumps(data, indent=2)}")
            # Try to send an error response if it looks like a request
            if "id" in data and "method" in data:
                response = create_response(
                    data.get("id"),
                    error={
                        "code": -32600,
                        "message": "Invalid Request - missing jsonrpc version"
                    }
                )
                print(json.dumps(response), flush=True)

if __name__ == "__main__":
    main()
