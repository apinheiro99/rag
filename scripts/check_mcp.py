"""Runs inside the application container: the MCP endpoint answers an initialize request."""
import json
import os
import urllib.request

body = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
    "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "ci-check", "version": "1"}}}
headers = {"content-type": "application/json", "accept": "application/json, text/event-stream"}
if os.environ.get("RAG_API_TOKEN"):
    headers["authorization"] = f"Bearer {os.environ['RAG_API_TOKEN']}"
request = urllib.request.Request("http://127.0.0.1:8000/mcp", json.dumps(body).encode(), headers)
with urllib.request.urlopen(request, timeout=20) as response:
    text = response.read().decode()
assert "serverInfo" in text, text[:300]
print("MCP initialize ok")
