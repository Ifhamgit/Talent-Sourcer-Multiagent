"""Independent MCP client (MCP-03). Uses only the `mcp` SDK, no HireSense imports: spawns the server over stdio,
lists tools, searches, reads a profile, and shows that saving without human approval is refused.

    python -m clients.mcp_client_demo [--db path] [--query "java kafka"] [--city Bengaluru]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile

from mcp import Client, StdioServerParameters


async def demo(db: str, query: str, city: str | None) -> int:
    env = {"HIRESENSE_DB": db, "HIRESENSE_EMBEDDER": os.environ.get("HIRESENSE_EMBEDDER", "hash")}
    if os.environ.get("HIRESENSE_DATA_DIR"):
        env["HIRESENSE_DATA_DIR"] = os.environ["HIRESENSE_DATA_DIR"]
    params = StdioServerParameters(command=sys.executable, args=["-m", "hiresense.mcp_server"], env=env)
    async with Client(params) as c:
        tools = sorted(t.name for t in (await c.list_tools()).tools)
        print("tools: " + ", ".join(tools))
        args = {"query": query, "limit": 5}
        if city:
            args["cities"] = [city]
        found = await c.call_tool("search_profiles", args)
        hits = found.structured_content["results"]
        print(f"search {json.dumps(args)} -> {found.structured_content['total']} matches")
        for h in hits:
            print(f"  {h['profile_id']}  {h['title']!s:32}  {h['city']!s:12}  score={h['score']}  terms={h['matched_terms']}")
        if hits:
            prof = await c.call_tool("read_profile", {"profile_id": hits[0]["profile_id"]})
            sc = prof.structured_content
            p = sc["profile"]
            print(f"read_profile {p['id']}: trust={sc['trust']} jobs={len(p.get('jobs') or [])} "
                  f"injection_flags={sc['injection_flags']}")
        bad = await c.call_tool("read_profile", {"profile_id": "../../etc/passwd"})
        print(f"read_profile('../../etc/passwd') -> refused ({bad.structured_content['error_code']})")
        save = await c.call_tool("save_shortlist", {"run_id": "run_demo", "approval_token": "forged", "shortlist_version": 1})
        print(f"save without approval -> refused ({save.structured_content['error_code']})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=os.path.join(tempfile.gettempdir(), "hiresense-demo.db"))
    ap.add_argument("--query", default="java kafka distributed systems")
    ap.add_argument("--city", default="Bengaluru")
    a = ap.parse_args()
    return asyncio.run(demo(a.db, a.query, a.city))


if __name__ == "__main__":
    sys.exit(main())
