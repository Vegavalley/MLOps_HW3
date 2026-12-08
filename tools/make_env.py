import json
import os
import secrets

if os.path.exists(".env"):
    print(".env already exists, keep it")
    raise SystemExit(0)

state = json.load(open("data/service_state.json", encoding="utf-8"))
pairs = [f"{u['user_id']}=tok_{secrets.token_hex(16)}" for u in state["identities"]]
lines = [

    f"POSTGRES_PASSWORD={secrets.token_hex(12)}",
    f"ADMIN_TOKEN=adm_{secrets.token_hex(16)}",
    "USER_TOKENS=" + ",".join(pairs),
    "AGENT_CONFIG=baseline",

    "LLM_API_KEY=",
]
open(".env", "w").write("\n".join(lines) + "\n")
print("created .env")
