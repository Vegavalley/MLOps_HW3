import json
import os

from fastapi import Header, HTTPException

STATE_FILE = os.environ.get("NIMBUS_STATE_FILE", "data/service_state.json")
ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN", "")
ALLOW_TEST_NAMESPACES = os.environ.get("ALLOW_TEST_NAMESPACES", "0") == "1"


def load_users():
    state = json.load(open(STATE_FILE, encoding="utf-8"))
    users = {u["user_id"]: u for u in state["identities"]}
    tokens = {}
    for pair in os.environ.get("USER_TOKENS", "").split(","):
        if "=" in pair:
            user, token = pair.split("=", 1)
            if user.strip() in users:
                tokens[token.strip()] = user.strip()
    return users, tokens


USERS, TOKENS = load_users()


class Identity:
    def __init__(self, user_id, tenant_id, role, token, namespace):
        self.user_id = user_id
        self.tenant_id = tenant_id
        self.role = role
        self.token = token
        self.namespace = namespace


def current_identity(authorization: str = Header(None), x_namespace: str = Header(None),
                     x_admin_token: str = Header(None)):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "missing bearer token")
    token = authorization[7:].strip()
    user_id = TOKENS.get(token)
    if not user_id:
        raise HTTPException(401, "invalid token")
    namespace = "main"
    if x_namespace and x_namespace != "main":
        if not ALLOW_TEST_NAMESPACES or not ADMIN_TOKEN or x_admin_token != ADMIN_TOKEN:
            raise HTTPException(403, "test namespaces are disabled")
        namespace = x_namespace
    user = USERS[user_id]
    return Identity(user_id, user["tenant_id"], user["role"], token, namespace)


def require_admin(x_admin_token: str = Header(None)):
    if not ADMIN_TOKEN or x_admin_token != ADMIN_TOKEN:
        raise HTTPException(403, "admin only")
    return True
