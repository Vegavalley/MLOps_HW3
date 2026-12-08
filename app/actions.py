import asyncio
import time

from app import db
from app.tools import ToolError, call_nimbus
from app.tracing import Span


class ConfirmError(Exception):
    def __init__(self, status_code, code, message):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


async def confirm(identity, proposal_id, content_hash, idempotency_key, max_attempts=3, deadline_s=15):
    if not idempotency_key or len(idempotency_key) > 100:
        raise ConfirmError(400, "idempotency_key_required", "нужен заголовок Idempotency-Key")
    async with Span("action.confirm_proposal", proposal_id=proposal_id, idempotency_key=idempotency_key,
                    user_id=identity.user_id) as span:
        prev = await db.fetchone(
            "SELECT * FROM app.confirmations WHERE namespace=%s AND user_id=%s AND idempotency_key=%s",
            identity.namespace, identity.user_id, idempotency_key)
        if prev and prev["proposal_id"] != proposal_id:
            raise ConfirmError(409, "idempotency_key_reused", "ключ уже использован для другого предложения")
        if prev and prev["status"] == "done":
            span.set(replay=True)
            return {**prev["result"], "replayed": True}

        proposal = await db.fetchone(
            "SELECT * FROM app.proposals WHERE id=%s AND namespace=%s AND user_id=%s",
            proposal_id, identity.namespace, identity.user_id)
        if proposal is None:
            raise ConfirmError(404, "proposal_not_found", "предложение не найдено")
        if content_hash and content_hash != proposal["content_hash"]:
            raise ConfirmError(409, "content_changed", "содержимое предложения изменилось, нужно новое подтверждение")
        if proposal["status"] == "superseded":
            raise ConfirmError(409, "proposal_outdated", "предложение заменено новым, подтвердите новое предложение")
        if proposal["status"] == "confirmed":
            span.set(already_confirmed=True)
            return {"ticket": proposal["ticket"], "proposal_id": proposal_id, "replayed": True}

        if prev is None:
            reservation = await db.fetchone(
                """INSERT INTO app.confirmations (namespace, user_id, idempotency_key, proposal_id, content_hash,
                   status) VALUES (%s,%s,%s,%s,%s,'in_progress')
                   ON CONFLICT (namespace, user_id, idempotency_key) DO UPDATE
                       SET idempotency_key=EXCLUDED.idempotency_key
                   RETURNING proposal_id, status, result""",
                identity.namespace, identity.user_id, idempotency_key, proposal_id, proposal["content_hash"])
            if reservation["proposal_id"] != proposal_id:
                raise ConfirmError(409, "idempotency_key_reused", "ключ уже использован для другого предложения")
            if reservation["status"] == "done":
                span.set(replay=True)
                return {**reservation["result"], "replayed": True}

        if proposal["status"] == "pending":
            claimed = await db.fetchone(
                "UPDATE app.proposals SET status='confirming' WHERE id=%s AND status='pending' RETURNING *",
                proposal_id)
            proposal = claimed or await db.fetchone("SELECT * FROM app.proposals WHERE id=%s", proposal_id)
            if proposal is None:
                raise ConfirmError(404, "proposal_not_found", "предложение не найдено")
        if proposal["status"] == "superseded":
            raise ConfirmError(409, "proposal_outdated", "предложение заменено новым, подтвердите новое предложение")
        if proposal["status"] == "confirmed":
            return {"ticket": proposal["ticket"], "proposal_id": proposal_id, "replayed": True}

        started = time.monotonic()
        ticket = None
        last_error = None
        for attempt in range(1, max_attempts + 1):
            try:
                ticket = await call_nimbus("POST", "/v1/tickets", identity, json_body=proposal["payload"],
                                           headers={"Idempotency-Key": proposal_id})
                break
            except ToolError as e:
                last_error = e
                span.set(**{f"attempt_{attempt}_error": e.code})
                if e.code != "service_unavailable" or time.monotonic() - started > deadline_s:
                    break
                await asyncio.sleep(0.5 * attempt)
        span.set(attempts=attempt)
        if ticket is None:
            await db.execute(
                "UPDATE app.confirmations SET status='failed' WHERE namespace=%s AND user_id=%s AND idempotency_key=%s",
                identity.namespace, identity.user_id, idempotency_key)
            raise ConfirmError(502, "ticket_service_failed",
                               f"не удалось создать обращение: {last_error.message if last_error else 'unknown'}; "
                               "повторите подтверждение с тем же Idempotency-Key")

        result = {"ticket": ticket, "proposal_id": proposal_id, "replayed": False}
        await db.execute("UPDATE app.proposals SET status='confirmed', ticket=%s WHERE id=%s",
                         db.js(ticket), proposal_id)
        await db.execute(
            """UPDATE app.confirmations SET status='done', result=%s
               WHERE namespace=%s AND user_id=%s AND idempotency_key=%s""",
            db.js(result), identity.namespace, identity.user_id, idempotency_key)
        span.set(ticket_id=ticket["ticket_id"])
        return result
