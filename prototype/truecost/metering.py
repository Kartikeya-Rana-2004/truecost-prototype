"""Team keys, token quotas and usage metering for the local demo.

A caller identifies itself with the `X-TrueCost-Key` header; request bodies are unchanged. Keys map to a team, an app
and a priority tag in `artifacts/teams.json`:

  {"teams": {"research": {"monthly_token_quota": 200000}},
   "keys": {"tc-demo-research-notebook": {"team": "research", "app": "notebook", "priority": "batch"}}}

No header means the run is metered under the team "unassigned" with no quota, so the plain demo works as before.
An unknown key is refused. Admission uses the calibrated budget, not the point forecast: a run is refused when the
team's metered tokens this calendar month (UTC) plus the run's budget would pass the quota. Keys here are local demo
labels, not secrets.
"""
import json
import os
import sqlite3
import time
from datetime import datetime, timezone

HEADER = "X-TrueCost-Key"
UNASSIGNED = dict(team="unassigned", app="unassigned", priority="batch", key=None)
EXTRA_COLUMNS = (("team", "TEXT"), ("app", "TEXT"), ("priority", "TEXT"))


class MeteringError(Exception):
    def __init__(self, message, status):
        super().__init__(message); self.status = status


def migrate(db_path):
    """Add the metering columns to an existing runs table (idempotent)."""
    with sqlite3.connect(db_path) as c:
        have = {r[1] for r in c.execute("PRAGMA table_info(runs)")}
        for name, kind in EXTRA_COLUMNS:
            if name not in have:
                c.execute(f"ALTER TABLE runs ADD COLUMN {name} {kind}")


def month_start(now=None):
    d = datetime.fromtimestamp(now if now is not None else time.time(), timezone.utc)
    return datetime(d.year, d.month, 1, tzinfo=timezone.utc).timestamp()


class Metering:
    def __init__(self, artifacts, db_path):
        self.path = os.path.join(artifacts, "teams.json"); self.db_path = db_path
        migrate(db_path)

    def config(self):
        if not os.path.exists(self.path):
            return dict(teams={}, keys={})
        with open(self.path) as f:
            cfg = json.load(f)
        return dict(teams=cfg.get("teams", {}), keys=cfg.get("keys", {}))

    def identify(self, key):
        """Caller identity for a header value; raises MeteringError(401) for an unknown key."""
        if not key:
            return dict(UNASSIGNED)
        k = self.config()["keys"].get(key)
        if k is None:
            raise MeteringError("Unknown X-TrueCost-Key. Check artifacts/teams.json.", 401)
        return dict(team=k["team"], app=k.get("app", "default"), priority=k.get("priority", "batch"), key=key)

    def used(self, team, since=None):
        with sqlite3.connect(self.db_path) as c:
            q = "SELECT COALESCE(SUM(actual), 0) FROM runs WHERE COALESCE(team, 'unassigned') = ? AND created >= ?"
            return int(c.execute(q, (team, since if since is not None else month_start())).fetchone()[0])

    def admit(self, who, budget, now=None):
        """Quota check before a run starts. Returns the quota view; raises MeteringError(429) when refused."""
        quota = self.config()["teams"].get(who["team"], {}).get("monthly_token_quota")
        used = self.used(who["team"], month_start(now))
        view = dict(team=who["team"], app=who["app"], priority=who["priority"], quota=quota, used=used, budget=int(budget),
                    remaining=None if quota is None else quota - used)
        if quota is not None and used + budget > quota:
            raise MeteringError(f"Team '{who['team']}' quota: {used:,} of {quota:,} tokens used this month; this run's "
                                f"budget is {int(budget):,}, so it would pass the quota.", 429)
        return view

    def usage(self, since=None):
        """Metered usage grouped by team, app and model, plus each team's quota position this month."""
        since = month_start() if since is None else since
        with sqlite3.connect(self.db_path) as c:
            c.row_factory = sqlite3.Row
            rows = [dict(r) for r in c.execute(
                "SELECT COALESCE(team,'unassigned') AS team, COALESCE(app,'unassigned') AS app, model, mode, COUNT(*) AS runs,"
                " COALESCE(SUM(actual),0) AS tokens, COALESCE(SUM(predicted),0) AS predicted, COALESCE(SUM(budget),0) AS budgeted,"
                " SUM(CASE WHEN within_budget=1 THEN 1 ELSE 0 END) AS within, SUM(CASE WHEN actual IS NOT NULL THEN 1 ELSE 0 END) AS finished,"
                " COALESCE(SUM(json_extract(report_json,'$.wall_seconds')),0) AS seconds"
                " FROM runs WHERE created >= ? GROUP BY 1,2,3,4 ORDER BY 1,2,3,4", (since,))]
        cfg = self.config(); teams = {}
        for r in rows:
            r["seconds"] = round(r["seconds"], 1)
            r["within_budget_rate"] = round(r["within"] / r["finished"], 3) if r["finished"] else None
            t = teams.setdefault(r["team"], dict(team=r["team"], runs=0, tokens=0, budgeted=0, seconds=0.0))
            t["runs"] += r["runs"]; t["tokens"] += r["tokens"]; t["budgeted"] += r["budgeted"]; t["seconds"] = round(t["seconds"] + r["seconds"], 1)
        for name, t in cfg["teams"].items():
            teams.setdefault(name, dict(team=name, runs=0, tokens=0, budgeted=0, seconds=0.0))
        for t in teams.values():
            q = cfg["teams"].get(t["team"], {}).get("monthly_token_quota")
            t.update(quota=q, remaining=None if q is None else q - t["tokens"])
        keys = [dict(key=k, team=v["team"], app=v.get("app", "default"), priority=v.get("priority", "batch")) for k, v in cfg["keys"].items()]
        return dict(since=since, rows=rows, teams=sorted(teams.values(), key=lambda t: t["team"]), keys=keys)
