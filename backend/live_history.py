from pathlib import Path
import sqlite3
from contextlib import closing

DB = Path(__file__).resolve().parents[1] / "data" / "live_history.sqlite3"
DESTINATIONS = {
    ("224.0.0.251", "5353"): "MDNS", ("ff02::fb", "5353"): "MDNS",
    ("239.255.255.250", "1900"): "SSDP", ("ff02::c", "1900"): "SSDP",
}


def connect():
    db = sqlite3.connect(DB, timeout=10)
    db.row_factory = sqlite3.Row
    db.execute("""CREATE TABLE IF NOT EXISTS incidents (
        session TEXT, source TEXT, destination TEXT, kind TEXT, severity TEXT,
        reason TEXT, action TEXT, last_seen REAL, occurrences INTEGER,
        PRIMARY KEY(session, source, destination, kind, severity))""")
    db.execute("CREATE TABLE IF NOT EXISTS reviews (incident INTEGER PRIMARY KEY, verdict TEXT)")
    db.execute("""CREATE TABLE IF NOT EXISTS votes (incident INTEGER PRIMARY KEY, rf INTEGER, mlp INTEGER, total INTEGER)""")
    return db


def history(limit=100, offset=0):
    with closing(connect()) as db:
        return [dict(row) for row in db.execute(
            "SELECT i.*, i.rowid AS id, reviews.verdict FROM incidents i LEFT JOIN reviews ON reviews.incident=i.rowid ORDER BY last_seen DESC, i.rowid DESC LIMIT ? OFFSET ?",
            (limit, offset))]


def record(session, frame, flagged, predictions=None):
    counts = frame.groupby("src_ip").size()
    ports = frame.groupby(["src_ip", "dst_ip"]).dst_port.nunique()
    actionable = 0
    with closing(connect()) as db, db:
        for row in frame.itertuples():
            service = DESTINATIONS.get((row.dst_ip.lower(), str(row.dst_port)))
            discovery = service and row.proto == "udp" and row.discovery_protocol == service
            destination = f"{row.dst_ip}:{row.dst_port}"
            if ports[row.src_ip, row.dst_ip] >= 20:
                kind, severity = "Many destination ports", "High"
                destination = row.dst_ip
                reason = "This source contacted at least 20 ports on one device within ten seconds."
                action = "Identify the source device and check whether its owner scheduled a network inventory."
            elif discovery and counts[row.src_ip] >= 100:
                kind, severity = service + " burst", "Medium"
                reason = "Discovery traffic came from a device with at least 100 flows this window."
                action = "Check whether this device recently reconnected. Review repeated bursts with its owner."
            elif row.Index not in flagged:
                continue
            elif discovery:
                kind, severity = service + " discovery", "Informational"
                reason = "Decoded discovery messages went to the expected local multicast group."
                action = "Routine device discovery. Review if this device starts sending sustained bursts."
            else:
                kind, severity = row.proto.upper() + " model alert", "Review"
                reason = (f"The model crossed its alert threshold. Latest flow carried {row.spkts} packets forward "
                          f"and {row.dpkts} back over {row.dur:.4f} seconds. " + flagged[row.Index])
                action = "Match the time and destination to an app on the source device. Check its logs if the activity is unexpected."
            actionable += severity != "Informational"
            incident = db.execute("""INSERT INTO incidents VALUES (?,?,?,?,?,?,?,?,1)
                ON CONFLICT(session,source,destination,kind,severity) DO UPDATE SET
                occurrences=occurrences+1,last_seen=max(last_seen,excluded.last_seen),
                reason=CASE WHEN excluded.last_seen>=last_seen THEN excluded.reason ELSE reason END RETURNING rowid""",
                (session,row.src_ip,destination,kind,severity,reason,action,row.timestamp)).fetchone()[0]
            if predictions is not None:
                db.execute("""INSERT INTO votes VALUES (?,?,?,1) ON CONFLICT(incident) DO UPDATE SET
                    rf=rf+excluded.rf, mlp=mlp+excluded.mlp, total=total+1""",
                    (incident, int(predictions["random_forest"][row.Index]), int(predictions["mlp"][row.Index])))
    return actionable
