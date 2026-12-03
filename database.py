"""
Persistent Pump Performance Curve Database powered by SQLAlchemy (SQLite).

Stores digitized, auto-extracted, and user-edited pump curve maps permanently in
`/home/antigravity/pump_curve_app/pump_curves.db` so every uploaded curve stays
saved across sessions and can be queried or exported at any time.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from sqlalchemy import Column, DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

DB_PATH = Path(__file__).resolve().parent / "pump_curves.db"
ENGINE = create_engine(f"sqlite:///{DB_PATH}", connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=ENGINE)
Base = declarative_base()


class PumpMapRecord(Base):
    __tablename__ = "pump_maps"

    id = Column(String(96), primary_key=True, index=True)
    name = Column(String(200), nullable=False, index=True)
    family_kind = Column(String(16), default="rpm")
    family_unit = Column(String(24), default="r/min")
    unit_q = Column(String(16), default="ls")
    q_min = Column(Float, default=0.0)
    q_max = Column(Float, default=18.0)
    h_min = Column(Float, default=0.0)
    h_max = Column(Float, default=50.0)
    n_speed_curves = Column(Integer, default=0)
    n_eff_curves = Column(Integer, default=0)
    n_npsh_curves = Column(Integer, default=0)
    payload_json = Column(Text, nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))


def init_db() -> None:
    Base.metadata.create_all(bind=ENGINE)


def list_saved_maps() -> List[Dict[str, Any]]:
    init_db()
    with SessionLocal() as db:
        rows = db.query(PumpMapRecord).order_by(PumpMapRecord.updated_at.desc()).all()
        out = []
        for r in rows:
            try:
                obj = json.loads(r.payload_json)
                obj["_savedAt"] = r.updated_at.isoformat() if r.updated_at else None
                out.append(obj)
            except Exception:
                continue
        return out


def upsert_map(map_obj: Dict[str, Any]) -> Dict[str, Any]:
    init_db()
    clean = {k: v for k, v in map_obj.items() if not str(k).startswith("_")}
    map_id = str(clean.get("id") or f"sql-map-{int(datetime.now(timezone.utc).timestamp() * 1000)}")
    clean["id"] = map_id

    with SessionLocal() as db:
        rec: Optional[PumpMapRecord] = db.query(PumpMapRecord).filter(PumpMapRecord.id == map_id).first()
        now = datetime.now(timezone.utc)
        if rec is None:
            rec = PumpMapRecord(id=map_id, created_at=now)
            db.add(rec)
        rec.name = str(clean.get("name") or "Mapa sem nome")[:200]
        rec.family_kind = str(clean.get("familyKind") or "rpm")[:16]
        rec.family_unit = str(clean.get("familyUnit") or "r/min")[:24]
        rec.unit_q = str(clean.get("defaultUnitQ") or "ls")[:16]
        rec.q_min = float(clean.get("qMin") or 0.0)
        rec.q_max = float(clean.get("qMax") or 18.0)
        rec.h_min = float(clean.get("hMin") or 0.0)
        rec.h_max = float(clean.get("hMax") or 50.0)
        rec.n_speed_curves = len(clean.get("speedCurves") or [])
        rec.n_eff_curves = len(clean.get("effCurves") or [])
        rec.n_npsh_curves = len(clean.get("npshCurves") or [])
        rec.payload_json = json.dumps(clean, ensure_ascii=False)
        rec.updated_at = now
        db.commit()
    return clean


def delete_map(map_id: str) -> bool:
    init_db()
    with SessionLocal() as db:
        rec = db.query(PumpMapRecord).filter(PumpMapRecord.id == map_id).first()
        if rec is None:
            return False
        db.delete(rec)
        db.commit()
        return True
